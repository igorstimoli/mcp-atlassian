"""Test Jira Cloud workflow and status requests at the HTTP boundary."""

import json
from collections.abc import Callable
from typing import Any
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest
from requests import PreparedRequest, Response

from mcp_atlassian.exceptions import (
    MCPAtlassianAuthenticationError,
    ScopeViolationError,
)
from mcp_atlassian.jira import JiraFetcher
from mcp_atlassian.jira.config import JiraConfig
from mcp_atlassian.models.jira.workflow_requests import (
    WorkflowAssignmentMapping,
    WorkflowCreateDefinition,
    WorkflowStatusDefinition,
    WorkflowUpdateDefinition,
)

PROJECT = {"key": "KAN", "id": "10000"}
PROJECT_SCOPE = {"type": "PROJECT", "project": {"id": "10000"}}
GLOBAL_SCOPE = {"type": "GLOBAL"}
VERSION = {"id": "revision", "versionNumber": 2}
GRAPH = {
    "statuses": [
        {"statusReference": "1", "properties": {}},
        {"statusReference": "2", "properties": {}},
    ],
    "transitions": [
        {"type": "INITIAL", "toStatusReference": "1", "links": []},
        {
            "id": "31",
            "type": "DIRECTED",
            "links": [{"fromStatusReference": "1", "fromPort": 0, "toPort": 1}],
            "toStatusReference": "2",
            "validators": [
                {"ruleKey": "system:validate-field", "parameters": {"field": "summary"}}
            ],
        },
    ],
}


@pytest.fixture
def http_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., tuple[JiraFetcher, Mock]]:
    def create(*replies: tuple[Any, ...], **config: Any) -> tuple[JiraFetcher, Mock]:
        client = JiraFetcher(
            JiraConfig(
                auth_type="basic",
                username="test@example.com",
                api_token="test-only",
                **({"url": "https://test.atlassian.net"} | config),
            )
        )
        responses = iter(replies)

        def send(request: PreparedRequest, **options: Any) -> Response:
            status, payload, *headers = next(responses)
            response = Response()
            response.status_code = status
            response.url = request.url
            response.request = request
            response.headers["Content-Type"] = "application/json"
            if headers:
                response.headers.update(headers[0])
            response._content = (
                json.dumps(payload).encode() if payload is not None else b""
            )
            return response

        transport = Mock(side_effect=send)
        monkeypatch.setattr(client.jira._session, "send", transport)
        return client, transport

    return create


def requests(transport: Mock) -> list[tuple[str, str, dict[str, Any]]]:
    return [
        (
            request.method,
            urlsplit(request.url).path,
            json.loads(request.body)
            if request.body
            else parse_qs(urlsplit(request.url).query),
        )
        for (request,), _ in transport.call_args_list
    ]


def test_search_lists_both_scopes_and_uses_upstream_offset(
    http_client: Callable,
) -> None:
    page = {
        "values": [
            {"id": "global", "name": "Global", "scope": GLOBAL_SCOPE, **GRAPH},
            {"id": "project", "name": "Project", "scope": PROJECT_SCOPE},
        ],
        "isLast": False,
        "total": 8,
        "startAt": 0,
        "maxResults": 2,
        "nextPage": "https://test.atlassian.net/rest/api/3/workflows/search?startAt=4",
    }
    client, transport = http_client((200, page))

    result = client.search_workflows(limit=2)

    assert result == {
        "workflows": [
            {"id": "global", "name": "Global", "scope": GLOBAL_SCOPE},
            {"id": "project", "name": "Project", "scope": PROJECT_SCOPE},
        ],
        "start_at": 0,
        "limit": 2,
        "total": 8,
        "is_last": False,
        "next_start_at": 4,
    }
    assert requests(transport) == [
        (
            "GET",
            "/rest/api/3/workflows/search",
            {"startAt": ["0"], "maxResults": ["2"], "orderBy": ["name"]},
        )
    ]


def test_search_details_filter_project_and_preserve_transition_links(
    http_client: Callable,
) -> None:
    workflow = {"id": "workflow", "name": "Example", "scope": PROJECT_SCOPE, **GRAPH}
    statuses = [
        {"statusReference": "1", "name": "Open"},
        {"statusReference": "2", "name": "Done"},
        {"statusReference": "3", "name": "Other"},
    ]
    client, transport = http_client(
        (200, PROJECT),
        (
            200,
            {
                "isLast": True,
                "values": [workflow, {"name": "Example copy"}],
                "statuses": statuses,
            },
        ),
        projects_filter="KAN",
    )

    result = client.search_workflows(project_key="kan", name="example", start_at=2)

    assert result["workflows"] == [workflow]
    assert result["statuses"] == statuses[:2]
    assert result["next_start_at"] is None
    assert requests(transport)[-1] == (
        "GET",
        "/rest/api/3/workflows/search",
        {
            "startAt": ["2"],
            "maxResults": ["20"],
            "orderBy": ["name"],
            "projectId": ["10000"],
            "queryString": ["example"],
            "expand": ["values.transitions"],
        },
    )


def test_search_can_continue_after_partial_name_only_page(
    http_client: Callable,
) -> None:
    client, _ = http_client((200, {"values": [{"name": "Example copy"}], "total": 2}))

    result = client.search_workflows(name="Example", limit=1)

    assert result["workflows"] == []
    assert result["next_start_at"] == 1


def test_search_reports_missing_workflow_permissions(http_client: Callable) -> None:
    client, _ = http_client((403, {"errorMessages": ["Forbidden"]}))
    with pytest.raises(
        MCPAtlassianAuthenticationError, match="View read-only workflow"
    ):
        client.search_workflows()


@pytest.mark.parametrize("validate_only", [False, True])
def test_create_workflow_preserves_rules_and_routes_validation(
    http_client: Callable, *, validate_only: bool
) -> None:
    upstream = {"errors": []} if validate_only else {"workflows": [{"id": "new"}]}
    live_status = {
        "id": "10001",
        "name": "Open",
        "statusCategory": "TODO",
        "description": "Original Jira description",
        "scope": GLOBAL_SCOPE,
    }
    client, transport = http_client((200, [live_status]), (200, upstream))
    workflow = WorkflowCreateDefinition.model_validate({"name": "Example", **GRAPH})
    status = WorkflowStatusDefinition.model_validate(
        {
            "name": "Submitted label",
            "statusCategory": "DONE",
            "statusReference": "1",
            "id": "10001",
        }
    )

    assert (
        client.create_workflow(
            workflow, status_definitions=[status], validate_only=validate_only
        )
        == upstream
    )

    assert requests(transport)[0] == ("GET", "/rest/api/3/statuses", {"id": ["10001"]})
    method, path, body = requests(transport)[1]
    assert method == "POST"
    assert path == "/rest/api/3/workflows/create" + (
        "/validation" if validate_only else ""
    )
    if validate_only:
        assert body["validationOptions"] == {"levels": ["WARNING", "ERROR"]}
        body = body["payload"]
    assert body == {
        "scope": GLOBAL_SCOPE,
        "workflows": [{"name": "Example", **GRAPH}],
        "statuses": [
            {
                "name": "Open",
                "statusCategory": "TODO",
                "statusReference": "1",
                "id": "10001",
                "description": "Original Jira description",
            }
        ],
    }


def test_create_workflow_uses_resolved_project_scope(http_client: Callable) -> None:
    client, transport = http_client(
        (200, PROJECT), (200, {"workflows": [{"id": "new"}]}), projects_filter="KAN"
    )
    workflow = WorkflowCreateDefinition.model_validate({"name": "Example", **GRAPH})

    client.create_workflow(workflow, project_key="KAN")

    assert requests(transport)[-1] == (
        "POST",
        "/rest/api/3/workflows/create",
        {
            "scope": PROJECT_SCOPE,
            "workflows": [{"name": "Example", **GRAPH}],
            "statuses": [],
        },
    )


@pytest.mark.parametrize("validate_only", [False, True])
def test_update_preserves_version_rules_and_status_mappings(
    http_client: Callable, *, validate_only: bool
) -> None:
    current = {
        "id": "workflow",
        "version": VERSION,
        "scope": PROJECT_SCOPE,
        "isEditable": True,
    }
    upstream = {"errors": []} if validate_only else {"taskId": "10001"}
    client, transport = http_client(
        (200, PROJECT), (200, {"workflows": [current]}), (200, upstream)
    )
    definition = {
        "id": "workflow",
        "version": VERSION,
        "statusMappings": [
            {
                "projectId": "10000",
                "issueTypeId": "10002",
                "statusMigrations": [
                    {"oldStatusReference": "3", "newStatusReference": "2"}
                ],
            }
        ],
        **GRAPH,
    }

    assert (
        client.update_workflow(
            WorkflowUpdateDefinition.model_validate(definition),
            project_key="KAN",
            validate_only=validate_only,
        )
        == upstream
    )

    assert requests(transport)[1] == (
        "POST",
        "/rest/api/3/workflows",
        {"workflowIds": ["workflow"]},
    )
    method, path, body = requests(transport)[2]
    assert method == "POST"
    assert path == "/rest/api/3/workflows/update" + (
        "/validation" if validate_only else ""
    )
    if validate_only:
        body = body["payload"]
    assert body == {"workflows": [definition], "statuses": []}


@pytest.mark.parametrize(
    ("current_overrides", "expected"),
    [
        ({"version": {"id": "later", "versionNumber": 3}}, "revision has changed"),
        ({"isEditable": False}, "not editable"),
        ({"taskId": "10001"}, "still processing"),
        ({"scope": GLOBAL_SCOPE}, "not scoped"),
    ],
)
def test_update_preflight_blocks_unsafe_or_stale_writes(
    http_client: Callable, current_overrides: dict[str, Any], expected: str
) -> None:
    current = {
        "id": "workflow",
        "version": VERSION,
        "scope": PROJECT_SCOPE,
    } | current_overrides
    client, transport = http_client(
        (200, PROJECT),
        (200, {"workflows": [current]}),
        projects_filter="KAN",
    )
    workflow = WorkflowUpdateDefinition.model_validate(
        {"id": "workflow", "version": VERSION, **GRAPH}
    )

    with pytest.raises(ValueError, match=expected):
        client.update_workflow(workflow, project_key="KAN")

    assert [path for _, path, _ in requests(transport)] == [
        "/rest/api/2/project/KAN",
        "/rest/api/3/workflows",
    ]


def test_update_rejects_conflict_without_retry(http_client: Callable) -> None:
    current = {"id": "workflow", "version": VERSION, "scope": GLOBAL_SCOPE}
    client, transport = http_client(
        (200, {"workflows": [current]}), (409, {"errorMessages": ["Conflict"]})
    )
    workflow = WorkflowUpdateDefinition.model_validate(
        {"id": "workflow", "version": VERSION, **GRAPH}
    )

    with pytest.raises(ValueError, match="rejected the workflow update"):
        client.update_workflow(workflow)

    assert transport.call_count == 2


def test_project_update_rejects_status_mapping_to_another_project(
    http_client: Callable,
) -> None:
    current = {"id": "workflow", "version": VERSION, "scope": PROJECT_SCOPE}
    client, transport = http_client(
        (200, PROJECT), (200, {"workflows": [current]}), projects_filter="KAN"
    )
    workflow = WorkflowUpdateDefinition.model_validate(
        {
            "id": "workflow",
            "version": VERSION,
            "statusMappings": [{"projectId": "20000"}],
            **GRAPH,
        }
    )

    with pytest.raises(ScopeViolationError, match="within the workflow's project"):
        client.update_workflow(workflow, project_key="KAN")

    assert transport.call_count == 2


@pytest.mark.parametrize(
    ("project_key", "scope"), [(None, GLOBAL_SCOPE), ("KAN", PROJECT_SCOPE)]
)
def test_create_status_uses_its_own_scope(
    http_client: Callable, project_key: str | None, scope: dict[str, Any]
) -> None:
    response = [{"id": "10010", "name": "Checking"}]
    replies = [(200, PROJECT), (200, response)] if project_key else [(200, response)]
    client, transport = http_client(*replies)

    assert (
        client.create_status("Checking", "IN_PROGRESS", project_key=project_key)
        == response
    )

    assert requests(transport)[-1] == (
        "POST",
        "/rest/api/3/statuses",
        {
            "scope": scope,
            "statuses": [{"name": "Checking", "statusCategory": "IN_PROGRESS"}],
        },
    )


@pytest.mark.parametrize("project_key", [None, "OTHER"])
def test_allowlist_blocks_unscoped_or_disallowed_requests(
    http_client: Callable, project_key: str | None
) -> None:
    client, transport = http_client(projects_filter="KAN")
    with pytest.raises(ScopeViolationError, match="allowed project_key"):
        client.search_workflows(project_key=project_key)
    with pytest.raises(ScopeViolationError, match="allowed project_key"):
        client.create_status("Checking", "IN_PROGRESS", project_key=project_key)
    transport.assert_not_called()


def test_cloud_features_are_rejected_on_data_center(http_client: Callable) -> None:
    client, transport = http_client(url="https://jira.example.com")
    with pytest.raises(ValueError, match="requires Jira Cloud"):
        client.search_workflows()
    with pytest.raises(ValueError, match="requires Jira Cloud"):
        client.create_status("Checking", "IN_PROGRESS")
    transport.assert_not_called()


@pytest.mark.parametrize("project_key", ["", " \t "])
def test_blank_project_key_cannot_create_global_resources(
    http_client: Callable, project_key: str
) -> None:
    client, transport = http_client()
    workflow = WorkflowCreateDefinition.model_validate({"name": "Example", **GRAPH})

    with pytest.raises(ValueError, match="project_key must not be empty"):
        client.create_workflow(workflow, project_key=project_key)
    with pytest.raises(ValueError, match="project_key must not be empty"):
        client.create_status("Checking", "IN_PROGRESS", project_key=project_key)

    transport.assert_not_called()


def usage_page(
    field: str, ids: list[str], next_token: str | None = None
) -> dict[str, Any]:
    """Build the Jira Cloud project or issue type usage page."""
    return {
        field: {"values": [{"id": id_} for id_ in ids], "nextPageToken": next_token}
    }


def test_project_usage_lists_paginated_custom_types_for_only_the_exact_workflow(
    http_client: Callable,
) -> None:
    project = {"id": "20001", "key": "CUSTOM", "name": "Custom Project"}
    workflow = {
        "id": "matching",
        "name": "Custom review",
        "scope": GLOBAL_SCOPE,
        **GRAPH,
    }
    client, transport = http_client(
        (200, project),
        (200, {"values": [workflow, {"id": "another", "name": "Custom review copy"}]}),
        (200, usage_page("issueTypes", ["30009"], "type-cursor")),
        (200, usage_page("issueTypes", ["30010", "30009"])),
        (200, [{"id": "30009", "name": "Partner Escalation"}]),
        projects_filter="CUSTOM",
    )

    result = client.search_workflows(
        project_key="custom", name="Custom review", include_issue_types=True
    )

    assert result["workflows"] == [
        {
            **workflow,
            "issue_type_usage": {
                "status": "available",
                "issue_types": [
                    {"id": "30009", "name": "Partner Escalation"},
                    {"id": "30010"},
                ],
            },
        }
    ]
    usage_path = "/rest/api/3/workflow/matching/project/20001/issueTypeUsages"
    assert requests(transport)[2:] == [
        ("GET", usage_path, {"maxResults": ["50"]}),
        ("GET", usage_path, {"maxResults": ["50"], "nextPageToken": ["type-cursor"]}),
        ("GET", "/rest/api/3/issuetype/project", {"projectId": ["20001"]}),
    ]


@pytest.mark.parametrize(
    ("code", "payload", "expected"),
    [
        (200, usage_page("issueTypes", []), {"status": "available", "issue_types": []}),
        (
            403,
            {},
            {
                "status": "unavailable",
                "reason": "permission_denied",
                "http_status": 403,
            },
        ),
        (404, {}, {"status": "unavailable", "reason": "not_found", "http_status": 404}),
        (
            200,
            {"projectId": "90000", **usage_page("issueTypes", [])},
            {"status": "unavailable", "reason": "invalid_response"},
        ),
    ],
)
def test_issue_type_usage_distinguishes_empty_denied_missing_and_invalid(
    http_client: Callable,
    code: int,
    payload: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    workflow = {"id": "workflow", "name": "Design review"}
    client, transport = http_client(
        (200, PROJECT), (200, {"values": [workflow]}), (code, payload)
    )

    result = client.search_workflows(project_key="KAN", include_issue_types=True)

    assert result["workflows"] == [{**workflow, "issue_type_usage": expected}]
    assert transport.call_count == 3


def test_issue_type_names_failure_keeps_verified_ids(http_client: Callable) -> None:
    client, _ = http_client(
        (200, PROJECT),
        (200, {"values": [{"id": "workflow", "name": "Design review"}]}),
        (200, usage_page("issueTypes", ["30009"])),
        (403, {}),
    )

    result = client.search_workflows(project_key="KAN", include_issue_types=True)

    assert result["workflows"][0]["issue_type_usage"] == {
        "status": "available",
        "issue_types": [{"id": "30009"}],
    }


def test_repeated_issue_type_cursor_does_not_report_partial_assignments(
    http_client: Callable,
) -> None:
    client, transport = http_client(
        (200, PROJECT),
        (200, {"values": [{"id": "workflow", "name": "Design review"}]}),
        (200, usage_page("issueTypes", ["30009"], "repeat")),
        (200, usage_page("issueTypes", ["30010"], "repeat")),
    )

    result = client.search_workflows(project_key="KAN", include_issue_types=True)

    assert result["workflows"][0]["issue_type_usage"] == {
        "status": "unavailable",
        "reason": "invalid_response",
    }
    assert transport.call_count == 4


def test_named_workflow_usage_paginates_projects_and_omits_invisible_contexts(
    http_client: Callable,
) -> None:
    workflow = {"id": "workflow", "name": "Design review", "scope": GLOBAL_SCOPE}
    another = {"id": "another", "name": "Design review", "scope": PROJECT_SCOPE}
    workflow_page = {"values": [workflow, another], "isLast": True}
    project = {"id": "20001", "key": "DESIGN", "name": "Design"}
    other_project = {"id": "20003", "key": "OPS", "name": "Operations"}
    client, transport = http_client(
        (200, workflow_page),
        (200, usage_page("projects", ["20001", "20002"], "project-cursor")),
        (200, project),
        (200, usage_page("issueTypes", ["30009"])),
        (200, [{"id": "30009", "name": "Accessibility Review"}]),
        (403, {}),
        (200, workflow_page),
        (200, usage_page("projects", ["20003"])),
        (200, other_project),
        (200, usage_page("issueTypes", ["30013"])),
        (200, [{"id": "30013", "name": "Incident Review"}]),
    )

    first = client.search_workflows(
        name="Design review",
        include_issue_types=True,
        project_usage_workflow_id="workflow",
    )
    assert first["workflows"] == [
        {
            **workflow,
            "project_usage": {
                "status": "available",
                "projects": [
                    {
                        **project,
                        "issue_type_usage": {
                            "status": "available",
                            "issue_types": [
                                {"id": "30009", "name": "Accessibility Review"}
                            ],
                        },
                    }
                ],
                "next_page_token": "project-cursor",
            },
        },
        another,
    ]
    next_page = client.search_workflows(
        name="Design review",
        include_issue_types=True,
        project_usage_workflow_id="workflow",
        project_usage_page_token="project-cursor",
    )
    assert next_page["workflows"][0]["project_usage"] == {
        "status": "available",
        "projects": [
            {
                **other_project,
                "issue_type_usage": {
                    "status": "available",
                    "issue_types": [{"id": "30013", "name": "Incident Review"}],
                },
            }
        ],
        "next_page_token": None,
    }
    expected_path = "/rest/api/3/workflow/workflow/projectUsages"
    usage_calls = [call for call in requests(transport) if "Usages" in call[1]]
    assert usage_calls == [
        ("GET", expected_path, {"maxResults": ["10"]}),
        (
            "GET",
            "/rest/api/3/workflow/workflow/project/20001/issueTypeUsages",
            {"maxResults": ["50"]},
        ),
        (
            "GET",
            expected_path,
            {"maxResults": ["10"], "nextPageToken": ["project-cursor"]},
        ),
        (
            "GET",
            "/rest/api/3/workflow/workflow/project/20003/issueTypeUsages",
            {"maxResults": ["50"]},
        ),
    ]


def test_cross_project_usage_respects_the_allowlist(http_client: Callable) -> None:
    matching = {"id": "allowed", "name": "Design review", "scope": GLOBAL_SCOPE}
    external = {
        "id": "external",
        "name": "Design review",
        "scope": {"type": "PROJECT", "project": {"id": "20000"}},
    }
    second_project = {"key": "DESIGN", "id": "10002"}
    client, transport = http_client(
        (200, second_project),
        (200, {"values": [matching]}),
        (200, PROJECT),
        (200, {"values": [matching, external]}),
        (200, usage_page("projects", ["20000", "10000"])),
        (200, PROJECT),
        (200, usage_page("issueTypes", [])),
        projects_filter="KAN,DESIGN",
    )

    result = client.search_workflows(name="Design review", include_issue_types=True)

    assert result["total"] == 1
    assert result["workflows"] == [
        {
            **matching,
            "project_usage": {
                "status": "available",
                "next_page_token": None,
                "projects": [
                    {
                        **PROJECT,
                        "issue_type_usage": {"status": "available", "issue_types": []},
                    }
                ],
            },
        }
    ]
    assert [
        params["projectId"]
        for _, path, params in requests(transport)
        if path == "/rest/api/3/workflows/search"
    ] == [["10002"], ["10000"]]
    assert all(
        "20000" not in path and "external" not in path
        for _, path, _ in requests(transport)
    )


def test_ordinary_cross_project_search_still_requires_allowed_project(
    http_client: Callable,
) -> None:
    client, transport = http_client(projects_filter="KAN")
    with pytest.raises(ScopeViolationError, match="allowed project_key"):
        client.search_workflows(name="Design review")
    transport.assert_not_called()


@pytest.mark.parametrize("visible", [False, True])
def test_terminal_project_usage_reports_failed_project_resolution(
    http_client: Callable,
    *,
    visible: bool,
) -> None:
    project_ids = ["10000", "10002"] if visible else ["10002"]
    replies: list[tuple[int, Any]] = [
        (200, {"values": [{"id": "workflow", "name": "Design review"}]}),
        (200, usage_page("projects", project_ids)),
    ]
    if visible:
        replies.extend([(200, PROJECT), (200, usage_page("issueTypes", []))])
    replies.append((503, {"errorMessages": ["Service unavailable"]}))
    client, transport = http_client(*replies)

    result = client.search_workflows(name="Design review", include_issue_types=True)

    usage = result["workflows"][0]["project_usage"]
    assert usage["status"] == ("partial" if visible else "unavailable")
    assert usage["reason"] == "request_failed"
    assert usage["http_status"] == 503
    assert usage["next_page_token"] is None
    assert [project["id"] for project in usage["projects"]] == (
        ["10000"] if visible else []
    )
    assert requests(transport)[-1][1] == "/rest/api/2/project/10002"


def test_cross_project_usage_keeps_visible_results_with_mixed_permissions(
    http_client: Callable,
) -> None:
    matching = {"id": "visible", "name": "Design review", "scope": PROJECT_SCOPE}
    inaccessible = {"id": "discarded", "name": "Design review", "scope": GLOBAL_SCOPE}
    client, transport = http_client(
        (200, {"key": "DESIGN", "id": "10002"}),
        (200, {"values": [inaccessible], "isLast": False}),
        (403, {"errorMessages": ["No workflow permission"]}),
        (200, PROJECT),
        (200, {"values": [matching], "isLast": True}),
        (404, {"errorMessages": ["Project missing"]}),
        (200, usage_page("projects", ["10002", "10000"])),
        (200, PROJECT),
        (200, usage_page("issueTypes", [])),
        projects_filter="DESIGN,KAN,OPS",
    )

    result = client.search_workflows(name="Design review", include_issue_types=True)

    assert result["total"] == 1
    workflow = result["workflows"][0]
    assert workflow["id"] == "visible"
    assert [context["key"] for context in workflow["project_usage"]["projects"]] == [
        "KAN"
    ]
    assert all(
        "discarded" not in path and "10002" not in path
        for _, path, _ in requests(transport)
    )


def test_cross_project_usage_does_not_hide_invalid_credentials(
    http_client: Callable,
) -> None:
    client, transport = http_client(
        (401, {"errorMessages": ["Authentication failed"]}),
        projects_filter="DESIGN,KAN",
    )

    with pytest.raises(MCPAtlassianAuthenticationError, match="401"):
        client.search_workflows(name="Design review", include_issue_types=True)

    assert transport.call_count == 1


def test_cross_project_usage_requires_a_name_and_rejects_an_unrelated_cursor(
    http_client: Callable,
) -> None:
    client, transport = http_client(
        (200, {"values": [{"id": "actual", "name": "Design review"}]})
    )

    with pytest.raises(ValueError, match="exact workflow name"):
        client.search_workflows(include_issue_types=True)
    with pytest.raises(ValueError, match="must match a workflow"):
        client.search_workflows(
            name="Design review",
            include_issue_types=True,
            project_usage_workflow_id="unrelated",
            project_usage_page_token="cursor",
        )
    assert transport.call_count == 1


PROJECT_SCHEME = {
    "id": "42",
    "name": "Project workflow scheme",
    "description": "Existing description",
    "version": VERSION,
    "scope": PROJECT_SCOPE,
    "defaultWorkflow": {"id": "old"},
    "workflowsForIssueTypes": [
        {"workflow": {"id": "old"}, "issueTypeIds": ["1", "2"]},
        {"workflow": {"id": "new"}, "issueTypeIds": ["3"]},
        {"workflow": {"id": "other"}, "issueTypeIds": ["4"]},
    ],
}
REPLACEMENT = [
    {"workflowId": "old", "issueTypeIds": ["2"]},
    {"workflowId": "new", "issueTypeIds": ["3", "1"]},
    {"workflowId": "other", "issueTypeIds": ["4"]},
]
DESTINATION = {"workflows": [{"id": "new", "scope": PROJECT_SCOPE}]}
MIGRATION_PLAN = {
    "statusMappingsByIssueTypes": [{"issueTypeId": "1", "statusIds": ["10"]}],
    "statusesPerWorkflow": [{"workflowId": "new", "statuses": ["20", "21"]}],
}


def test_assignment_submits_one_type_override_and_tracks_task(
    http_client: Callable,
) -> None:
    task = {"id": "501", "status": "COMPLETE", "result": {"numberOfFailedIssues": 0}}
    client, transport = http_client(
        (200, PROJECT),
        (200, [PROJECT_SCHEME]),
        (200, DESTINATION),
        (200, MIGRATION_PLAN),
        (303, None, {"Location": "https://test.atlassian.net/rest/api/3/task/501"}),
        (200, PROJECT),
        (200, task),
        projects_filter="KAN",
    )

    result = client.assign_workflow_to_issue_type(
        "KAN",
        "1",
        "new",
        status_mappings=[
            WorkflowAssignmentMapping(old_status_id="10", new_status_id="20")
        ],
    )

    assert result == {"status": "submitted", "task_id": "501"}
    assert client.get_workflow_task("501", project_key="KAN") == task
    assert requests(transport)[3:5] == [
        (
            "POST",
            "/rest/api/3/workflowscheme/update/mappings",
            {"id": "42", "workflowsForIssueTypes": REPLACEMENT},
        ),
        (
            "POST",
            "/rest/api/3/workflowscheme/update",
            {
                "id": "42",
                "name": "Project workflow scheme",
                "description": "Existing description",
                "version": VERSION,
                "workflowsForIssueTypes": REPLACEMENT,
                "statusMappingsByIssueTypeOverride": [
                    {
                        "issueTypeId": "1",
                        "statusMappings": [{"oldStatusId": "10", "newStatusId": "20"}],
                    }
                ],
            },
        ),
    ]
    assert requests(transport)[-1] == ("GET", "/rest/api/3/task/501", {})


def test_assignment_plan_is_non_mutating(http_client: Callable) -> None:
    client, transport = http_client(
        (200, PROJECT),
        (200, [PROJECT_SCHEME]),
        (200, DESTINATION),
        (200, MIGRATION_PLAN),
    )

    result = client.assign_workflow_to_issue_type("KAN", "1", "new", validate_only=True)

    assert result == {
        "status": "planned",
        "issue_type_id": "1",
        "workflow_id": "new",
        "required_status_ids": ["10"],
        "migration_plan": MIGRATION_PLAN,
    }
    assert requests(transport)[-1][1] == "/rest/api/3/workflowscheme/update/mappings"


@pytest.mark.parametrize(
    ("scheme", "target", "plan", "mappings", "expected"),
    [
        (
            PROJECT_SCHEME | {"scope": GLOBAL_SCOPE},
            DESTINATION,
            MIGRATION_PLAN,
            [],
            "scheme must be owned",
        ),
        (
            PROJECT_SCHEME,
            {"workflows": [{"id": "new", "scope": GLOBAL_SCOPE}]},
            MIGRATION_PLAN,
            [],
            "destination workflow must be owned",
        ),
        (
            PROJECT_SCHEME,
            DESTINATION,
            MIGRATION_PLAN,
            [],
            "each required source status",
        ),
        (
            PROJECT_SCHEME,
            DESTINATION,
            MIGRATION_PLAN,
            [("10", "99")],
            "destination status",
        ),
        (
            PROJECT_SCHEME,
            DESTINATION,
            MIGRATION_PLAN,
            [("10", "20"), ("10", "21")],
            "each required source status",
        ),
        (
            PROJECT_SCHEME,
            DESTINATION,
            MIGRATION_PLAN
            | {
                "statusMappingsByIssueTypes": [
                    {"issueTypeId": "2", "statusIds": ["10"]}
                ]
            },
            [],
            "migration for another issue type",
        ),
    ],
)
def test_assignment_refuses_unsafe_updates(
    http_client: Callable,
    scheme: dict[str, Any],
    target: dict[str, Any],
    plan: dict[str, Any],
    mappings: list[tuple[str, str]],
    expected: str,
) -> None:
    client, transport = http_client(
        (200, PROJECT), (200, [scheme]), (200, target), (200, plan)
    )

    with pytest.raises(ValueError, match=expected):
        client.assign_workflow_to_issue_type(
            "KAN",
            "1",
            "new",
            status_mappings=[
                WorkflowAssignmentMapping(old_status_id=source, new_status_id=dest)
                for source, dest in mappings
            ],
        )

    assert "/rest/api/3/workflowscheme/update" not in [
        path for _, path, _ in requests(transport)
    ]


@pytest.mark.parametrize(
    ("extra", "workflow_id", "expected"),
    [
        (
            {},
            "old",
            {"status": "unchanged", "workflow_id": "old", "issue_type_id": "1"},
        ),
        ({"taskId": "699"}, "new", {"status": "pending", "task_id": "699"}),
    ],
)
def test_assignment_is_idempotent_while_pending_or_already_applied(
    http_client: Callable,
    extra: dict[str, Any],
    workflow_id: str,
    expected: dict[str, Any],
) -> None:
    client, transport = http_client((200, PROJECT), (200, [PROJECT_SCHEME | extra]))

    assert client.assign_workflow_to_issue_type("KAN", "1", workflow_id) == expected
    assert transport.call_count == 2


def test_assignment_never_follows_an_untrusted_task_location(
    http_client: Callable,
) -> None:
    client, transport = http_client(
        (200, PROJECT),
        (200, [PROJECT_SCHEME]),
        (200, DESTINATION),
        (200, {}),
        (303, None, {"Location": "https://elsewhere.example/rest/api/3/task/502"}),
    )

    with pytest.raises(ValueError, match="no usable task"):
        client.assign_workflow_to_issue_type("KAN", "1", "new")

    assert transport.call_count == 5


def test_scoped_task_requires_project_provenance(http_client: Callable) -> None:
    client, transport = http_client(
        (200, PROJECT),
        (200, [PROJECT_SCHEME]),
        projects_filter="KAN",
    )

    with pytest.raises(ScopeViolationError, match="could not be verified"):
        client.get_workflow_task("502", project_key="KAN")

    assert transport.call_count == 2


def test_scoped_scheme_read_rejects_a_shared_global_scheme(
    http_client: Callable,
) -> None:
    client, transport = http_client(
        (200, PROJECT),
        (200, [PROJECT_SCHEME | {"scope": GLOBAL_SCOPE}]),
        projects_filter="KAN",
    )
    with pytest.raises(ScopeViolationError, match="outside the requested project"):
        client.get_project_workflow_scheme("KAN")
    assert transport.call_count == 2


def test_assignment_propagates_scheme_revision_conflict_without_retry(
    http_client: Callable,
) -> None:
    from requests.exceptions import HTTPError

    client, transport = http_client(
        (200, PROJECT),
        (200, [PROJECT_SCHEME]),
        (200, DESTINATION),
        (200, {}),
        (409, {"errorMessages": ["Scheme changed"]}),
    )
    with pytest.raises(HTTPError, match="Scheme changed"):
        client.assign_workflow_to_issue_type("KAN", "1", "new")
    assert transport.call_count == 5


def test_status_description_update_preserves_live_name_and_category(
    http_client: Callable,
) -> None:
    status = {
        "id": "30",
        "name": "Review",
        "statusCategory": "IN_PROGRESS",
        "description": "Old",
        "scope": PROJECT_SCOPE,
    }
    client, transport = http_client(
        (200, PROJECT),
        (200, [status]),
        (204, None),
        projects_filter="KAN",
    )

    result = client.update_workflow_status_description(
        "30", "Restored", project_key="KAN"
    )

    assert result == {"status": "updated", "status_id": "30"}
    assert requests(transport)[-1] == (
        "PUT",
        "/rest/api/3/statuses",
        {
            "statuses": [
                {
                    "id": "30",
                    "name": "Review",
                    "statusCategory": "IN_PROGRESS",
                    "description": "Restored",
                }
            ],
        },
    )


def test_status_description_update_cannot_modify_global_from_project(
    http_client: Callable,
) -> None:
    client, transport = http_client(
        (200, PROJECT),
        (200, [{"id": "30", "scope": GLOBAL_SCOPE}]),
        projects_filter="KAN",
    )
    with pytest.raises(ScopeViolationError, match="outside the requested update"):
        client.update_workflow_status_description("30", "Restored", project_key="KAN")
    assert transport.call_count == 2


def test_board_configuration_is_read_only(http_client: Callable) -> None:
    board = {
        "id": 42,
        "columnConfig": {"columns": [{"name": "Open", "statuses": [{"id": "30"}]}]},
    }
    client, transport = http_client((200, board))
    assert client.get_board_configuration("42") == board
    assert requests(transport) == [
        ("GET", "/rest/agile/1.0/board/42/configuration", {})
    ]


def test_board_configuration_denies_board_with_an_out_of_scope_filter_project(
    http_client: Callable,
) -> None:
    client, transport = http_client(
        (200, {"values": [{"key": "KAN"}, {"key": "OTHER"}], "isLast": True}),
        projects_filter="KAN",
    )
    with pytest.raises(ScopeViolationError, match="outside the configured"):
        client.get_board_configuration("42")
    assert requests(transport) == [
        (
            "GET",
            "/rest/agile/1.0/board/42/project",
            {"startAt": ["0"], "maxResults": ["50"]},
        ),
    ]


def test_scoped_board_configuration_omits_the_kanban_subquery(
    http_client: Callable,
) -> None:
    client, _ = http_client(
        (200, {"values": [{"key": "KAN"}], "isLast": True}),
        (200, {"id": 42, "columnConfig": {}, "subQuery": {"query": "project = OTHER"}}),
        projects_filter="KAN",
    )
    assert client.get_board_configuration("42") == {"id": 42, "columnConfig": {}}
