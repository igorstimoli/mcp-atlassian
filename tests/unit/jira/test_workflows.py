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
from mcp_atlassian.jira.config import JiraConfig
from mcp_atlassian.jira.workflows import WorkflowsMixin
from mcp_atlassian.models.jira.workflow_requests import (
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
) -> Callable[..., tuple[WorkflowsMixin, Mock]]:
    def create(*replies: tuple[int, Any], **config: Any) -> tuple[WorkflowsMixin, Mock]:
        client = WorkflowsMixin(
            JiraConfig(
                auth_type="basic",
                username="test@example.com",
                api_token="test-only",
                **({"url": "https://test.atlassian.net"} | config),
            )
        )
        responses = iter(replies)

        def send(request: PreparedRequest, **options: Any) -> Response:
            status, payload = next(responses)
            response = Response()
            response.status_code = status
            response.url = request.url
            response.request = request
            response.headers["Content-Type"] = "application/json"
            response._content = json.dumps(payload).encode()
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
    client, transport = http_client((200, upstream))
    workflow = WorkflowCreateDefinition.model_validate({"name": "Example", **GRAPH})
    status = WorkflowStatusDefinition.model_validate(
        {
            "name": "Open",
            "statusCategory": "TODO",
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

    method, path, body = requests(transport)[0]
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
