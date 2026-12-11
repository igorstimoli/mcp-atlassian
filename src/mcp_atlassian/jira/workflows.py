"""Jira Cloud workflow and status operations."""

from typing import Any
from urllib.parse import parse_qs, urlsplit

from requests.exceptions import HTTPError, RequestException

from ..exceptions import MCPAtlassianAuthenticationError, ScopeViolationError
from ..models.jira.workflow_requests import (
    StatusCategory,
    WorkflowCreateDefinition,
    WorkflowStatusDefinition,
    WorkflowUpdateDefinition,
)
from ..utils.decorators import handle_auth_errors
from ..utils.urls import path_segment
from .client import JiraClient
from .scope import allowed_project_keys


class WorkflowsMixin(JiraClient):
    """Read and administer workflows through the Jira Cloud v3 API."""

    def _workflow_project_id(self, project_key: str | None) -> str | None:
        """Resolve a project key and enforce the operator allowlist."""
        if not self.config.is_cloud:
            raise ValueError("Workflow and status administration requires Jira Cloud.")

        project_key = project_key.strip().upper() if project_key is not None else None
        allowed = allowed_project_keys(self.config)
        if allowed is not None and project_key not in allowed:
            raise ScopeViolationError(
                "Workflow access is outside the configured JIRA_PROJECTS_FILTER "
                "without an allowed project_key."
            )
        if project_key is None:
            return None
        if not project_key:
            raise ValueError("project_key must not be empty or whitespace.")

        project = self.jira.project(path_segment(project_key))
        if not isinstance(project, dict):
            message = f"Jira project '{project_key}' could not be resolved."
            raise ValueError(message)
        if allowed is not None and project.get("key") not in allowed:
            raise ScopeViolationError(
                "The resolved project is outside JIRA_PROJECTS_FILTER."
            )
        project_id = str(project.get("id", ""))
        if not project_id.isascii() or not project_id.isdecimal():
            message = f"Jira project '{project_key}' has no valid ID."
            raise ValueError(message)
        return project_id

    @staticmethod
    def _workflow_scope(project_id: str | None) -> dict[str, Any]:
        if project_id is None:
            return {"type": "GLOBAL"}
        return {"type": "PROJECT", "project": {"id": project_id}}

    def _submit_workflow(
        self, path: str, payload: dict[str, Any], *, validate_only: bool
    ) -> dict[str, Any]:
        if validate_only:
            path = f"{path}/validation"
            payload = {
                "payload": payload,
                "validationOptions": {"levels": ["WARNING", "ERROR"]},
            }
        result = self.jira.post(f"rest/api/3/workflows/{path}", json=payload)
        if not isinstance(result, dict):
            raise ValueError(
                "Jira returned an unexpected workflow administration response."
            )
        return result

    @handle_auth_errors("Jira workflow search")
    def search_workflows(
        self,
        *,
        project_key: str | None = None,
        name: str | None = None,
        start_at: int = 0,
        limit: int = 20,
        include_issue_types: bool = False,
        project_usage_workflow_id: str | None = None,
        project_usage_page_token: str | None = None,
    ) -> dict[str, Any]:
        """List visible Jira Cloud workflows or return exact-name definitions."""
        name = name.strip() if name else None
        if include_issue_types and project_key is None and not name:
            raise ValueError(
                "Provide an exact workflow name when no project is specified."
            )
        if project_usage_page_token is not None and not project_usage_workflow_id:
            raise ValueError(
                "A project usage page token requires project_usage_workflow_id."
            )
        if project_usage_workflow_id is not None and (
            project_key is not None or not include_issue_types
        ):
            raise ValueError(
                "Project usage pagination needs a named search across projects."
            )
        allowed_keys = allowed_project_keys(self.config)
        allowed_project_ids: set[str] | None = None
        project_id = None
        if project_key is None and include_issue_types and name and allowed_keys:
            result, allowed_project_ids = self._search_allowlisted_workflows(
                name, start_at, limit, allowed_keys
            )
        else:
            project_id = self._workflow_project_id(project_key)
            result = self._search_workflow_page(project_id, name, start_at, limit)

        workflows = result["workflows"]
        if include_issue_types and project_id is not None:
            names_by_project: dict[str, dict[str, str]] = {}
            for workflow in workflows:
                workflow["issue_type_usage"] = self._workflow_issue_type_usage(
                    workflow.get("id"), project_id, names_by_project
                )
        elif include_issue_types:
            self._add_workflow_project_usages(
                workflows,
                project_usage_workflow_id,
                project_usage_page_token,
                allowed_project_ids=allowed_project_ids,
            )
        return result

    def _search_workflow_page(
        self, project_id: str | None, name: str | None, start_at: int, limit: int
    ) -> dict[str, Any]:
        params: dict[str, str | int] = {
            "startAt": start_at,
            "maxResults": limit,
            "orderBy": "name",
        }
        if project_id is not None:
            params["projectId"] = int(project_id)

        if name:
            params.update(queryString=name, expand="values.transitions")

        try:
            page = self.jira.get("rest/api/3/workflows/search", params=params)
        except HTTPError as error:
            if error.response is not None and error.response.status_code == 403:
                raise MCPAtlassianAuthenticationError(
                    "Jira denied workflow access (403). Check the Administer Jira, "
                    "Administer projects or View read-only workflow permission."
                ) from error
            raise
        if not isinstance(page, dict) or not isinstance(page.get("values"), list):
            raise ValueError("Jira returned an unexpected workflow search response.")

        values = page["values"]
        offset = page.get("startAt", start_at)
        total = page.get("total")
        next_link = page.get("nextPage")
        is_last = page.get("isLast")
        if is_last is None:
            is_last = not next_link and (total is None or offset + len(values) >= total)
        next_start_at = None
        if not is_last:
            next_start_at = offset + len(values)
            if next_link:
                # Only consume the cursor. Never request an upstream-provided URL.
                next_offsets = parse_qs(urlsplit(next_link).query).get("startAt", [])
                if next_offsets and next_offsets[0].isdecimal():
                    next_start_at = int(next_offsets[0])
            if next_start_at <= offset:
                raise ValueError(
                    "Jira did not return an advancing workflow page offset."
                )

        result: dict[str, Any] = {
            "start_at": offset,
            "limit": page.get("maxResults", limit),
            "total": total,
            "is_last": is_last,
            "next_start_at": next_start_at,
        }
        if not name:
            summary_fields = {"id", "name", "description", "scope"}
            workflows = [
                {key: value for key, value in workflow.items() if key in summary_fields}
                for workflow in values
            ]
        else:
            workflows = [
                dict(workflow)
                for workflow in values
                if workflow["name"].casefold() == name.casefold()
            ]
            references = {
                status["statusReference"]
                for workflow in workflows
                for status in workflow.get("statuses", [])
            }
            result["statuses"] = [
                status
                for status in page.get("statuses", [])
                if status.get("statusReference") in references
            ]
        result["workflows"] = workflows
        return result

    def _search_allowlisted_workflows(
        self, name: str, start_at: int, limit: int, allowed: frozenset[str]
    ) -> tuple[dict[str, Any], set[str]]:
        """Find exact matches through project-scoped requests under an allowlist."""
        project_ids: set[str] = set()
        workflows: dict[str, dict[str, Any]] = {}
        statuses: dict[str, dict[str, Any]] = {}
        for key in sorted(allowed):
            try:
                project_id = self._workflow_project_id(key)
                if project_id is None or project_id in project_ids:
                    continue
                pages = self._read_named_workflow_pages(project_id, name)
            except (HTTPError, MCPAtlassianAuthenticationError) as error:
                cause = error if isinstance(error, HTTPError) else error.__cause__
                if (
                    isinstance(cause, HTTPError)
                    and cause.response is not None
                    and cause.response.status_code in (403, 404)
                ):
                    continue
                raise
            project_ids.add(project_id)
            for page in pages:
                for workflow in page["workflows"]:
                    if workflow.get("scope") in (
                        self._workflow_scope(project_id),
                        self._workflow_scope(None),
                    ) and isinstance(workflow.get("id"), str):
                        workflows.setdefault(workflow["id"], workflow)
                for status in page["statuses"]:
                    if status.get("scope") in (
                        self._workflow_scope(project_id),
                        self._workflow_scope(None),
                    ):
                        statuses.setdefault(status["statusReference"], status)
        selected = [
            workflows[id_] for id_ in sorted(workflows)[start_at : start_at + limit]
        ]
        references = dict.fromkeys(
            status["statusReference"]
            for workflow in selected
            for status in workflow.get("statuses", [])
        )
        next_start_at = start_at + limit if start_at + limit < len(workflows) else None
        return {
            "start_at": start_at,
            "limit": limit,
            "total": len(workflows),
            "is_last": next_start_at is None,
            "next_start_at": next_start_at,
            "workflows": selected,
            "statuses": [statuses[ref] for ref in references if ref in statuses],
        }, project_ids

    def _read_named_workflow_pages(
        self, project_id: str, name: str
    ) -> list[dict[str, Any]]:
        """Collect a project's pages before adding any matches to scoped results."""
        pages = []
        offset: int | None = 0
        while offset is not None:
            page = self._search_workflow_page(project_id, name, offset, 50)
            pages.append(page)
            next_offset = page["next_start_at"]
            if next_offset is not None and next_offset <= offset:
                raise ValueError(
                    "Jira did not return an advancing workflow page offset."
                )
            offset = next_offset
        return pages

    def _workflow_usage_page(
        self,
        path: str,
        field: str,
        workflow_id: str,
        params: dict[str, str | int],
        *,
        project_id: str | None = None,
    ) -> tuple[list[str], str | None]:
        data = self.jira.get(path, params=params)
        if (
            not isinstance(data, dict)
            or data.get("workflowId", workflow_id) != workflow_id
            or (
                project_id is not None
                and str(data.get("projectId", project_id)) != project_id
            )
        ):
            raise ValueError("Jira returned an unexpected workflow usage response.")
        page = data.get(field)
        if not isinstance(page, dict) or not isinstance(page.get("values"), list):
            raise ValueError("Jira returned an unexpected workflow usage page.")
        ids: list[str] = []
        for item in page["values"]:
            id_ = item.get("id") if isinstance(item, dict) else None
            if not isinstance(id_, str) or not id_:
                raise ValueError("Jira did not return a valid workflow usage ID.")
            ids.append(id_)
        token = page.get("nextPageToken")
        if token is not None and (not isinstance(token, str) or not token):
            raise ValueError("Jira returned an invalid workflow usage cursor.")
        return ids, token

    def _workflow_issue_type_ids(self, workflow_id: str, project_id: str) -> list[str]:
        """Read every page of Jira's assignments for this workflow and project."""
        path = (
            f"rest/api/3/workflow/{path_segment(workflow_id)}"
            f"/project/{project_id}/issueTypeUsages"
        )
        params: dict[str, str | int] = {"maxResults": 50}
        issue_type_ids: dict[str, None] = {}
        seen_tokens: set[str] = set()
        while True:
            ids, token = self._workflow_usage_page(
                path, "issueTypes", workflow_id, params, project_id=project_id
            )
            issue_type_ids.update(dict.fromkeys(ids))
            if token is None:
                return list(issue_type_ids)
            if token in seen_tokens:
                raise ValueError(
                    "Jira did not return an advancing issue type usage cursor."
                )
            seen_tokens.add(token)
            params["nextPageToken"] = token

    @staticmethod
    def _workflow_usage_failure(error: RequestException | ValueError) -> dict[str, Any]:
        if isinstance(error, HTTPError) and error.response is not None:
            code = error.response.status_code
            reason = {
                401: "permission_denied",
                403: "permission_denied",
                404: "not_found",
            }
            return {
                "status": "unavailable",
                "reason": reason.get(code, "request_failed"),
                "http_status": code,
            }
        return {
            "status": "unavailable",
            "reason": "request_failed"
            if isinstance(error, RequestException)
            else "invalid_response",
        }

    def _workflow_issue_type_names(self, project_id: str) -> dict[str, str]:
        try:
            project_types: object = self.jira.get(
                "rest/api/3/issuetype/project", params={"projectId": project_id}
            )
        except (RequestException, ValueError):
            return {}  # The verified assignments still carry their IDs.
        if not isinstance(project_types, list):
            return {}
        return {
            str(item["id"]): item["name"]
            for item in project_types
            if isinstance(item, dict)
            and "id" in item
            and isinstance(item.get("name"), str)
        }

    def _workflow_issue_type_usage(
        self,
        workflow_id: object,
        project_id: str,
        names_by_project: dict[str, dict[str, str]],
    ) -> dict[str, Any]:
        if not isinstance(workflow_id, str) or not workflow_id.strip():
            return {"status": "unavailable", "reason": "missing_workflow_id"}
        try:
            ids = self._workflow_issue_type_ids(workflow_id, project_id)
        except (RequestException, ValueError) as error:
            return self._workflow_usage_failure(error)
        if ids and project_id not in names_by_project:
            names_by_project[project_id] = self._workflow_issue_type_names(project_id)
        names = names_by_project.get(project_id, {})
        return {
            "status": "available",
            "issue_types": [
                {"id": id_, "name": names[id_]} if id_ in names else {"id": id_}
                for id_ in ids
            ],
        }

    def _add_workflow_project_usages(
        self,
        workflows: list[dict[str, Any]],
        selected_workflow_id: str | None,
        page_token: str | None,
        *,
        allowed_project_ids: set[str] | None = None,
    ) -> None:
        """Attach one page of project contexts per matching workflow."""
        if selected_workflow_id is not None and not any(
            workflow.get("id") == selected_workflow_id for workflow in workflows
        ):
            raise ValueError(
                "project_usage_workflow_id must match a workflow on this page."
            )
        params: dict[str, str | int] = {"maxResults": 10}
        if page_token is not None:
            params["nextPageToken"] = page_token
        names_by_project: dict[str, dict[str, str]] = {}
        for workflow in workflows:
            workflow_id = workflow.get("id")
            if selected_workflow_id is not None and workflow_id != selected_workflow_id:
                continue
            if not isinstance(workflow_id, str) or not workflow_id.strip():
                workflow["project_usage"] = {
                    "status": "unavailable",
                    "reason": "missing_workflow_id",
                }
                continue
            path = f"rest/api/3/workflow/{path_segment(workflow_id)}/projectUsages"
            try:
                project_ids, next_token = self._workflow_usage_page(
                    path, "projects", workflow_id, params
                )
                if next_token is not None and next_token == page_token:
                    raise ValueError(
                        "Jira did not return an advancing project usage cursor."
                    )
            except (RequestException, ValueError) as error:
                workflow["project_usage"] = self._workflow_usage_failure(error)
                continue
            projects = []
            failure = None
            for project_id in dict.fromkeys(project_ids):
                if (
                    allowed_project_ids is not None
                    and project_id not in allowed_project_ids
                ):
                    continue
                if not project_id.isascii() or not project_id.isdecimal():
                    continue
                try:
                    project = self.jira.project(path_segment(project_id))
                except (RequestException, ValueError) as error:
                    if not (
                        isinstance(error, HTTPError)
                        and error.response is not None
                        and error.response.status_code in (403, 404)
                    ):
                        failure = self._workflow_usage_failure(error)
                    continue
                if (
                    not isinstance(project, dict)
                    or str(project.get("id")) != project_id
                ):
                    failure = {"status": "unavailable", "reason": "invalid_response"}
                    continue
                allowed_keys = allowed_project_keys(self.config)
                if allowed_keys is not None and project.get("key") not in allowed_keys:
                    continue
                projects.append(
                    {
                        "id": project_id,
                        **{
                            key: project[key]
                            for key in ("key", "name")
                            if key in project
                        },
                        "issue_type_usage": self._workflow_issue_type_usage(
                            workflow_id, project_id, names_by_project
                        ),
                    }
                )
            project_usage = {
                "status": "available",
                "projects": projects,
                "next_page_token": next_token,
            }
            if failure is not None:
                project_usage.update(failure)
                if projects:
                    project_usage["status"] = "partial"
            workflow["project_usage"] = project_usage

    @handle_auth_errors("Jira workflow creation")
    def create_workflow(
        self,
        workflow: WorkflowCreateDefinition,
        *,
        status_definitions: list[WorkflowStatusDefinition] | None = None,
        project_key: str | None = None,
        validate_only: bool = False,
    ) -> dict[str, Any]:
        """Create or validate one global or project-scoped workflow."""
        project_id = self._workflow_project_id(project_key)
        payload = {
            "scope": self._workflow_scope(project_id),
            "workflows": [workflow.model_dump(by_alias=True, exclude_none=True)],
            "statuses": self._workflow_status_payloads(status_definitions, project_id),
        }
        return self._submit_workflow("create", payload, validate_only=validate_only)

    @handle_auth_errors("Jira workflow update")
    def update_workflow(
        self,
        workflow: WorkflowUpdateDefinition,
        *,
        status_definitions: list[WorkflowStatusDefinition] | None = None,
        project_key: str | None = None,
        validate_only: bool = False,
    ) -> dict[str, Any]:
        """Replace a workflow graph only for the caller's current revision."""
        project_id = self._workflow_project_id(project_key)
        # Bulk read uses an exact ID and returns the upstream scope and revision.
        response = self.jira.post(
            "rest/api/3/workflows", json={"workflowIds": [workflow.id]}
        )
        candidates = response.get("workflows", []) if isinstance(response, dict) else []
        current = next((item for item in candidates if item["id"] == workflow.id), None)
        if current is None:
            raise ValueError("The workflow could not be found or you lack access.")
        scope = current.get("scope") or {}
        scoped_project_id = (scope.get("project") or {}).get("id")
        if project_id is not None and (
            scope.get("type") != "PROJECT" or scoped_project_id != project_id
        ):
            raise ScopeViolationError(
                "The workflow is not scoped to the requested project."
            )
        if current.get("isEditable") is False:
            raise ValueError("Jira reports that this workflow is not editable.")
        if current.get("taskId"):
            raise ValueError(
                "Jira is still processing a workflow update. Read it again later."
            )

        definition = workflow.model_dump(by_alias=True, exclude_none=True)
        if current.get("version") != definition["version"]:
            raise ValueError(
                "The workflow revision has changed. Read it again before updating."
            )
        if scope.get("type") == "PROJECT":
            if not scoped_project_id or any(
                mapping.get("projectId") != scoped_project_id
                for mapping in workflow.status_mappings or []
            ):
                raise ScopeViolationError(
                    "Status mappings must stay within the workflow's project."
                )

        payload = {
            "workflows": [definition],
            "statuses": self._workflow_status_payloads(
                status_definitions, scoped_project_id
            ),
        }
        try:
            return self._submit_workflow("update", payload, validate_only=validate_only)
        except HTTPError as error:
            if error.response is not None and error.response.status_code == 409:
                raise ValueError(
                    "Jira rejected the workflow update (409). Read the current "
                    "workflow and check its revision before retrying."
                ) from error
            raise

    @handle_auth_errors("Jira status creation")
    def create_status(
        self,
        name: str,
        status_category: StatusCategory,
        *,
        project_key: str | None = None,
        description: str | None = None,
    ) -> list[dict[str, Any]]:
        """Create a reusable global or project-scoped status."""
        project_id = self._workflow_project_id(project_key)
        status = {"name": name, "statusCategory": status_category}
        if description is not None:
            status["description"] = description
        result: Any = self.jira.post(
            "rest/api/3/statuses",
            json={"scope": self._workflow_scope(project_id), "statuses": [status]},
        )
        if not isinstance(result, list):
            raise ValueError("Jira returned an unexpected status creation response.")
        return result

    def _read_workflow_status(self, status_id: str) -> dict[str, Any]:
        response: object = self.jira.get(
            "rest/api/3/statuses", params={"id": status_id}
        )
        if not isinstance(response, list):
            raise ValueError("Jira returned an unexpected status response.")
        status = next(
            (
                item
                for item in response
                if isinstance(item, dict) and item.get("id") == status_id
            ),
            None,
        )
        if status is None:
            raise ValueError("The requested Jira status is unavailable.")
        return status

    def _workflow_status_payloads(
        self,
        statuses: list[WorkflowStatusDefinition] | None,
        project_id: str | None,
    ) -> list[dict[str, Any]]:
        """Keep live metadata when Jira reuses status IDs in a workflow payload."""
        live_statuses: dict[str, dict[str, Any]] = {}
        payloads = []
        for status in statuses or []:
            payload = status.model_dump(by_alias=True, exclude_none=True)
            if status.id:
                if status.id not in live_statuses:
                    live_statuses[status.id] = self._read_workflow_status(status.id)
                current = live_statuses[status.id]
                if current.get("scope") not in (
                    self._workflow_scope(None),
                    self._workflow_scope(project_id),
                ):
                    raise ScopeViolationError(
                        "The reused status is outside the workflow's scope."
                    )
                payload.update(
                    name=current["name"],
                    statusCategory=current["statusCategory"],
                    description=current.get("description") or "",
                )
            payloads.append(payload)
        return payloads

    @handle_auth_errors("Jira status lookup")
    def get_workflow_status(
        self, status_id: str, *, project_key: str | None = None
    ) -> dict[str, Any]:
        """Read the metadata of a global or project-scoped Jira status."""
        project_id = self._workflow_project_id(project_key)
        status = self._read_workflow_status(status_id)
        if project_id is not None and status.get("scope") != self._workflow_scope(
            project_id
        ):
            raise ScopeViolationError(
                "The status is outside the requested project scope."
            )
        return status

    @handle_auth_errors("Jira status search")
    def search_workflow_statuses(
        self,
        *,
        project_key: str | None = None,
        name: str | None = None,
        start_at: int = 0,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Find Jira statuses by name and optional project scope."""
        project_id = self._workflow_project_id(project_key)
        params: dict[str, str | int | bool] = {"startAt": start_at, "maxResults": limit}
        if project_id is not None:
            params.update(projectId=project_id, includeGlobalStatuses="false")
        if name:
            params["searchString"] = name
        response = self.jira.get("rest/api/3/statuses/search", params=params)
        if not isinstance(response, dict) or not isinstance(
            response.get("values"), list
        ):
            raise ValueError("Jira returned an unexpected status search page.")
        if project_id is not None:
            return {
                **response,
                "values": [
                    status
                    for status in response["values"]
                    if status.get("scope") == self._workflow_scope(project_id)
                ],
            }
        return response

    @handle_auth_errors("Jira status description update")
    def update_workflow_status_description(
        self, status_id: str, description: str, *, project_key: str | None = None
    ) -> dict[str, Any]:
        """Update only the description of a status in the requested scope."""
        project_id = self._workflow_project_id(project_key)
        current = self._read_workflow_status(status_id)
        if current.get("scope") != self._workflow_scope(project_id):
            raise ScopeViolationError(
                "The status is outside the requested update scope."
            )
        if (current.get("description") or "") == description:
            return {"status": "unchanged", "status_id": status_id}
        self._put_api3(
            "statuses",
            {
                "statuses": [
                    {
                        "id": status_id,
                        "name": current["name"],
                        "statusCategory": current["statusCategory"],
                        "description": description,
                    }
                ]
            },
        )
        return {"status": "updated", "status_id": status_id}
