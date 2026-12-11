"""Jira Cloud workflow and status operations."""

from typing import Any
from urllib.parse import parse_qs, urlsplit

from requests.exceptions import HTTPError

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
    ) -> dict[str, Any]:
        """List visible Jira Cloud workflows or return exact-name definitions."""
        project_id = self._workflow_project_id(project_key)

        params: dict[str, str | int] = {
            "startAt": start_at,
            "maxResults": limit,
            "orderBy": "name",
        }
        if project_id is not None:
            params["projectId"] = int(project_id)

        name = name.strip() if name else None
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
            result["workflows"] = [
                {key: value for key, value in workflow.items() if key in summary_fields}
                for workflow in values
            ]
            return result

        matches = [
            workflow
            for workflow in values
            if workflow["name"].casefold() == name.casefold()
        ]
        references = {
            status["statusReference"]
            for workflow in matches
            for status in workflow.get("statuses", [])
        }
        result["workflows"] = matches
        result["statuses"] = [
            status
            for status in page.get("statuses", [])
            if status.get("statusReference") in references
        ]
        return result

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
            "statuses": [
                status.model_dump(by_alias=True, exclude_none=True)
                for status in status_definitions or []
            ],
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
            "statuses": [
                status.model_dump(by_alias=True, exclude_none=True)
                for status in status_definitions or []
            ],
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
