"""Jira Cloud project-owned workflow schemes and their asynchronous updates."""

from threading import Lock
from typing import Any
from urllib.parse import urlsplit

from cachetools import TTLCache

from ..exceptions import ScopeViolationError
from ..models.jira.workflow_requests import WorkflowAssignmentMapping
from ..utils.decorators import handle_auth_errors
from .scope import allowed_project_keys
from .workflows import WorkflowsMixin

# Jira's completed task payload has no structured project identifier.
_PROJECT_TASKS: TTLCache[tuple[str, str, str], bool] = TTLCache(
    maxsize=1024, ttl=24 * 60 * 60
)
_PROJECT_TASKS_LOCK = Lock()


class WorkflowSchemesMixin(WorkflowsMixin):
    """Read project workflow schemes and change one issue type assignment."""

    def _scheme_project_id(self, project_key: str) -> str:
        project_id = self._workflow_project_id(project_key)
        if project_id is None:
            raise ValueError("A project key is required.")
        return project_id

    def _read_project_scheme(self, project_id: str) -> dict[str, Any]:
        response: object = self.jira.post(
            "rest/api/3/workflowscheme/read", json={"projectIds": [project_id]}
        )
        if (
            not isinstance(response, list)
            or len(response) != 1
            or not isinstance(response[0], dict)
        ):
            raise ValueError(
                "Jira did not return one workflow scheme for this project."
            )
        scheme = response[0]
        scope = scheme.get("scope")
        if scope != self._workflow_scope(project_id) and (
            scope != self._workflow_scope(None) or allowed_project_keys(self.config)
        ):
            raise ScopeViolationError(
                "The workflow scheme is outside the requested project scope."
            )
        return scheme

    @handle_auth_errors("Jira workflow scheme read")
    def get_project_workflow_scheme(self, project_key: str) -> dict[str, Any]:
        """Read the effective workflow scheme for a project."""
        return self._read_project_scheme(self._scheme_project_id(project_key))

    def _remember_scheme_task(self, project_id: str, task_id: str) -> None:
        with _PROJECT_TASKS_LOCK:
            _PROJECT_TASKS[(self.jira.url.rstrip("/"), project_id, task_id)] = True

    @handle_auth_errors("Jira task status")
    def get_workflow_task(
        self, task_id: str, *, project_key: str | None = None
    ) -> dict[str, Any]:
        """Get a Jira task with project provenance when a project is required."""
        if not task_id.isascii() or not task_id.isdecimal():
            raise ValueError("task_id must be a numeric Jira task ID.")
        project_id = self._workflow_project_id(project_key)
        if project_id is not None:
            with _PROJECT_TASKS_LOCK:
                known = (
                    self.jira.url.rstrip("/"),
                    project_id,
                    task_id,
                ) in _PROJECT_TASKS
            if not known:
                scheme = self._read_project_scheme(project_id)
                if (
                    scheme.get("scope") != self._workflow_scope(project_id)
                    or str(scheme.get("taskId")) != task_id
                ):
                    raise ScopeViolationError(
                        "Jira task is outside the configured project scope or could not be verified."
                    )
                self._remember_scheme_task(project_id, task_id)
        response = self.jira.get(f"rest/api/3/task/{task_id}")
        if not isinstance(response, dict) or str(response.get("id")) != task_id:
            raise ValueError("Jira did not return the requested task.")
        return response

    @staticmethod
    def _change_type_assignment(
        scheme: dict[str, Any], issue_type_id: str, workflow_id: str
    ) -> tuple[str, list[dict[str, Any]]]:
        """Build the full replacement association list with one changed type."""
        rows = scheme.get("workflowsForIssueTypes")
        if not isinstance(rows, list):
            raise ValueError(
                "Jira did not provide workflow assignments for the scheme."
            )
        associations: dict[str, list[str]] = {}
        assigned_types: set[str] = set()
        source_id: str | None = None
        for row in rows:
            current_id = (
                (row.get("workflow") or {}).get("id") if isinstance(row, dict) else None
            )
            types = row.get("issueTypeIds") if isinstance(row, dict) else None
            if (
                not isinstance(current_id, str)
                or not current_id
                or not isinstance(types, list)
                or any(not isinstance(id_, str) or not id_ for id_ in types)
                or len(set(types)) != len(types)
                or assigned_types.intersection(types)
            ):
                raise ValueError(
                    "Jira returned incomplete or duplicate issue type assignments."
                )
            assigned_types.update(types)
            associations.setdefault(current_id, []).extend(types)
            if issue_type_id in types:
                source_id = current_id
        if source_id is None:
            raise ValueError(
                "The issue type is not explicitly assigned in this project scheme."
            )
        if source_id != workflow_id:
            associations[source_id].remove(issue_type_id)
            associations.setdefault(workflow_id, []).append(issue_type_id)
        return source_id, [
            {"workflowId": id_, "issueTypeIds": types}
            for id_, types in associations.items()
            if types
        ]

    @staticmethod
    def _required_status_mappings(
        plan: dict[str, Any], issue_type_id: str, source_id: str, target_id: str
    ) -> set[str]:
        required: set[str] = set()
        for row in plan.get("statusMappingsByIssueTypes", []):
            if row["statusIds"] and row["issueTypeId"] != issue_type_id:
                raise ValueError("Jira requested migration for another issue type.")
            required.update(row["statusIds"])
        for row in plan.get("statusMappingsByWorkflows", []):
            if row["statusIds"] and (
                row["sourceWorkflowId"],
                row["targetWorkflowId"],
            ) != (source_id, target_id):
                raise ValueError(
                    "Jira requested migration for a different workflow pair."
                )
            required.update(row["statusIds"])
        return required

    def _post_scheme_update(
        self, project_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        # Jira sends a 303 with a task Location. Preserve it instead of
        # redirecting automatically, then poll through the authenticated client.
        client = self.jira
        response = client._session.post(
            client.url.rstrip("/") + "/rest/api/3/workflowscheme/update",
            json=payload,
            headers=client.default_headers,
            allow_redirects=False,
            timeout=client.timeout,
            verify=client.verify_ssl,
            proxies=dict(client.proxies) if client.proxies else None,
            cert=client.cert,
        )
        if response.status_code == 303:
            location = urlsplit(response.headers.get("Location", ""))
            task_id = location.path.removeprefix("/rest/api/3/task/")
            upstream = urlsplit(client.url)
            if (
                (location.netloc and location.netloc != upstream.netloc)
                or (location.scheme and location.scheme != upstream.scheme)
                or not task_id.isascii()
                or not task_id.isdecimal()
                or not location.path.startswith("/rest/api/3/task/")
            ):
                raise ValueError(
                    "Jira accepted the update but returned no usable task location. Read the scheme before retrying."
                )
            self._remember_scheme_task(project_id, task_id)
            return {"status": "submitted", "task_id": task_id}
        client.raise_for_status(response)
        if response.status_code not in (200, 204):
            raise ValueError(
                "Jira returned an unexpected workflow scheme update response."
            )
        return {"status": "updated"}

    @handle_auth_errors("Jira workflow assignment")
    def assign_workflow_to_issue_type(
        self,
        project_key: str,
        issue_type_id: str,
        workflow_id: str,
        *,
        status_mappings: list[WorkflowAssignmentMapping] | None = None,
        validate_only: bool = False,
    ) -> dict[str, Any]:
        """Assign a project-owned workflow to exactly one issue type."""
        project_id = self._scheme_project_id(project_key)
        scheme = self._read_project_scheme(project_id)
        expected_scope = self._workflow_scope(project_id)
        if scheme.get("scope") != expected_scope:
            raise ScopeViolationError(
                "The workflow scheme must be owned by this project."
            )
        if scheme.get("taskId"):
            task_id = str(scheme["taskId"])
            if task_id.isascii() and task_id.isdecimal():
                self._remember_scheme_task(project_id, task_id)
            return {"status": "pending", "task_id": task_id}
        source_id, associations = self._change_type_assignment(
            scheme, issue_type_id, workflow_id
        )
        if source_id == workflow_id:
            return {
                "status": "unchanged",
                "workflow_id": workflow_id,
                "issue_type_id": issue_type_id,
            }

        response = self.jira.post(
            "rest/api/3/workflows", json={"workflowIds": [workflow_id]}
        )
        candidates = response.get("workflows", []) if isinstance(response, dict) else []
        if not any(
            workflow.get("id") == workflow_id
            and workflow.get("scope") == expected_scope
            for workflow in candidates
        ):
            raise ScopeViolationError(
                "The destination workflow must be owned by this project."
            )
        payload = {"id": scheme["id"], "workflowsForIssueTypes": associations}
        # The REST API accepts defaultWorkflowId only for global schemes. For
        # a team-managed scheme Jira retains its default when the field is absent.
        plan = self.jira.post("rest/api/3/workflowscheme/update/mappings", json=payload)
        if not isinstance(plan, dict):
            raise ValueError("Jira did not return a workflow migration plan.")
        required = self._required_status_mappings(
            plan, issue_type_id, source_id, workflow_id
        )
        if validate_only:
            return {
                "status": "planned",
                "issue_type_id": issue_type_id,
                "workflow_id": workflow_id,
                "required_status_ids": sorted(required),
                "migration_plan": plan,
            }
        mappings = status_mappings or []
        from_ids = {mapping.old_status_id for mapping in mappings}
        if len(from_ids) != len(mappings) or from_ids != required:
            raise ValueError(
                "Supply exactly one mapping for each required source status. Read the validation plan."
            )
        if mappings:
            target_ids = {
                status_id
                for row in plan.get("statusesPerWorkflow", [])
                if row["workflowId"] == workflow_id
                for status_id in row["statuses"]
            }
            if any(mapping.new_status_id not in target_ids for mapping in mappings):
                raise ValueError(
                    "Each destination status must belong to the new workflow."
                )
            payload["statusMappingsByIssueTypeOverride"] = [
                {
                    "issueTypeId": issue_type_id,
                    "statusMappings": [
                        mapping.model_dump(by_alias=True) for mapping in mappings
                    ],
                }
            ]
        version = scheme.get("version")
        if (
            not isinstance(version, dict)
            or not version.get("id")
            or version.get("versionNumber") is None
        ):
            raise ValueError(
                "Jira did not return the scheme revision needed for a safe update."
            )
        payload.update(
            name=scheme["name"],
            description=scheme.get("description") or "",
            version=version,
        )
        return self._post_scheme_update(project_id, payload)
