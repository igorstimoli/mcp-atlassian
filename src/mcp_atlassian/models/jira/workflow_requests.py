"""Inputs for Jira Cloud workflow and status administration."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

StatusCategory = Literal["TODO", "IN_PROGRESS", "DONE"]


class WorkflowRequestModel(BaseModel):
    """Keep Python field names readable and use Jira's names in requests."""

    model_config = ConfigDict(extra="forbid", alias_generator=to_camel)


class WorkflowAssignmentMapping(BaseModel):
    """Mapping of two Jira status IDs for an issue type workflow change."""

    model_config = ConfigDict(extra="forbid")

    old_status_id: str = Field(pattern=r"^\d+$", serialization_alias="oldStatusId")
    new_status_id: str = Field(pattern=r"^\d+$", serialization_alias="newStatusId")


class WorkflowStatusDefinition(WorkflowRequestModel):
    """A status to reuse by ID or create as part of a workflow."""

    name: str = Field(min_length=1)
    status_category: StatusCategory
    status_reference: str = Field(min_length=1)
    id: str | None = None
    description: str | None = None


class WorkflowGraph(WorkflowRequestModel):
    """Complete status and transition definitions in Jira's REST format."""

    statuses: list[dict[str, Any]] = Field(
        description="Workflow status layouts with statusReference and properties."
    )
    transitions: list[dict[str, Any]] = Field(
        description=(
            "Transitions with type, links and toStatusReference. Jira v3 rule "
            "objects such as conditions, validators and actions are accepted."
        )
    )
    description: str | None = None
    start_point_layout: dict[str, Any] | None = None
    looped_transition_container_layout: dict[str, Any] | None = None


class WorkflowCreateDefinition(WorkflowGraph):
    """Definition of a new workflow."""

    name: str = Field(min_length=1)


class WorkflowVersion(WorkflowRequestModel):
    """Current workflow revision, as returned by Jira."""

    id: str = Field(min_length=1)
    version_number: int = Field(ge=0)


class WorkflowUpdateDefinition(WorkflowGraph):
    """Replacement definition for one existing workflow revision."""

    id: str = Field(min_length=1)
    version: WorkflowVersion
    change_summary: str | None = None
    default_status_mappings: list[dict[str, Any]] | None = None
    status_mappings: list[dict[str, Any]] | None = None
