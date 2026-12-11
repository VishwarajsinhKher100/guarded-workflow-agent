from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TicketInput(StrictBaseModel):
    ticket_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    subject: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)
    channel: Literal["email", "chat", "web", "api", "phone"]


class ProposedWriteAction(StrictBaseModel):
    tool_name: str = Field(..., min_length=1)
    idempotency_key: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class TriageDecision(StrictBaseModel):
    category: str = Field(..., min_length=1)
    priority: Literal["low", "medium", "high", "urgent"] = "medium"
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str = Field(..., min_length=1)
    proposed_actions: list[ProposedWriteAction] = Field(default_factory=list)


class AuditEntry(StrictBaseModel):
    step: int = Field(..., ge=0)
    event: str = Field(..., min_length=1)
    detail: dict[str, Any] = Field(default_factory=dict)


class WorkflowState(StrictBaseModel):
    ticket_id: str = Field(..., min_length=1)
    status: Literal[
        "running",
        "paused",
        "awaiting_human_approval",
        "completed",
        "fallback",
        "escalated_max_steps",
    ] = "running"
    step_count: int = Field(default=0, ge=0)
    max_steps: int = Field(..., ge=1)
    seen_call_hashes: list[str] = Field(default_factory=list)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    pending_approval: ProposedWriteAction | None = None
    audit_log: list[AuditEntry] = Field(default_factory=list)
    fallback_info: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_bounds_and_status(self) -> "WorkflowState":
        if self.step_count > self.max_steps:
            raise ValueError("step_count cannot exceed max_steps")
        if (
            self.status in ("paused", "awaiting_human_approval")
            and self.pending_approval is None
        ):
            raise ValueError(
                f"pending_approval is required when status is '{self.status}'"
            )
        if (
            self.status in ("fallback", "escalated_max_steps")
            and not self.fallback_info
        ):
            raise ValueError(
                f"fallback_info is required when status is '{self.status}'"
            )
        return self


class FinalAgentOutput(StrictBaseModel):
    ticket_id: str = Field(..., min_length=1)
    outcome: Literal["paused", "completed", "fallback"]
    summary: str = Field(..., min_length=1)
    decision: TriageDecision | None = None
    pending_approval: ProposedWriteAction | None = None
    fallback_info: dict[str, Any] | None = None
    state: WorkflowState | None = None
