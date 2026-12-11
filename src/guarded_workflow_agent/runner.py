from dataclasses import dataclass
from typing import Any, Callable
import hashlib
import json

from .llm_client import ModelClientResult, generate_triage_decision
from .guardrails import build_refund_idempotency_key, evaluate_guardrails
from .schemas import FinalAgentOutput, ProposedWriteAction, TicketInput, WorkflowState
from .checkpoints import CheckpointStore


def hash_read_call(tool_name: str, args: dict[str, Any]) -> str:
    """Deterministic hash of (tool_name, sorted_args) for read deduplication."""
    canonical = json.dumps(
        {"tool_name": tool_name, "args": args}, sort_keys=True, default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class WorkflowRunner:
    store: CheckpointStore
    read_tools: dict[str, Callable[..., dict[str, Any]]]
    write_tools: dict[str, Callable[..., dict[str, Any]]]
    model_fn: Callable[[list[dict[str, str]]], str]
    max_steps: int = 6
    stagnation_limit: int = 2

    def _init_or_load_state(self, ticket: TicketInput) -> WorkflowState:
        existing = self.store.load(ticket.ticket_id)
        if existing is not None:
            return existing
        return WorkflowState(
            ticket_id=ticket.ticket_id,
            status="running",
            step_count=0,
            max_steps=self.max_steps,
            seen_call_hashes=[],
            tool_results=[],
            pending_approval=None,
            audit_log=[],
            fallback_info=None,
        )

    def _escalate_max_steps(
        self, state: WorkflowState, reason: str
    ) -> FinalAgentOutput:
        escalated = state.model_copy(
            update={
                "status": "escalated_max_steps",
                "fallback_info": {
                    "reason": reason,
                    "step_count": state.step_count,
                    "max_steps": state.max_steps,
                    "partial_tool_results_count": len(state.tool_results),
                },
            }
        )
        saved = self.store.save(
            escalated,
            event="escalated_max_steps",
            payload={
                "step_count": (saved_step := escalated.step_count),
                "max_steps": escalated.max_steps,
            },
        )
        return FinalAgentOutput(
            ticket_id=saved.ticket_id,
            outcome="fallback",
            summary=f"Escalated after reaching step limit ({saved_step}/{saved.max_steps}).",
            pending_approval=saved.pending_approval,
            fallback_info=saved.fallback_info,
            state=saved,
        )

    def _force_draft_or_escalate(
        self,
        state: WorkflowState,
        *,
        summary: str,
        outcome: str = "fallback",
        status: str = "fallback",
        decision: Any = None,
        fallback_reason: str = "read_stagnation",
    ) -> FinalAgentOutput:
        updated = state.model_copy(
            update={
                "status": status,
                "fallback_info": (
                    None
                    if outcome == "completed"
                    else {"reason": fallback_reason, "step_count": state.step_count}
                ),
            }
        )
        saved = self.store.save(
            updated,
            event=f"transition_{status}",
            payload={"summary": summary, "reason": fallback_reason},
        )
        return FinalAgentOutput(
            ticket_id=saved.ticket_id,
            outcome=outcome,  # "completed" or "fallback"
            summary=summary,
            decision=decision,
            pending_approval=saved.pending_approval,
            fallback_info=saved.fallback_info,
            state=saved,
        )

    def _run_write_action(
        self, state: WorkflowState, action: ProposedWriteAction
    ) -> tuple[WorkflowState, dict[str, Any]]:
        handler = self.write_tools.get(action.tool_name)
        if handler is None:
            result = {
                "ok": False,
                "error_code": "UNKNOWN_WRITE_TOOL",
                "message": f"No handler registered for write tool '{action.tool_name}'",
            }
        else:
            result = handler(**action.arguments, idempotency_key=action.idempotency_key)

        next_state = state.model_copy(
            update={
                "step_count": min(state.step_count + 1, state.max_steps),
                "tool_results": [
                    *state.tool_results,
                    {"tool": action.tool_name, "result": result},
                ],
            }
        )
        return next_state, result

    def run_ticket(
        self,
        ticket: TicketInput,
        *,
        customer_data: dict[str, Any] | None = None,
        order_data: dict[str, Any] | None = None,
        missing_data_flags: list[str] | None = None,
    ) -> FinalAgentOutput:
        state = self._init_or_load_state(ticket)
        state = self.store.save(
            state,
            event="workflow_started",
            payload={"ticket_id": ticket.ticket_id, "channel": ticket.channel},
        )

        stagnation_count = 0
        last_decision = None

        while True:
            # 1. Pre-step max_steps guard
            if state.step_count >= state.max_steps:
                return self._escalate_max_steps(
                    state, "Reached max_steps before executing next step"
                )

            prompt = (
                f"Ticket ID: {ticket.ticket_id}\n"
                f"Customer ID: {ticket.customer_id}\n"
                f"Channel: {ticket.channel}\n"
                f"Subject: {ticket.subject}\n"
                f"Body: {ticket.body}\n"
                f"Prior tool results: {json.dumps(state.tool_results, default=str)}"
            )
            llm_res: ModelClientResult = generate_triage_decision(
                prompt=prompt,
                model_fn=self.model_fn,
            )
            state = state.model_copy(update={"step_count": state.step_count + 1})

            if not llm_res.ok or llm_res.output is None:
                fallback_state = state.model_copy(
                    update={
                        "status": "fallback",
                        "fallback_info": {
                            "reason": llm_res.error_code or "SCHEMA_VALIDATION_FAILED",
                            "message": llm_res.error_message,
                            "attempts": llm_res.attempts,
                        },
                    }
                )
                saved = self.store.save(
                    fallback_state,
                    event="schema_failure_fallback",
                    payload={
                        "error_code": llm_res.error_code,
                        "attempts": llm_res.attempts,
                    },
                )
                return FinalAgentOutput(
                    ticket_id=saved.ticket_id,
                    outcome="fallback",
                    summary="Escalated to human due to schema validation failure; no write actions executed.",
                    fallback_info=saved.fallback_info,
                    state=saved,
                )

            triage = llm_res.output.decision
            last_decision = triage
            next_tool = llm_res.output.next_tool_call

            # 2. Deduplicate repeated read calls; escape if stagnating
            if next_tool is not None and next_tool.tool_name in self.read_tools:
                call_hash = hash_read_call(next_tool.tool_name, next_tool.arguments)
                if call_hash in state.seen_call_hashes:
                    stagnation_count += 1
                    state = self.store.save(
                        state,
                        event="duplicate_read_skipped",
                        payload={
                            "tool_name": next_tool.tool_name,
                            "hash": call_hash,
                            "stagnation": stagnation_count,
                        },
                    )
                    if stagnation_count >= self.stagnation_limit:
                        return self._force_draft_or_escalate(
                            state,
                            summary=f"Stagnated on repeated read call '{next_tool.tool_name}'; drafted response/escalation.",
                            outcome="completed",
                            status="completed",
                            decision=triage,
                            fallback_reason="read_call_stagnation",
                        )
                    continue

                stagnation_count = 0
                read_fn = self.read_tools[next_tool.tool_name]
                read_out = read_fn(**next_tool.arguments)
                state = state.model_copy(
                    update={
                        "seen_call_hashes": [*state.seen_call_hashes, call_hash],
                        "tool_results": [
                            *state.tool_results,
                            {"tool": next_tool.tool_name, "result": read_out},
                        ],
                    }
                )
                state = self.store.save(
                    state,
                    event="read_tool_executed",
                    payload={
                        "tool_name": next_tool.tool_name,
                        "ok": read_out.get("ok", False),
                    },
                )
                continue

            # 3. Evaluate deterministic policies on proposed write actions
            proposed_writes = list(triage.proposed_actions)
            if next_tool is not None and next_tool.tool_name not in self.read_tools:
                proposed_writes.append(next_tool)

            for action in proposed_writes:
                policy_eval = evaluate_guardrails(
                    decision=triage,
                    customer_data=customer_data,
                    order_data=order_data,
                    action_arguments=action.arguments,
                    missing_data_flags=missing_data_flags,
                )
                if policy_eval.requires_human_approval:
                    paused_state = state.model_copy(
                        update={
                            "status": "awaiting_human_approval",
                            "pending_approval": action,
                        }
                    )
                    saved = self.store.save(
                        paused_state,
                        event="awaiting_human_approval",
                        payload={
                            "tool_name": action.tool_name,
                            "reasons": policy_eval.approval_reasons,
                            "blocked_automated": policy_eval.block_automated_execution,
                        },
                    )
                    return FinalAgentOutput(
                        ticket_id=saved.ticket_id,
                        outcome="paused",
                        summary=f"Awaiting human approval for '{action.tool_name}': {'; '.join(policy_eval.approval_reasons)}",
                        decision=triage,
                        pending_approval=saved.pending_approval,
                        state=saved,
                    )

                # Safe auto-approved write execution
                state, write_res = self._run_write_action(state, action)
                state = self.store.save(
                    state,
                    event="write_tool_executed",
                    payload={
                        "tool_name": action.tool_name,
                        "ok": write_res.get("ok", False),
                    },
                )

            completed_state = state.model_copy(
                update={"status": "completed", "pending_approval": None}
            )
            saved = self.store.save(
                completed_state,
                event="workflow_completed",
                payload={"category": triage.category, "priority": triage.priority},
            )
            return FinalAgentOutput(
                ticket_id=saved.ticket_id,
                outcome="completed",
                summary=f"Completed triage ({triage.category}, {triage.priority}): {triage.rationale}",
                decision=last_decision,
                state=saved,
            )

    def resume_ticket(
        self,
        ticket_id: str,
        decision: str,
        edited_args: dict[str, Any] | None = None,
        *,
        customer_data: dict[str, Any] | None = None,
        order_data: dict[str, Any] | None = None,
        missing_data_flags: list[str] | None = None,
    ) -> FinalAgentOutput:
        state = self.store.load(ticket_id)
        if state is None:
            raise ValueError(f"No checkpoint found for ticket_id '{ticket_id}'")

        if state.step_count >= state.max_steps:
            return self._escalate_max_steps(state, "Reached max_steps before resuming")

        if state.pending_approval is None:
            raise ValueError(f"Ticket '{ticket_id}' has no pending_approval to resume")

        action = state.pending_approval
        normalized_decision = decision.strip().lower()

        if normalized_decision == "reject":
            rejected_state = state.model_copy(
                update={"status": "completed", "pending_approval": None}
            )
            saved = self.store.save(
                rejected_state,
                event="human_approval_rejected",
                payload={"tool_name": action.tool_name},
            )
            return FinalAgentOutput(
                ticket_id=saved.ticket_id,
                outcome="completed",
                summary=f"Proposed action '{action.tool_name}' was rejected by reviewer; workflow completed.",
                state=saved,
            )

        if normalized_decision == "edit":
            if not edited_args:
                raise ValueError("edited_args must be provided when decision is 'edit'")
            merged_args = {**action.arguments, **edited_args}
            updated_key = action.idempotency_key
            if "invoice_id" in merged_args and "amount_cents" in merged_args:
                updated_key = build_refund_idempotency_key(
                    ticket_id=ticket_id,
                    invoice_id=str(merged_args["invoice_id"]),
                    amount_cents=int(merged_args["amount_cents"]),
                )
            action = ProposedWriteAction.model_validate(
                {
                    "tool_name": action.tool_name,
                    "idempotency_key": updated_key,
                    "arguments": merged_args,
                }
            )
            policy_eval = evaluate_guardrails(
                decision=None,
                customer_data=customer_data,
                order_data=order_data,
                action_arguments=action.arguments,
                missing_data_flags=missing_data_flags,
            )
            if policy_eval.block_automated_execution:
                blocked_state = state.model_copy(
                    update={
                        "status": "fallback",
                        "pending_approval": action,
                        "fallback_info": {"reasons": policy_eval.approval_reasons},
                    }
                )
                saved = self.store.save(
                    blocked_state,
                    event="edited_action_blocked",
                    payload={"reasons": policy_eval.approval_reasons},
                )
                return FinalAgentOutput(
                    ticket_id=saved.ticket_id,
                    outcome="fallback",
                    summary="Edited action blocked by policy guardrails; escalated.",
                    pending_approval=saved.pending_approval,
                    fallback_info=saved.fallback_info,
                    state=saved,
                )
        elif normalized_decision != "approve":
            raise ValueError(
                f"Unsupported resume decision '{decision}'. Expected 'approve', 'edit', or 'reject'."
            )

        state, write_res = self._run_write_action(state, action)
        completed_state = state.model_copy(
            update={"status": "completed", "pending_approval": None}
        )
        saved = self.store.save(
            completed_state,
            event=f"resumed_{normalized_decision}",
            payload={"tool_name": action.tool_name, "ok": write_res.get("ok", False)},
        )
        return FinalAgentOutput(
            ticket_id=saved.ticket_id,
            outcome="completed",
            summary=f"Resumed via '{normalized_decision}' and executed '{action.tool_name}'.",
            state=saved,
        )
