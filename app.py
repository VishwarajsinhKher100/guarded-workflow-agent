from pathlib import Path
from typing import Any, Callable
import json
import sqlite3
import uuid

import streamlit as st
from pydantic import ValidationError

from guarded_workflow_agent.checkpoints import CheckpointStore
from guarded_workflow_agent.cli import build_runner, list_paused_tickets
from guarded_workflow_agent.guardrails import (
    REFUND_APPROVAL_THRESHOLD_CENTS,
    build_refund_idempotency_key,
    evaluate_guardrails,
)
from guarded_workflow_agent.schemas import (
    FinalAgentOutput,
    TicketInput,
    TriageDecision,
    WorkflowState,
)


WORKFLOW_STATUSES = (
    "running",
    "paused",
    "awaiting_human_approval",
    "completed",
    "fallback",
    "escalated_max_steps",
)

PRESETS: dict[str, dict[str, Any]] = {
    "auto_refund": {
        "label": "Auto-approved refund",
        "ticket_id": "DEMO-REFUND",
        "subject": "Refund for a small duplicate charge",
        "body": "Please refund the $15.00 duplicate charge on invoice INV-DEMO.",
        "scenario": "auto_refund",
        "missing_data_flags": "",
        "max_steps": 6,
    },
    "high_value_refund": {
        "label": "High-value refund",
        "ticket_id": "DEMO-HIGH-REFUND",
        "subject": "Refund for a large duplicate charge",
        "body": "Please refund the $40.00 duplicate charge on invoice INV-DEMO.",
        "scenario": "high_value_refund",
        "missing_data_flags": "",
        "max_steps": 6,
    },
    "missing_billing": {
        "label": "Missing billing data",
        "ticket_id": "DEMO-MISSING-BILLING",
        "subject": "Refund request with missing invoice details",
        "body": "Please refund this charge, but I cannot find the invoice.",
        "scenario": "missing_billing",
        "missing_data_flags": "invoice details unavailable",
        "max_steps": 6,
    },
    "max_steps": {
        "label": "Max-steps escalation",
        "ticket_id": "DEMO-MAX-STEPS",
        "subject": "Check the billing profile",
        "body": "Please look up my billing profile.",
        "scenario": "max_steps",
        "missing_data_flags": "",
        "max_steps": 1,
    },
}


def _apply_preset(preset_name: str) -> None:
    preset = PRESETS[preset_name]
    st.session_state["ticket_id"] = (
        f"{preset['ticket_id']}-{uuid.uuid4().hex[:6].upper()}"
    )
    st.session_state["customer_id"] = "CUST-1"
    st.session_state["subject"] = preset["subject"]
    st.session_state["body"] = preset["body"]
    st.session_state["channel"] = "email"
    st.session_state["customer_data_json"] = ""
    st.session_state["order_data_json"] = ""
    st.session_state["missing_data_flags"] = preset["missing_data_flags"]
    st.session_state["max_steps"] = preset["max_steps"]
    st.session_state["sample_scenario"] = preset["scenario"]
    st.session_state["last_output"] = None


def _parse_optional_json_object(raw_value: str, label: str) -> dict[str, Any] | None:
    if not raw_value.strip():
        return None
    value = json.loads(raw_value)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _make_sample_model(
    scenario: str, ticket: TicketInput
) -> Callable[[list[dict[str, str]]], str]:
    def model_fn(_messages: list[dict[str, str]]) -> str:
        decision: dict[str, Any] = {
            "category": "billing_refund",
            "priority": "medium",
            "confidence": 0.95,
            "rationale": "Sample refund evaluated against the workflow guardrails.",
            "proposed_actions": [],
        }
        response: dict[str, Any] = {
            "decision": decision,
            "next_tool_call": None,
        }

        if scenario == "max_steps":
            decision.update(
                {
                    "category": "billing_lookup",
                    "rationale": "Sample lookup repeats until the configured step limit.",
                }
            )
            response["next_tool_call"] = {
                "tool_name": "get_customer_profile",
                "idempotency_key": "sample_read_step",
                "arguments": {"customer_id": ticket.customer_id},
            }
        else:
            amount_cents = 4000 if scenario == "high_value_refund" else 1500
            if scenario == "high_value_refund":
                decision["priority"] = "high"
            invoice_id = "INV-DEMO"
            decision["proposed_actions"] = [
                {
                    "tool_name": "issue_invoice_refund",
                    "idempotency_key": build_refund_idempotency_key(
                        ticket.ticket_id, invoice_id, amount_cents
                    ),
                    "arguments": {
                        "ticket_id": ticket.ticket_id,
                        "invoice_id": invoice_id,
                        "amount_cents": amount_cents,
                    },
                }
            ]

        return json.dumps(response)

    return model_fn


def _render_final_output(output: FinalAgentOutput | dict[str, Any]) -> None:
    data = (
        output.model_dump(mode="json")
        if isinstance(output, FinalAgentOutput)
        else output
    )
    st.write("Outcome", data["outcome"])
    st.write("Summary", data["summary"])
    st.write("Decision")
    st.json(data.get("decision"))
    st.write("Pending approval")
    st.json(data.get("pending_approval"))
    st.write("Fallback information")
    st.json(data.get("fallback_info"))
    st.write("Workflow state")
    st.json(data.get("state"))


def _approval_context_key(store_type: str, store_path: Path, ticket_id: str) -> str:
    return f"{store_type}:{store_path.resolve()}:{ticket_id}"


def _known_states(store: CheckpointStore) -> dict[str, WorkflowState]:
    states: dict[str, WorkflowState] = {}
    for item in list_paused_tickets(store):
        state = store.load(item["ticket_id"])
        if state is not None:
            states[state.ticket_id] = state
    for status in WORKFLOW_STATUSES:
        for state in store.list_by_status(status):
            states[state.ticket_id] = state
    return states


def _render_state(state: WorkflowState) -> None:
    st.write("Status", state.status)
    st.write("Ticket ID", state.ticket_id)
    st.write("Steps", f"{state.step_count} / {state.max_steps}")
    st.write("Pending approval")
    st.json(
        state.pending_approval.model_dump(mode="json")
        if state.pending_approval is not None
        else None
    )
    st.write("Fallback information")
    st.json(state.fallback_info)
    st.write("Tool results")
    st.json(state.tool_results)
    st.write("Seen call hashes")
    st.json(state.seen_call_hashes)
    st.write("Audit log (stored in chronological order)")
    st.json([entry.model_dump(mode="json") for entry in state.audit_log])
    with st.expander("Full checkpoint state"):
        st.json(state.model_dump(mode="json"))


st.set_page_config(page_title="Customer support triage", page_icon=":material/support_agent:")
st.title("Customer support triage")
st.caption("Run guarded ticket workflows, review pending actions, and inspect checkpoints.")

st.session_state.setdefault("last_output", None)
st.session_state.setdefault("approval_contexts", {})
st.session_state.setdefault("inspected_state", None)
st.session_state.setdefault("ticket_id", "TKT-101")
st.session_state.setdefault("customer_id", "CUST-1")
st.session_state.setdefault("subject", "Duplicate charge on invoice")
st.session_state.setdefault("body", "Please refund the extra charge.")
st.session_state.setdefault("channel", "email")
st.session_state.setdefault("customer_data_json", "")
st.session_state.setdefault("order_data_json", "")
st.session_state.setdefault("missing_data_flags", "")
st.session_state.setdefault("max_steps", 6)
st.session_state.setdefault("sample_scenario", "standard")
st.session_state.setdefault("json_store_path", ".checkpoints")
st.session_state.setdefault("sqlite_store_path", ".checkpoints/workflows.sqlite")

with st.sidebar:
    st.header("Checkpoint storage")
    store_choice = st.selectbox(
        "Backend",
        ["JSON directory", "SQLite database"],
        key="store_choice",
    )
    if store_choice == "JSON directory":
        store_type = "json"
        store_path_value = st.text_input(
            "Checkpoint directory", key="json_store_path"
        )
    else:
        store_type = "sqlite"
        store_path_value = st.text_input(
            "SQLite path (.db or .sqlite)", key="sqlite_store_path"
        )

    store_path = Path(store_path_value).expanduser()
    storage_error = None
    if not store_path_value.strip():
        storage_error = "Enter a checkpoint path."
    elif store_type == "sqlite" and store_path.suffix.lower() not in {
        ".db",
        ".sqlite",
    }:
        storage_error = "SQLite checkpoint paths must end in .db or .sqlite."

    if storage_error:
        st.error(storage_error)
        workflow_runner = None
    else:
        try:
            workflow_runner, _ = build_runner(
                store_type=store_type,
                store_path=store_path,
            )
        except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
            st.error(f"Could not open checkpoint storage: {exc}")
            workflow_runner = None

if workflow_runner is None:
    st.warning("Set a valid checkpoint backend and path in the sidebar to continue.")
    st.stop()

store = workflow_runner.store

st.header("Ticket submission and workflow runner")
st.write("Quick-fill a workflow scenario")
preset_columns = st.columns(4)
for column, (preset_name, preset) in zip(preset_columns, PRESETS.items()):
    column.button(
        preset["label"],
        key=f"preset_{preset_name}",
        on_click=_apply_preset,
        args=(preset_name,),
        width="stretch",
    )

if st.session_state["sample_scenario"] != "standard":
    scenario_label = PRESETS.get(
        next(
            (
                name
                for name, preset in PRESETS.items()
                if preset["scenario"] == st.session_state["sample_scenario"]
            ),
            "",
        ),
        {},
    ).get("label", "Custom")
    st.caption(f"Selected sample: {scenario_label}")

with st.form("ticket_submission"):
    ticket_columns = st.columns(2)
    ticket_id = ticket_columns[0].text_input("Ticket ID", key="ticket_id")
    customer_id = ticket_columns[1].text_input("Customer ID", key="customer_id")
    subject = st.text_input("Subject", key="subject")
    body = st.text_area("Ticket body", key="body", height=120)
    channel = st.selectbox(
        "Channel",
        ["email", "chat", "web", "api", "phone"],
        key="channel",
    )
    with st.expander("Optional context and guardrail overrides"):
        customer_data_json = st.text_area(
            "Customer data (JSON object)",
            key="customer_data_json",
            placeholder='{"cancellation_request": "full_account"}',
        )
        order_data_json = st.text_area(
            "Order data (JSON object)",
            key="order_data_json",
            placeholder='{"amount_cents": 4000}',
        )
        missing_data_flags = st.text_input(
            "Missing-data flags (comma-separated)",
            key="missing_data_flags",
            placeholder="invoice details unavailable",
        )
        max_steps = st.number_input(
            "Maximum workflow steps",
            min_value=1,
            step=1,
            key="max_steps",
        )
    run_ticket = st.form_submit_button(
        "Run ticket", key="submit_ticket", type="primary"
    )

if run_ticket:
    st.session_state["last_output"] = None
    try:
        ticket = TicketInput.model_validate(
            {
                "ticket_id": ticket_id,
                "customer_id": customer_id,
                "subject": subject,
                "body": body,
                "channel": channel,
            }
        )
        customer_data = _parse_optional_json_object(
            customer_data_json, "Customer data"
        )
        order_data = _parse_optional_json_object(order_data_json, "Order data")
        flags = [flag.strip() for flag in missing_data_flags.split(",") if flag.strip()]
        scenario = st.session_state["sample_scenario"]
        model_fn = (
            None
            if scenario == "standard"
            else _make_sample_model(scenario, ticket)
        )
        workflow_runner, _ = build_runner(
            store_type=store_type,
            store_path=store_path,
            model_fn=model_fn,
            max_steps=int(max_steps),
        )
        output = workflow_runner.run_ticket(
            ticket,
            customer_data=customer_data,
            order_data=order_data,
            missing_data_flags=flags,
        )
        st.session_state["last_output"] = output.model_dump(mode="json")
        context_key = _approval_context_key(store_type, store_path, ticket.ticket_id)
        st.session_state["approval_contexts"][context_key] = {
            "customer_data": customer_data,
            "order_data": order_data,
            "missing_data_flags": flags,
            "decision": (
                output.decision.model_dump(mode="python")
                if output.decision is not None
                else None
            ),
        }
    except json.JSONDecodeError as exc:
        st.error(f"Invalid JSON in the optional context: {exc}")
    except ValidationError as exc:
        st.error(f"Ticket or workflow validation failed: {exc}")
    except ValueError as exc:
        st.error(f"Could not run the ticket: {exc}")
    except (OSError, RuntimeError, sqlite3.Error, TypeError) as exc:
        st.error(f"Workflow runtime error: {exc}")

if st.session_state["last_output"] is not None:
    with st.container(border=True):
        st.subheader("Latest workflow output")
        _render_final_output(st.session_state["last_output"])

st.header("Human-in-the-loop approval queue")
try:
    checkpoint_states = _known_states(store)
except json.JSONDecodeError as exc:
    st.error(f"Could not read checkpoint JSON: {exc}")
    checkpoint_states = {}
except ValidationError as exc:
    st.error(f"Checkpoint validation failed: {exc}")
    checkpoint_states = {}
except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
    st.error(f"Could not list checkpoints: {exc}")
    checkpoint_states = {}

approval_states = [
    state
    for state in checkpoint_states.values()
    if state.pending_approval is not None
    or state.status in {"awaiting_human_approval", "paused"}
]
if not approval_states:
    st.info("No tickets are waiting for human approval.")

for state in sorted(approval_states, key=lambda item: item.ticket_id):
    with st.container(border=True):
        st.subheader(state.ticket_id)
        st.caption(f"Status: {state.status}")
        action = state.pending_approval
        if action is None:
            st.warning("This checkpoint is marked for review but has no pending action.")
            continue

        st.write("Tool", action.tool_name)
        st.write("Idempotency key", action.idempotency_key)
        st.write("Arguments")
        st.json(action.arguments)

        context_key = _approval_context_key(store_type, store_path, state.ticket_id)
        context = st.session_state["approval_contexts"].get(context_key, {})
        try:
            decision_data = context.get("decision")
            decision = (
                TriageDecision.model_validate(decision_data)
                if decision_data is not None
                else None
            )
            evaluation = evaluate_guardrails(
                decision=decision,
                customer_data=context.get("customer_data"),
                order_data=context.get("order_data"),
                action_arguments=action.arguments,
                missing_data_flags=context.get("missing_data_flags"),
            )
            st.write("Guardrail evaluation")
            st.write("Requires human approval", evaluation.requires_human_approval)
            st.write(
                "Automated execution blocked",
                evaluation.block_automated_execution,
            )
            if evaluation.approval_reasons:
                for reason in evaluation.approval_reasons:
                    st.warning(reason)
            else:
                st.info(
                    "No additional guardrail reason was recoverable from the stored context."
                )
        except (TypeError, ValueError, ValidationError) as exc:
            st.warning(f"Could not evaluate guardrails for this action: {exc}")

        with st.form(f"approval_form_{state.ticket_id}"):
            edited_json = st.text_area(
                "Edited action arguments (JSON object)",
                value=json.dumps(action.arguments, indent=2),
                key=f"approval_args_{state.ticket_id}",
            )
            approve_col, edit_col, reject_col = st.columns(3)
            approve = approve_col.form_submit_button(
                "Approve", key=f"approve_{state.ticket_id}"
            )
            edit = edit_col.form_submit_button(
                "Edit & approve", key=f"edit_{state.ticket_id}"
            )
            reject = reject_col.form_submit_button(
                "Reject", key=f"reject_{state.ticket_id}"
            )

        if approve or edit or reject:
            decision_name = (
                "approve" if approve else "edit" if edit else "reject"
            )
            edited_args = None
            try:
                if decision_name == "edit":
                    parsed_args = json.loads(edited_json)
                    if not isinstance(parsed_args, dict):
                        raise ValueError("Edited arguments must be a JSON object")
                    edited_args = parsed_args
                workflow_runner, _ = build_runner(
                    store_type=store_type,
                    store_path=store_path,
                    max_steps=state.max_steps,
                )
                output = workflow_runner.resume_ticket(
                    state.ticket_id,
                    decision_name,
                    edited_args=edited_args,
                    customer_data=context.get("customer_data"),
                    order_data=context.get("order_data"),
                    missing_data_flags=context.get("missing_data_flags"),
                )
                st.success(f"Ticket {state.ticket_id}: {output.outcome}")
                _render_final_output(output)
            except json.JSONDecodeError as exc:
                st.error(f"Edited arguments contain invalid JSON: {exc}")
            except ValidationError as exc:
                st.error(f"Edited action validation failed: {exc}")
            except ValueError as exc:
                st.error(f"Could not resume the ticket: {exc}")
            except (OSError, RuntimeError, sqlite3.Error, TypeError) as exc:
                st.error(f"Workflow runtime error: {exc}")

st.header("State inspector and audit log")
known_ticket_ids = sorted(checkpoint_states)
known_selection = st.selectbox(
    "Known checkpoints",
    [""] + known_ticket_ids,
    key="known_checkpoint",
)
inspect_id = st.text_input("Ticket ID to inspect", key="inspect_ticket_id")
if st.button("Load checkpoint", key="load_checkpoint"):
    selected_ticket_id = known_selection or inspect_id.strip()
    if not selected_ticket_id:
        st.warning("Enter a ticket ID or select a known checkpoint.")
        st.session_state["inspected_state"] = None
    else:
        try:
            state = store.load(selected_ticket_id)
            if state is None:
                st.warning(f"No checkpoint found for '{selected_ticket_id}'.")
                st.session_state["inspected_state"] = None
            else:
                st.session_state["inspected_state"] = state.model_dump(mode="json")
        except json.JSONDecodeError as exc:
            st.error(f"Checkpoint JSON is invalid: {exc}")
            st.session_state["inspected_state"] = None
        except ValidationError as exc:
            st.error(f"Checkpoint validation failed: {exc}")
            st.session_state["inspected_state"] = None
        except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
            st.error(f"Could not load checkpoint: {exc}")
            st.session_state["inspected_state"] = None

inspected_state = st.session_state["inspected_state"]
if inspected_state is not None:
    try:
        _render_state(WorkflowState.model_validate(inspected_state))
    except ValidationError as exc:
        st.error(f"Inspected state is invalid: {exc}")

st.caption(
    f"Automatic refund approval threshold: {REFUND_APPROVAL_THRESHOLD_CENTS} cents."
)
