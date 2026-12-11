from pathlib import Path
import json

from guarded_workflow_agent.cli import build_runner, list_paused_tickets
from guarded_workflow_agent.guardrails import build_refund_idempotency_key
from guarded_workflow_agent.schemas import TicketInput


def _make_ticket(ticket_id: str = "TKT-1") -> TicketInput:
    return TicketInput(
        ticket_id=ticket_id,
        customer_id="CUST-1",
        subject="Billing inquiry",
        body="Requesting refund check.",
        channel="email",
    )


def test_refund_under_25_dollars_completes_without_pause(tmp_path: Path) -> None:
    def model_fn(_messages):
        return json.dumps(
            {
                "decision": {
                    "category": "refund",
                    "priority": "medium",
                    "confidence": 0.95,
                    "rationale": "Refund is $15.00 (1500 cents), within threshold.",
                    "proposed_actions": [
                        {
                            "tool_name": "issue_invoice_refund",
                            "idempotency_key": build_refund_idempotency_key(
                                "TKT-UNDER", "INV-10", 1500
                            ),
                            "arguments": {
                                "ticket_id": "TKT-UNDER",
                                "invoice_id": "INV-10",
                                "amount_cents": 1500,
                            },
                        }
                    ],
                },
                "next_tool_call": None,
            }
        )

    runner, ctx = build_runner(
        store_type="json", store_path=tmp_path, model_fn=model_fn
    )
    out = runner.run_ticket(_make_ticket("TKT-UNDER"))

    assert out.outcome == "completed"
    assert out.pending_approval is None
    assert out.state is not None
    assert out.state.status == "completed"
    assert ctx["refunds"]["INV-10"]["amount_cents"] == 1500


def test_refund_over_25_dollars_pauses_and_resumes_on_approval(tmp_path: Path) -> None:
    def model_fn(_messages):
        return json.dumps(
            {
                "decision": {
                    "category": "refund",
                    "priority": "high",
                    "confidence": 0.9,
                    "rationale": "Refund is $40.00 (4000 cents), over $25.00 limit.",
                    "proposed_actions": [
                        {
                            "tool_name": "issue_invoice_refund",
                            "idempotency_key": build_refund_idempotency_key(
                                "TKT-OVER", "INV-20", 4000
                            ),
                            "arguments": {
                                "ticket_id": "TKT-OVER",
                                "invoice_id": "INV-20",
                                "amount_cents": 4000,
                            },
                        }
                    ],
                },
                "next_tool_call": None,
            }
        )

    runner, ctx = build_runner(
        store_type="json", store_path=tmp_path, model_fn=model_fn
    )
    paused_out = runner.run_ticket(_make_ticket("TKT-OVER"))

    assert paused_out.outcome == "paused"
    assert paused_out.state is not None
    assert paused_out.state.status == "awaiting_human_approval"
    assert "INV-20" not in ctx["refunds"]

    paused_list = list_paused_tickets(tmp_path)
    assert [item["ticket_id"] for item in paused_list] == ["TKT-OVER"]

    resumed_out = runner.resume_ticket("TKT-OVER", "approve")
    assert resumed_out.outcome == "completed"
    assert resumed_out.state is not None
    assert resumed_out.state.status == "completed"
    assert ctx["refunds"]["INV-20"]["amount_cents"] == 4000


def test_malformed_json_exhausts_retries_and_falls_back_cleanly(tmp_path: Path) -> None:
    calls = {"count": 0}

    def bad_model_fn(_messages):
        calls["count"] += 1
        return "{not valid json"

    runner, ctx = build_runner(
        store_type="json", store_path=tmp_path, model_fn=bad_model_fn
    )
    out = runner.run_ticket(_make_ticket("TKT-BAD-JSON"))

    assert calls["count"] == 3  # 1 initial + 2 retries (MAX_SCHEMA_RETRIES = 2)
    assert out.outcome == "fallback"
    assert out.state is not None
    assert out.state.status == "fallback"
    assert ctx["refunds"] == {}


def test_workflow_hitting_max_steps_escalates_with_partial_findings(
    tmp_path: Path,
) -> None:
    def looping_read_model(_messages):
        return json.dumps(
            {
                "decision": {
                    "category": "billing_lookup",
                    "priority": "medium",
                    "confidence": 0.8,
                    "rationale": "Looking up customer profile.",
                    "proposed_actions": [],
                },
                "next_tool_call": {
                    "tool_name": "get_customer_profile",
                    "idempotency_key": "read_step",
                    "arguments": {"customer_id": "CUST-1"},
                },
            }
        )

    runner, ctx = build_runner(
        store_type="json",
        store_path=tmp_path,
        model_fn=looping_read_model,
        max_steps=1,
    )
    out = runner.run_ticket(_make_ticket("TKT-MAX-STEPS"))

    assert out.outcome == "fallback"
    assert out.state is not None
    assert out.state.status == "escalated_max_steps"
    assert out.state.step_count == 1
    assert len(out.state.tool_results) == 1  # partial findings preserved
    assert ctx["refunds"] == {}
