from pathlib import Path
from typing import Any
import argparse
import json

from .checkpoints import CheckpointStore, JsonCheckpointStore, SqliteCheckpointStore
from .guardrails import build_refund_idempotency_key
from .runner import WorkflowRunner
from .schemas import TicketInput
from .tools import (
    IdempotencyRecord,
    get_customer_profile,
    get_recent_invoices,
    issue_invoice_refund,
    search_refund_policy,
    update_ticket_status,
)


def _build_store(store_type: str, store_path: Path):
    if store_type == "sqlite":
        return SqliteCheckpointStore(store_path)
    return JsonCheckpointStore(store_path)


def _default_model_fn(messages: list[dict[str, str]]) -> str:
    """Placeholder model callable for local CLI demos."""
    last_user = messages[-1]["content"] if messages else ""
    ticket_id = "TKT-100"
    for line in last_user.splitlines():
        if line.startswith("Ticket ID:"):
            ticket_id = line.split(":", 1)[1].strip()
            break

    return json.dumps(
        {
            "decision": {
                "category": "billing_refund",
                "priority": "medium",
                "confidence": 0.92,
                "rationale": "Standard refund request evaluated against policy threshold.",
                "proposed_actions": [
                    {
                        "tool_name": "issue_invoice_refund",
                        "idempotency_key": build_refund_idempotency_key(
                            ticket_id, "INV-1", 1500
                        ),
                        "arguments": {
                            "ticket_id": ticket_id,
                            "invoice_id": "INV-1",
                            "amount_cents": 1500,
                        },
                    }
                ],
            },
            "next_tool_call": None,
        }
    )


def build_runner(
    *,
    store_type: str = "json",
    store_path: Path = Path(".checkpoints"),
    model_fn=None,
    max_steps: int = 6,
) -> tuple[WorkflowRunner, dict[str, Any]]:
    store = _build_store(store_type, store_path)
    customers = {"CUST-1": {"customer_id": "CUST-1", "plan": "pro"}}
    invoices = {
        "CUST-1": [{"invoice_id": "INV-1", "amount_cents": 3500, "status": "paid"}]
    }
    policies = [
        {"title": "Refunds up to $25", "body": "Refunds <= 2500 cents auto-approve."}
    ]
    refunds: dict[str, dict[str, Any]] = {}
    tickets: dict[str, dict[str, Any]] = {}
    idempotency_store: dict[str, IdempotencyRecord] = {}

    read_tools = {
        "get_customer_profile": lambda customer_id: get_customer_profile(
            customer_id, customers
        ),
        "get_recent_invoices": lambda customer_id, limit=5: get_recent_invoices(
            customer_id, invoices, limit=limit
        ),
        "search_refund_policy": lambda query: search_refund_policy(query, policies),
    }
    write_tools = {
        "issue_invoice_refund": lambda *, ticket_id, invoice_id, amount_cents, idempotency_key: issue_invoice_refund(
            ticket_id=ticket_id,
            invoice_id=invoice_id,
            amount_cents=amount_cents,
            idempotency_key=idempotency_key,
            refunds_ledger=refunds,
            idempotency_store=idempotency_store,
        ),
        "update_ticket_status": lambda *, ticket_id, status, idempotency_key: update_ticket_status(
            ticket_id=ticket_id,
            status=status,
            idempotency_key=idempotency_key,
            tickets_store=tickets,
            idempotency_store=idempotency_store,
        ),
    }

    runner = WorkflowRunner(
        store=store,
        read_tools=read_tools,
        write_tools=write_tools,
        model_fn=model_fn or _default_model_fn,
        max_steps=max_steps,
    )
    return runner, {
        "refunds": refunds,
        "tickets": tickets,
        "idempotency_store": idempotency_store,
    }


def list_paused_tickets(source: CheckpointStore | Path) -> list[dict[str, Any]]:
    store = source if hasattr(source, "list_by_status") else JsonCheckpointStore(source)
    paused_states = store.list_by_status("awaiting_human_approval")
    return [
        {
            "ticket_id": state.ticket_id,
            "status": state.status,
            "step_count": state.step_count,
            "pending_approval": (
                state.pending_approval.model_dump()
                if state.pending_approval is not None
                else None
            ),
        }
        for state in paused_states
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ticket triage workflow CLI")
    parser.add_argument("--store-type", choices=["json", "sqlite"], default="json")
    parser.add_argument("--store-dir", type=Path, default=Path(".checkpoints"))
    subparsers = parser.add_subparsers(dest="command", required=True)

    submit_p = subparsers.add_parser("submit", help="Submit a sample ticket")
    submit_p.add_argument("--ticket-id", default="TKT-101")
    submit_p.add_argument("--customer-id", default="CUST-1")
    submit_p.add_argument("--subject", default="Duplicate charge on invoice")
    submit_p.add_argument("--body", default="Please refund the extra charge.")
    submit_p.add_argument(
        "--channel", default="email", choices=["email", "chat", "web", "api", "phone"]
    )

    subparsers.add_parser("list-paused", help="List tickets awaiting human approval")

    decide_p = subparsers.add_parser(
        "decide", help="Approve, edit, or reject a pending action"
    )
    decide_p.add_argument("ticket_id")
    group = decide_p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--approve", action="store_const", const="approve", dest="decision"
    )
    group.add_argument("--edit", action="store_const", const="edit", dest="decision")
    group.add_argument(
        "--reject", action="store_const", const="reject", dest="decision"
    )
    decide_p.add_argument(
        "--args-json", default=None, help="JSON object of edited action arguments"
    )

    args = parser.parse_args(argv)
    runner, _ = build_runner(store_type=args.store_type, store_path=args.store_dir)

    if args.command == "submit":
        ticket = TicketInput(
            ticket_id=args.ticket_id,
            customer_id=args.customer_id,
            subject=args.subject,
            body=args.body,
            channel=args.channel,
        )
        out = runner.run_ticket(ticket)
        print(out.model_dump_json(indent=2))
        return 0

    if args.command == "list-paused":
        print(json.dumps(list_paused_tickets(runner.store), indent=2))
        return 0

    if args.command == "decide":
        edited_args = json.loads(args.args_json) if args.args_json else None
        out = runner.resume_ticket(
            args.ticket_id, args.decision, edited_args=edited_args
        )
        print(out.model_dump_json(indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
