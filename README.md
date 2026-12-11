# Guarded Workflow Agent

Guarded Workflow Agent is a local customer-support triage demo that helps support teams review tickets and safely route proposed actions.

## Visual demo

No screenshot or GIF is checked into the repository yet. Run the Streamlit app in the Quick Start section to try the ticket form, approval queue, and checkpoint inspector.

## Key features

- Accepts support tickets and produces schema-validated triage decisions.
- Applies deterministic guardrails, including the $25.00 refund threshold, missing billing data, full account cancellations, and low-confidence decisions.
- Pauses sensitive actions for human approval, with approve, edit-and-approve, and reject workflows.
- Persists workflow state and audit history in JSON files or SQLite.
- Includes sample scenarios for auto-approved refunds, approval-required refunds, missing billing data, and max-step escalation.

The included model function and read/write tools are local demo implementations; no external LLM or billing service is called.

## Quick Start

### Prerequisites

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)

From the repository root:

```powershell
uv sync
uv run streamlit run streamlit_app.py
```

In the app sidebar, choose a JSON checkpoint directory or a SQLite database path ending in `.db` or `.sqlite`.

## Usage examples

### Submit a ticket from the CLI

```powershell
uv run python -m guarded_workflow_agent.cli --store-type json --store-dir .checkpoints submit --ticket-id TKT-101 --customer-id CUST-1 --subject "Duplicate charge on invoice" --body "Please refund the extra charge." --channel email
```

The CLI prints a JSON `FinalAgentOutput`. With the built-in demo model, this sample completes with a $15.00 refund:

```json
{
  "ticket_id": "TKT-101",
  "outcome": "completed",
  "summary": "Completed triage (billing_refund, medium): Standard refund request evaluated against policy threshold."
}
```

### List and review approvals

List tickets waiting for approval:

```powershell
uv run python -m guarded_workflow_agent.cli --store-type json --store-dir .checkpoints list-paused
```

Approve an action or edit its arguments before approving:

```powershell
uv run python -m guarded_workflow_agent.cli --store-type json --store-dir .checkpoints decide TKT-102 --approve
uv run python -m guarded_workflow_agent.cli --store-type json --store-dir .checkpoints decide TKT-102 --edit --args-json '{"amount_cents": 2000}'
```

To reject instead, use `--reject`. For SQLite, set `--store-type sqlite` and use a database filename for `--store-dir`, for example `.checkpoints/workflows.sqlite`.

## Configuration

| Setting | Default | Description |
| --- | --- | --- |
| Checkpoint backend | JSON | The UI also supports SQLite; choose the backend and path in the sidebar. |
| JSON checkpoint path | `.checkpoints` | Directory containing one checkpoint file per ticket. |
| SQLite checkpoint path | `.checkpoints/workflows.sqlite` in the UI | Database file; use a `.db` or `.sqlite` extension. |
| Maximum workflow steps | `6` | Configurable in the UI; the CLI runner uses six steps. |
| Automatic refund threshold | `2500` cents (`$25.00`) | Refunds above this amount require human approval. |
| Environment variables | None required | The demo uses a built-in model function and local tools. |

Other guardrails can require approval or block automated execution for missing billing data, full account cancellations, and low-confidence triage. The deterministic policy lives in [`guardrails.py`](src/guarded_workflow_agent/guardrails.py).

## Codebase

- [`streamlit_app.py`](streamlit_app.py) — ticket submission, sample presets, approval queue, and state inspector.
- [`cli.py`](src/guarded_workflow_agent/cli.py) — CLI commands and the shared `build_runner` setup.
- [`runner.py`](src/guarded_workflow_agent/runner.py) — workflow execution, tool calls, checkpoint transitions, and approval resumption.
- [`schemas.py`](src/guarded_workflow_agent/schemas.py) — Pydantic ticket, decision, action, state, audit, and output models.
- [`llm_client.py`](src/guarded_workflow_agent/llm_client.py) — JSON parsing, schema validation, and bounded repair retries for model responses.
- [`guardrails.py`](src/guarded_workflow_agent/guardrails.py) — deterministic policy checks and idempotency-key helpers.
- [`tools.py`](src/guarded_workflow_agent/tools.py) — local demo read/write tools and idempotency handling.
- [`checkpoints.py`](src/guarded_workflow_agent/checkpoints.py) — JSON and SQLite checkpoint stores with audit entries.
- [`test_workflow_edge_cases.py`](tests/test_workflow_edge_cases.py) — workflow edge-case tests.
