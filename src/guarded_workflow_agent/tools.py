from dataclasses import dataclass
from typing import Any, Callable
import time


@dataclass
class IdempotencyRecord:
    tool_name: str
    idempotency_key: str
    payload: dict[str, Any]


def _run_read_with_retry(
    tool_name: str,
    fn: Callable[[], dict[str, Any]],
    *,
    max_attempts: int = 3,
    timeout_seconds: float = 1.5,
    base_backoff_seconds: float = 0.05,
) -> dict[str, Any]:
    """Execute a read tool with short timeouts/retries and structured errors."""
    last_error_code = "READ_ERROR"
    last_message = f"{tool_name} failed"

    for attempt in range(1, max_attempts + 1):
        start = time.monotonic()
        try:
            result = fn()
            elapsed = time.monotonic() - start
            if elapsed > timeout_seconds:
                raise TimeoutError(
                    f"{tool_name} exceeded {timeout_seconds:.2f}s timeout"
                )
            return {"ok": True, "data": result}
        except TimeoutError as exc:
            last_error_code = "READ_TIMEOUT"
            last_message = str(exc) or f"{tool_name} timed out"
        except KeyError as exc:
            # Missing record is typically non-transient; avoid pointless retries
            return {
                "ok": False,
                "error_code": "NOT_FOUND",
                "message": f"Missing record in {tool_name}: {exc}",
            }
        except Exception as exc:
            last_error_code = "READ_TRANSIENT_FAILURE"
            last_message = str(exc) or f"{tool_name} failed"

        if attempt < max_attempts:
            time.sleep(base_backoff_seconds * attempt)

    return {
        "ok": False,
        "error_code": last_error_code,
        "message": last_message,
        "attempts": max_attempts,
    }


def _execute_idempotent_write(
    tool_name: str,
    idempotency_key: str,
    ledger: dict[str, IdempotencyRecord],
    apply_fn: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Enforce a non-empty idempotency_key so retries/resumes never duplicate writes."""
    key = (idempotency_key or "").strip()
    if not key:
        return {
            "ok": False,
            "error_code": "MISSING_IDEMPOTENCY_KEY",
            "message": f"{tool_name} requires a non-empty idempotency_key",
        }

    existing = ledger.get(key)
    if existing is not None:
        if existing.tool_name != tool_name:
            return {
                "ok": False,
                "error_code": "IDEMPOTENCY_KEY_CONFLICT",
                "message": f"idempotency_key '{key}' was already used for '{existing.tool_name}'",
            }
        return {
            "ok": True,
            "idempotent_replay": True,
            "idempotency_key": key,
            "data": existing.payload,
        }

    result = apply_fn()
    ledger[key] = IdempotencyRecord(
        tool_name=tool_name,
        idempotency_key=key,
        payload=result,
    )
    return {
        "ok": True,
        "idempotent_replay": False,
        "idempotency_key": key,
        "data": result,
    }


# --- Read-only tools ---


def get_customer_profile(
    customer_id: str,
    store: dict[str, dict[str, Any]],
    *,
    timeout_seconds: float = 1.5,
    max_attempts: int = 3,
) -> dict[str, Any]:
    def _op() -> dict[str, Any]:
        if customer_id not in store:
            raise KeyError(customer_id)
        return dict(store[customer_id])

    return _run_read_with_retry(
        "get_customer_profile",
        _op,
        max_attempts=max_attempts,
        timeout_seconds=timeout_seconds,
    )


def get_recent_invoices(
    customer_id: str,
    invoices_by_customer: dict[str, list[dict[str, Any]]],
    *,
    limit: int = 5,
    timeout_seconds: float = 1.5,
    max_attempts: int = 3,
) -> dict[str, Any]:
    def _op() -> dict[str, Any]:
        if customer_id not in invoices_by_customer:
            raise KeyError(customer_id)
        items = [dict(inv) for inv in invoices_by_customer[customer_id][:limit]]
        return {"customer_id": customer_id, "invoices": items}

    return _run_read_with_retry(
        "get_recent_invoices",
        _op,
        max_attempts=max_attempts,
        timeout_seconds=timeout_seconds,
    )


def search_refund_policy(
    query: str,
    policy_docs: list[dict[str, Any]],
    *,
    timeout_seconds: float = 1.5,
    max_attempts: int = 3,
) -> dict[str, Any]:
    def _op() -> dict[str, Any]:
        terms = [t.strip().lower() for t in query.split() if t.strip()]
        matches = [
            dict(doc)
            for doc in policy_docs
            if not terms
            or any(
                t in str(doc.get("title", "")).lower()
                or t in str(doc.get("body", "")).lower()
                for t in terms
            )
        ]
        return {"query": query, "matches": matches}

    return _run_read_with_retry(
        "search_refund_policy",
        _op,
        max_attempts=max_attempts,
        timeout_seconds=timeout_seconds,
    )


# --- Write tools ---


def issue_invoice_refund(
    *,
    ticket_id: str,
    invoice_id: str,
    amount_cents: int,
    idempotency_key: str,
    refunds_ledger: dict[str, dict[str, Any]],
    idempotency_store: dict[str, IdempotencyRecord],
) -> dict[str, Any]:
    if amount_cents <= 0:
        return {
            "ok": False,
            "error_code": "INVALID_AMOUNT",
            "message": "amount_cents must be greater than 0",
        }

    def _apply() -> dict[str, Any]:
        refund_record = {
            "ticket_id": ticket_id,
            "invoice_id": invoice_id,
            "amount_cents": amount_cents,
            "status": "refunded",
        }
        refunds_ledger[invoice_id] = refund_record
        return refund_record

    return _execute_idempotent_write(
        "issue_invoice_refund",
        idempotency_key,
        idempotency_store,
        _apply,
    )


def update_ticket_status(
    *,
    ticket_id: str,
    status: str,
    idempotency_key: str,
    tickets_store: dict[str, dict[str, Any]],
    idempotency_store: dict[str, IdempotencyRecord],
) -> dict[str, Any]:
    allowed_statuses = {
        "open",
        "pending_customer",
        "pending_approval",
        "resolved",
        "closed",
    }
    if status not in allowed_statuses:
        return {
            "ok": False,
            "error_code": "INVALID_TICKET_STATUS",
            "message": f"Unsupported ticket status '{status}'",
        }

    def _apply() -> dict[str, Any]:
        existing_ticket = tickets_store.setdefault(ticket_id, {"ticket_id": ticket_id})
        existing_ticket["status"] = status
        updated = dict(existing_ticket)
        return updated

    return _execute_idempotent_write(
        "update_ticket_status",
        idempotency_key,
        idempotency_store,
        _apply,
    )
