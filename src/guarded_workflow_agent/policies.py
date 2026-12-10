from dataclasses import dataclass, field
from typing import Any

REFUND_APPROVAL_THRESHOLD_CENTS = 2500  # $25.00


@dataclass(frozen=True)
class PolicyEvaluation:
    requires_human_approval: bool
    approval_reasons: list[str] = field(default_factory=list)
    block_automated_execution: bool = False


def build_idempotency_key(
    prefix: str,
    ticket_id: str,
    *parts: Any,
) -> str:
    """Build a deterministic idempotency key from normalized identifiers."""
    clean_parts = [str(ticket_id).strip()] + [
        str(p).strip() for p in parts if p is not None and str(p).strip() != ""
    ]
    return "_".join([prefix.strip(), *clean_parts])


def build_refund_idempotency_key(
    ticket_id: str,
    invoice_id: str,
    amount_cents: int,
) -> str:
    """Deterministic refund key format: ref_{ticket_id}_{invoice_id}_{amount_cents}."""
    return f"ref_{ticket_id}_{invoice_id}_{amount_cents}"


def evaluate_guardrails(
    decision: Any,
    customer_data: dict[str, Any] | None = None,
    order_data: dict[str, Any] | None = None,
    action_arguments: dict[str, Any] | None = None,
    missing_data_flags: list[str] | tuple[str, ...] | None = None,
) -> PolicyEvaluation:
    """Pure guardrail evaluator with no LLM calls or input mutation."""
    customer = customer_data or {}
    order = order_data or {}
    args = action_arguments or {}
    flags = [str(f).strip() for f in (missing_data_flags or []) if str(f).strip()]

    reasons: list[str] = []
    block_automated = False

    # 1. Inspect refund or credit amounts (> 2500 cents / $25.00)
    raw_amount = args.get("amount_cents", order.get("amount_cents"))
    action_type = str(args.get("action_type") or args.get("type") or "").lower()
    is_refund_or_credit = (
        "refund" in action_type or "credit" in action_type or "amount_cents" in args
    )

    if is_refund_or_credit and raw_amount is not None:
        amount_cents = int(raw_amount)
        if amount_cents > REFUND_APPROVAL_THRESHOLD_CENTS:
            reasons.append(
                f"Amount ({amount_cents} cents) exceeds {REFUND_APPROVAL_THRESHOLD_CENTS} cents ($25.00) threshold"
            )

    # 2. Full account cancellation check
    is_full_cancellation = bool(
        args.get("full_account_cancellation") is True
        or args.get("cancel_full_account") is True
        or str(args.get("cancellation_scope", "")).lower() == "full_account"
        or str(customer.get("cancellation_request", "")).lower() == "full_account"
        or "cancel_account" in action_type
    )
    if is_full_cancellation:
        reasons.append("Full account cancellation requires human approval")

    # 3. Missing order/billing data blocks automated refunds
    if flags and ("refund" in action_type or "amount_cents" in args):
        block_automated = True
        reasons.append(
            f"Missing order/billing data ({', '.join(flags)}) blocks automated refund"
        )

    # Optional low-confidence check if present on decision
    confidence = getattr(decision, "confidence", None)
    if isinstance(confidence, (int, float)) and confidence < 0.7:
        reasons.append(f"Triage confidence ({confidence:.2f}) below 0.70 threshold")

    # Deduplicate while preserving deterministic order
    unique_reasons = list(dict.fromkeys(reasons))
    requires_approval = bool(unique_reasons) or block_automated

    return PolicyEvaluation(
        requires_human_approval=requires_approval,
        approval_reasons=unique_reasons,
        block_automated_execution=block_automated,
    )
