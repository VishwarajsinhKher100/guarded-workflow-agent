from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar
import json

from pydantic import BaseModel, ConfigDict, ValidationError

from .schemas import ProposedWriteAction, TriageDecision

MAX_SCHEMA_RETRIES = 2

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class TriageStepOutput(BaseModel):
    """Schema wrapper for TriageDecision plus an optional next tool call."""

    model_config = ConfigDict(extra="forbid")

    decision: TriageDecision
    next_tool_call: ProposedWriteAction | None = None


@dataclass(frozen=True)
class ModelClientResult:
    ok: bool
    output: TriageStepOutput | None = None
    error_code: str | None = None
    error_message: str | None = None
    attempts: int = 0
    validation_errors: list[str] = field(default_factory=list)


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse raw model text as JSON (stripping optional ```json fences)."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        # Drop opening fence (e.g., ```json) and closing fence (```)
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Top-level JSON response must be an object")
    return parsed


def _validate_with_repair_loop(
    *,
    base_prompt: str,
    model_fn: Callable[[list[dict[str, str]]], str],
    schema_cls: type[SchemaT],
    max_schema_retries: int = MAX_SCHEMA_RETRIES,
) -> tuple[SchemaT | None, int, list[str], str | None]:
    """Run model_fn, feeding exact parse/Pydantic errors back up to max_schema_retries."""
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "Return ONLY valid JSON matching the requested schema. "
                "Do not include extra keys or explanatory text outside the JSON."
            ),
        },
        {"role": "user", "content": base_prompt},
    ]

    recorded_errors: list[str] = []
    total_attempts = max(0, max_schema_retries) + 1

    for attempt in range(1, total_attempts + 1):
        raw_response = model_fn(messages)
        try:
            payload = _extract_json_payload(raw_response)
            validated = schema_cls.model_validate(payload)
            return validated, attempt, recorded_errors, None
        except (json.JSONDecodeError, ValueError, ValidationError) as exc:
            exact_error = str(exc)
            recorded_errors.append(f"Attempt {attempt}: {exact_error}")
            if attempt < total_attempts:
                messages.append({"role": "assistant", "content": raw_response})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous response failed JSON parsing or schema validation. "
                            "Fix ALL issues and return ONLY valid JSON matching the schema.\n"
                            f"Exact validation error:\n{exact_error}"
                        ),
                    }
                )
            else:
                return (
                    None,
                    attempt,
                    recorded_errors,
                    f"Schema validation failed after {attempt} attempts: {exact_error}",
                )

    return None, total_attempts, recorded_errors, "Schema validation failed"


def generate_triage_decision(
    *,
    prompt: str,
    model_fn: Callable[[list[dict[str, str]]], str],
    max_schema_retries: int = MAX_SCHEMA_RETRIES,
) -> ModelClientResult:
    """Request schema-validated TriageStepOutput without executing any write actions."""
    schema_hint = json.dumps(TriageStepOutput.model_json_schema(), indent=2)
    full_prompt = (
        f"{prompt}\n\n"
        "Respond strictly with JSON conforming to this JSON Schema (no extra fields):\n"
        f"{schema_hint}"
    )

    validated, attempts, errors, failure_msg = _validate_with_repair_loop(
        base_prompt=full_prompt,
        model_fn=model_fn,
        schema_cls=TriageStepOutput,
        max_schema_retries=max_schema_retries,
    )

    if validated is None:
        return ModelClientResult(
            ok=False,
            output=None,
            error_code="SCHEMA_VALIDATION_FAILED",
            error_message=failure_msg,
            attempts=attempts,
            validation_errors=errors,
        )

    return ModelClientResult(
        ok=True,
        output=validated,
        error_code=None,
        error_message=None,
        attempts=attempts,
        validation_errors=errors,
    )
