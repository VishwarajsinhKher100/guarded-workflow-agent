from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
import json
import os
import sqlite3
import tempfile

from .schemas import AuditEntry, WorkflowState


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_audit_entry(
    state: WorkflowState,
    event: str,
    payload: dict[str, Any] | None = None,
    *,
    timestamp: str | None = None,
) -> WorkflowState:
    """Append an audit entry with timestamp, step_count, event, and payload."""
    entry = AuditEntry(
        step=state.step_count,
        event=event,
        detail={
            "timestamp": timestamp or _utc_now_iso(),
            "step_count": state.step_count,
            "event": event,
            "payload": dict(payload or {}),
        },
    )
    updated_log = [*state.audit_log, entry]
    return state.model_copy(update={"audit_log": updated_log})


class CheckpointStore(Protocol):
    def save(
        self,
        state: WorkflowState,
        *,
        event: str = "checkpoint_saved",
        payload: dict[str, Any] | None = None,
    ) -> WorkflowState: ...

    def load(self, ticket_id: str) -> WorkflowState | None: ...

    def list_by_status(self, status: str) -> list[WorkflowState]: ...


class JsonCheckpointStore:
    """JSON file checkpoint store per ticket_id for local prototyping."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path_for(self, ticket_id: str) -> Path:
        safe_id = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in ticket_id
        )
        return self.directory / f"{safe_id}.json"

    def save(
        self,
        state: WorkflowState,
        *,
        event: str = "checkpoint_saved",
        payload: dict[str, Any] | None = None,
    ) -> WorkflowState:
        audited_state = append_audit_entry(state, event=event, payload=payload)
        target = self._path_for(audited_state.ticket_id)
        serialized = audited_state.model_dump_json(indent=2)

        fd, tmp_name = tempfile.mkstemp(
            dir=self.directory, prefix=".ckpt_", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            raise

        return audited_state

    def load(self, ticket_id: str) -> WorkflowState | None:
        target = self._path_for(ticket_id)
        if not target.exists():
            return None
        raw = json.loads(target.read_text(encoding="utf-8"))
        return WorkflowState.model_validate(raw)

    def list_by_status(self, status: str) -> list[WorkflowState]:
        if not self.directory.exists():
            return []
        matches: list[WorkflowState] = []
        for path in sorted(self.directory.glob("*.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            state = WorkflowState.model_validate(raw)
            if state.status == status:
                matches.append(state)
        return matches


class SqliteCheckpointStore:
    """SQLite checkpoint store for multi-run persistence."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS workflow_checkpoints (
                    ticket_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    step_count INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    state_json TEXT NOT NULL
                )
                """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS workflow_audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket_id TEXT NOT NULL,
                    step_count INTEGER NOT NULL,
                    event TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """)

    def save(
        self,
        state: WorkflowState,
        *,
        event: str = "checkpoint_saved",
        payload: dict[str, Any] | None = None,
    ) -> WorkflowState:
        ts = _utc_now_iso()
        clean_payload = dict(payload or {})
        audited_state = append_audit_entry(
            state,
            event=event,
            payload=clean_payload,
            timestamp=ts,
        )
        state_json = audited_state.model_dump_json()
        payload_json = json.dumps(clean_payload, default=str)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workflow_checkpoints (ticket_id, status, step_count, updated_at, state_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(ticket_id) DO UPDATE SET
                    status = excluded.status,
                    step_count = excluded.step_count,
                    updated_at = excluded.updated_at,
                    state_json = excluded.state_json
                """,
                (
                    audited_state.ticket_id,
                    audited_state.status,
                    audited_state.step_count,
                    ts,
                    state_json,
                ),
            )
            conn.execute(
                """
                INSERT INTO workflow_audit_events (ticket_id, step_count, event, timestamp, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    audited_state.ticket_id,
                    audited_state.step_count,
                    event,
                    ts,
                    payload_json,
                ),
            )

        return audited_state

    def load(self, ticket_id: str) -> WorkflowState | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM workflow_checkpoints WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
        if row is None:
            return None
        return WorkflowState.model_validate_json(row[0])

    def list_by_status(self, status: str) -> list[WorkflowState]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT state_json
                FROM workflow_checkpoints
                WHERE status = ?
                ORDER BY updated_at DESC, ticket_id ASC
                """,
                (status,),
            ).fetchall()
        return [WorkflowState.model_validate_json(row[0]) for row in rows]
