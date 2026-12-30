"""Penyimpanan siklus hidup eksekusi agen (`agent_runs`, `agent_tool_logs`, `simulations`).

Setiap operasi membuka koneksi berumur pendek lalu langsung commit & tutup agar
streaming SSE tidak pernah menahan atau membocorkan koneksi DB saat client terputus.
"""

from __future__ import annotations

import copy
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Protocol

import psycopg

from app.db import DatabaseError, DatabaseUnavailableError, InvalidSessionIdError, open_pg_connection
from app.services.simulation_store import build_simulation_records

MAX_RAW_RESULT_BYTES = 8192


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def truncate_tool_result_raw(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Potong `tool_result_raw` pada batas 8 KB sesuai docs/agent-contract.md §6."""
    data = copy.deepcopy(payload) if isinstance(payload, dict) else {}
    encoded = json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")
    if len(encoded) <= MAX_RAW_RESULT_BYTES:
        return data

    compact: dict[str, Any] = {"truncated": True, "original_bytes": len(encoded)}
    for key, val in data.items():
        candidate = {**compact, key: val}
        if len(json.dumps(candidate, ensure_ascii=False, default=str).encode("utf-8")) <= MAX_RAW_RESULT_BYTES:
            compact[key] = val
    return compact


class RunStore(Protocol):
    """Kontrak penyimpanan siklus agen Fase 1."""

    def create_run(
        self,
        *,
        run_id: str,
        session_id: str,
        trigger_type: str,
        trigger_payload: dict[str, Any],
        admin_constraints: dict[str, Any] | None,
        parent_run_id: str | None,
        before_snapshot: dict[str, Any],
        natural_language_prompt: str = "",
        webhook_url: str | None = None,
        max_steps: int = 6,
    ) -> dict[str, Any]:
        """Buat baris baru `agent_runs` dengan `status = 'RUNNING'`."""

    def append_tool_log(self, *, run_id: str, log_entry: dict[str, Any]) -> dict[str, Any]:
        """Simpan 1 langkah tool langsung ke `agent_tool_logs`."""

    def save_simulations(
        self,
        *,
        run_id: str,
        session_id: str,
        result: dict[str, Any],
        state: dict[str, Any],
        is_relaxed: bool = False,
        draft_messages: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Simpan opsi simulasi valid ke tabel `simulations`."""

    def complete_run(
        self,
        *,
        run_id: str,
        steps_used: int,
        parsed_constraints: dict[str, Any] | None,
        recommendation: str | None,
        relaxation_note: str | None,
        execution_mode: str = "SAFE_MODE_FALLBACK",
        engine: str = "safe-mode",
        model_id: str | None = None,
    ) -> dict[str, Any]:
        """Perbarui `agent_runs` ke `status = 'AWAITING_APPROVAL'` beserta `steps_used` & `completed_at`."""

    def fail_run(
        self,
        *,
        run_id: str,
        error_message: str,
        steps_used: int = 0,
    ) -> dict[str, Any]:
        """Perbarui `agent_runs` ke `status = 'FAILED'` beserta `error_message` & `completed_at`."""


class SupabaseRunStore:
    """Adapter PostgreSQL Supabase untuk `agent_runs`, `agent_tool_logs`, dan `simulations`."""

    def __init__(self, connection_factory: Callable[[], Any] = open_pg_connection) -> None:
        self._connection_factory = connection_factory
        self._table_columns: dict[str, dict[str, str]] | None = None

    def _inspect_columns(self, cur: Any) -> dict[str, dict[str, str]]:
        if self._table_columns is not None:
            return self._table_columns

        cur.execute(
            """
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name IN ('agent_runs', 'agent_tool_logs', 'simulations')
            """
        )
        rows = cur.fetchall()
        cols: dict[str, dict[str, str]] = {}
        for row in rows:
            tname = str(row["table_name"])
            cname = str(row["column_name"])
            dtype = str(row.get("data_type") or "").lower()
            cols.setdefault(tname, {})[cname] = dtype

        if cols:
            self._table_columns = cols
        return cols

    @staticmethod
    def _coerce_col_value(value: Any, data_type: str | None, *, field_name: str) -> Any:
        if value is None:
            return None
        if data_type == "uuid":
            try:
                return uuid.UUID(str(value))
            except ValueError as exc:
                raise InvalidSessionIdError(f"Format {field_name} tidak valid (harus UUID).") from exc
        if data_type in {"json", "jsonb"} and not isinstance(value, str):
            return json.dumps(value, ensure_ascii=False, default=str)
        return value

    def _filter_and_serialize(
        self,
        table_cols: dict[str, str],
        payload: dict[str, Any],
        *,
        json_fields: set[str],
    ) -> dict[str, Any]:
        filtered: dict[str, Any] = {}
        for col, val in payload.items():
            if table_cols and col not in table_cols:
                continue
            dtype = table_cols.get(col)
            if dtype is None and col in json_fields and val is not None and not isinstance(val, str):
                filtered[col] = json.dumps(val, ensure_ascii=False, default=str)
            else:
                filtered[col] = self._coerce_col_value(val, dtype, field_name=col)
        return filtered

    def _execute_insert(
        self,
        cur: Any,
        table_name: str,
        data: dict[str, Any],
    ) -> None:
        cols = list(data.keys())
        placeholders = ", ".join(f"%({col})s" for col in cols)
        col_list = ", ".join(cols)
        cur.execute(f"INSERT INTO {table_name} ({col_list}) VALUES ({placeholders})", data)

    def create_run(
        self,
        *,
        run_id: str,
        session_id: str,
        trigger_type: str,
        trigger_payload: dict[str, Any],
        admin_constraints: dict[str, Any] | None,
        parent_run_id: str | None,
        before_snapshot: dict[str, Any],
        natural_language_prompt: str = "",
        webhook_url: str | None = None,
        max_steps: int = 6,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        raw_payload = {
            "id": run_id,
            "session_id": session_id,
            "parent_run_id": parent_run_id,
            "trigger_type": trigger_type,
            "trigger_payload": trigger_payload,
            "admin_constraints": admin_constraints,
            "natural_language_prompt": natural_language_prompt,
            "webhook_url": webhook_url,
            "before_snapshot": before_snapshot,
            "status": "RUNNING",
            "max_steps": max_steps,
            "steps_used": 0,
            "started_at": now,
        }
        json_fields = {
            "trigger_payload",
            "admin_constraints",
            "before_snapshot",
            "parsed_constraints",
            "constraints",
        }
        try:
            with self._connection_factory() as conn:
                with conn.cursor() as cur:
                    cols_map = self._inspect_columns(cur)
                    run_cols = cols_map.get("agent_runs", {})
                    if not run_cols:
                        raw_payload.pop("started_at", None)
                    data = self._filter_and_serialize(run_cols, raw_payload, json_fields=json_fields)
                    self._execute_insert(cur, "agent_runs", data)
                conn.commit()
        except (DatabaseError, InvalidSessionIdError):
            raise
        except psycopg.errors.DataError as exc:
            raise InvalidSessionIdError("Format ID pada agent_runs ditolak oleh database.") from exc
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Gagal membuat record agent_runs di Supabase.") from exc

        return {
            "run_id": run_id,
            "session_id": session_id,
            "status": "RUNNING",
            "trigger_type": trigger_type,
            "parent_run_id": parent_run_id,
            "max_steps": max_steps,
            "started_at": now.isoformat(),
        }

    def append_tool_log(self, *, run_id: str, log_entry: dict[str, Any]) -> dict[str, Any]:
        thought = _truncate_text(str(log_entry.get("thought_summary") or ""), 140)
        summary = _truncate_text(str(log_entry.get("tool_result_summary") or ""), 200)
        raw_result = truncate_tool_result_raw(log_entry.get("tool_result_raw"))
        tool_args = dict(log_entry.get("tool_args") or {})
        step_num = int(log_entry["step_number"])
        latency_ms = max(0, int(log_entry.get("latency_ms") or 0))
        phase = str(log_entry.get("phase") or "PRE_HITL")
        status = str(log_entry.get("status") or "OK")
        tool_name = str(log_entry["tool_name"])
        log_id = str(uuid.uuid4())

        raw_payload = {
            "id": log_id,
            "run_id": run_id,
            "step_number": step_num,
            "phase": phase,
            "thought_summary": thought,
            "tool_name": tool_name,
            "tool_args": tool_args,
            "args_json": tool_args,
            "tool_result_summary": summary,
            "result_summary": summary,
            "tool_result_raw": raw_result,
            "result_json": raw_result,
            "status": status,
            "latency_ms": latency_ms,
            "engine": log_entry.get("engine"),
            "model_id": log_entry.get("model_id"),
            "fallback_reason": log_entry.get("fallback_reason"),
        }
        json_fields = {"tool_args", "args_json", "tool_result_raw", "result_json"}
        try:
            with self._connection_factory() as conn:
                with conn.cursor() as cur:
                    cols_map = self._inspect_columns(cur)
                    log_cols = cols_map.get("agent_tool_logs", {})
                    if not log_cols:
                        # Default kontrak bila metadata information_schema tidak tersedia.
                        candidate = {
                            k: raw_payload[k]
                            for k in (
                                "id",
                                "run_id",
                                "step_number",
                                "phase",
                                "thought_summary",
                                "tool_name",
                                "tool_args",
                                "tool_result_summary",
                                "tool_result_raw",
                                "status",
                                "latency_ms",
                            )
                        }
                        data = self._filter_and_serialize({}, candidate, json_fields=json_fields)
                    else:
                        data = self._filter_and_serialize(log_cols, raw_payload, json_fields=json_fields)
                    self._execute_insert(cur, "agent_tool_logs", data)
                conn.commit()
        except (DatabaseError, InvalidSessionIdError):
            raise
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Gagal menyimpan log langkah agen ke agent_tool_logs.") from exc

        return {
            "run_id": run_id,
            "step_number": step_num,
            "phase": phase,
            "thought_summary": thought,
            "tool_name": tool_name,
            "tool_args": tool_args,
            "tool_result_summary": summary,
            "tool_result_raw": raw_result,
            "status": status,
            "latency_ms": latency_ms,
            "engine": log_entry.get("engine") or "safe-mode",
            "model_id": log_entry.get("model_id"),
            "fallback_reason": log_entry.get("fallback_reason"),
        }

    def save_simulations(
        self,
        *,
        run_id: str,
        session_id: str,
        result: dict[str, Any],
        state: dict[str, Any],
        is_relaxed: bool = False,
        draft_messages: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        records = build_simulation_records(
            result,
            run_id=run_id,
            state=state,
            is_relaxed=is_relaxed,
            draft_messages=draft_messages,
        )
        if not records:
            return []

        json_fields = {
            "affected_order_codes",
            "proposed_state_json",
            "spk_payload",
            "proposed_schedule",
            "proposed_outbox_actions",
            "outbox_plan",
            "meta",
        }
        try:
            with self._connection_factory() as conn:
                with conn.cursor() as cur:
                    cols_map = self._inspect_columns(cur)
                    sim_cols = cols_map.get("simulations", {})
                    for record in records:
                        candidate = {
                            **record,
                            "session_id": session_id,
                            "outbox_plan": record.get("proposed_outbox_actions", []),
                        }
                        if not sim_cols:
                            candidate = {
                                k: v
                                for k, v in record.items()
                                if k not in {"simulation_id", "proposed_schedule", "proposed_outbox_actions", "meta"}
                            }
                            data = self._filter_and_serialize({}, candidate, json_fields=json_fields)
                        else:
                            data = self._filter_and_serialize(sim_cols, candidate, json_fields=json_fields)
                        cols = list(data.keys())
                        placeholders = ", ".join(f"%({c})s" for c in cols)
                        col_list = ", ".join(cols)
                        conflict_target = "id" if "id" in data else ("simulation_id" if "simulation_id" in data else cols[0])
                        cur.execute(
                            f"INSERT INTO simulations ({col_list}) VALUES ({placeholders}) ON CONFLICT ({conflict_target}) DO NOTHING",
                            data,
                        )
                conn.commit()
        except (DatabaseError, InvalidSessionIdError):
            raise
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Gagal menyimpan hasil simulasi ke tabel simulations.") from exc

        return records

    def complete_run(
        self,
        *,
        run_id: str,
        steps_used: int,
        parsed_constraints: dict[str, Any] | None,
        recommendation: str | None,
        relaxation_note: str | None,
        execution_mode: str = "SAFE_MODE_FALLBACK",
        engine: str = "safe-mode",
        model_id: str | None = None,
    ) -> dict[str, Any]:
        completed_at = datetime.now(timezone.utc)
        raw_updates = {
            "status": "AWAITING_APPROVAL",
            "steps_used": steps_used,
            "parsed_constraints": parsed_constraints,
            "constraints": parsed_constraints,
            "recommendation": recommendation,
            "relaxation_note": relaxation_note,
            "execution_mode": execution_mode,
            "engine": engine,
            "model_id": model_id,
            "completed_at": completed_at,
        }
        json_fields = {"parsed_constraints", "constraints"}
        try:
            with self._connection_factory() as conn:
                with conn.cursor() as cur:
                    cols_map = self._inspect_columns(cur)
                    run_cols = cols_map.get("agent_runs", {})
                    if not run_cols:
                        candidate = {
                            k: raw_updates[k]
                            for k in (
                                "status",
                                "steps_used",
                                "parsed_constraints",
                                "recommendation",
                                "relaxation_note",
                                "execution_mode",
                                "completed_at",
                            )
                        }
                        updates = self._filter_and_serialize({}, candidate, json_fields=json_fields)
                    else:
                        updates = self._filter_and_serialize(run_cols, raw_updates, json_fields=json_fields)
                    id_val = self._coerce_col_value(run_id, run_cols.get("id"), field_name="run_id")
                    set_clause = ", ".join(f"{col} = %({col})s" for col in updates)
                    updates["_run_id"] = id_val
                    cur.execute(f"UPDATE agent_runs SET {set_clause} WHERE id = %(_run_id)s", updates)
                conn.commit()
        except (DatabaseError, InvalidSessionIdError):
            raise
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Gagal memperbarui status agent_runs ke AWAITING_APPROVAL.") from exc

        return {
            "run_id": run_id,
            "status": "AWAITING_APPROVAL",
            "steps_used": steps_used,
            "completed_at": completed_at.isoformat(),
        }

    def fail_run(
        self,
        *,
        run_id: str,
        error_message: str,
        steps_used: int = 0,
    ) -> dict[str, Any]:
        completed_at = datetime.now(timezone.utc)
        raw_updates = {
            "status": "FAILED",
            "error_message": _truncate_text(error_message, 500),
            "steps_used": steps_used,
            "completed_at": completed_at,
        }
        try:
            with self._connection_factory() as conn:
                with conn.cursor() as cur:
                    cols_map = self._inspect_columns(cur)
                    run_cols = cols_map.get("agent_runs", {})
                    updates = self._filter_and_serialize(run_cols, raw_updates, json_fields=set())
                    id_val = self._coerce_col_value(run_id, run_cols.get("id"), field_name="run_id")
                    set_clause = ", ".join(f"{col} = %({col})s" for col in updates)
                    updates["_run_id"] = id_val
                    cur.execute(f"UPDATE agent_runs SET {set_clause} WHERE id = %(_run_id)s", updates)
                conn.commit()
        except (DatabaseError, InvalidSessionIdError):
            raise
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Gagal mencatat status FAILED pada agent_runs.") from exc

        return {
            "run_id": run_id,
            "status": "FAILED",
            "error_message": raw_updates["error_message"],
            "steps_used": steps_used,
            "completed_at": completed_at.isoformat(),
        }


class InMemoryRunStore:
    """Store in-memory untuk unit/integration test siklus `agent_runs`, `agent_tool_logs`, `simulations`."""

    def __init__(self) -> None:
        self.agent_runs: dict[str, dict[str, Any]] = {}
        self.agent_tool_logs: dict[str, list[dict[str, Any]]] = {}
        self.simulations: dict[str, dict[str, Any]] = {}

    def create_run(
        self,
        *,
        run_id: str,
        session_id: str,
        trigger_type: str,
        trigger_payload: dict[str, Any],
        admin_constraints: dict[str, Any] | None,
        parent_run_id: str | None,
        before_snapshot: dict[str, Any],
        natural_language_prompt: str = "",
        webhook_url: str | None = None,
        max_steps: int = 6,
    ) -> dict[str, Any]:
        started_at = datetime.now(timezone.utc).isoformat()
        row = {
            "id": run_id,
            "run_id": run_id,
            "session_id": session_id,
            "parent_run_id": parent_run_id,
            "trigger_type": trigger_type,
            "trigger_payload": copy.deepcopy(trigger_payload),
            "admin_constraints": copy.deepcopy(admin_constraints),
            "natural_language_prompt": natural_language_prompt,
            "webhook_url": webhook_url,
            "before_snapshot": copy.deepcopy(before_snapshot),
            "status": "RUNNING",
            "max_steps": max_steps,
            "steps_used": 0,
            "started_at": started_at,
            "completed_at": None,
            "error_message": None,
        }
        self.agent_runs[run_id] = row
        self.agent_tool_logs[run_id] = []
        return copy.deepcopy(row)

    def append_tool_log(self, *, run_id: str, log_entry: dict[str, Any]) -> dict[str, Any]:
        entry = {
            "id": str(uuid.uuid4()),
            "run_id": run_id,
            "step_number": int(log_entry["step_number"]),
            "phase": str(log_entry.get("phase") or "PRE_HITL"),
            "thought_summary": _truncate_text(str(log_entry.get("thought_summary") or ""), 140),
            "tool_name": str(log_entry["tool_name"]),
            "tool_args": copy.deepcopy(log_entry.get("tool_args") or {}),
            "tool_result_summary": _truncate_text(str(log_entry.get("tool_result_summary") or ""), 200),
            "tool_result_raw": truncate_tool_result_raw(log_entry.get("tool_result_raw")),
            "status": str(log_entry.get("status") or "OK"),
            "latency_ms": max(0, int(log_entry.get("latency_ms") or 0)),
            "engine": log_entry.get("engine") or "safe-mode",
            "model_id": log_entry.get("model_id"),
            "fallback_reason": log_entry.get("fallback_reason"),
        }
        self.agent_tool_logs.setdefault(run_id, []).append(copy.deepcopy(entry))
        return entry

    def save_simulations(
        self,
        *,
        run_id: str,
        session_id: str,
        result: dict[str, Any],
        state: dict[str, Any],
        is_relaxed: bool = False,
        draft_messages: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        records = build_simulation_records(
            result,
            run_id=run_id,
            state=state,
            is_relaxed=is_relaxed,
            draft_messages=draft_messages,
        )
        for rec in records:
            stored = {**rec, "session_id": session_id}
            self.simulations[str(rec["simulation_id"])] = copy.deepcopy(stored)
        return records

    def complete_run(
        self,
        *,
        run_id: str,
        steps_used: int,
        parsed_constraints: dict[str, Any] | None,
        recommendation: str | None,
        relaxation_note: str | None,
        execution_mode: str = "SAFE_MODE_FALLBACK",
        engine: str = "safe-mode",
        model_id: str | None = None,
    ) -> dict[str, Any]:
        completed_at = datetime.now(timezone.utc).isoformat()
        row = self.agent_runs[run_id]
        row.update(
            {
                "status": "AWAITING_APPROVAL",
                "steps_used": steps_used,
                "parsed_constraints": copy.deepcopy(parsed_constraints),
                "recommendation": recommendation,
                "relaxation_note": relaxation_note,
                "execution_mode": execution_mode,
                "engine": engine,
                "model_id": model_id,
                "completed_at": completed_at,
            }
        )
        return copy.deepcopy(row)

    def fail_run(
        self,
        *,
        run_id: str,
        error_message: str,
        steps_used: int = 0,
    ) -> dict[str, Any]:
        completed_at = datetime.now(timezone.utc).isoformat()
        row = self.agent_runs[run_id]
        row.update(
            {
                "status": "FAILED",
                "error_message": _truncate_text(error_message, 500),
                "steps_used": steps_used,
                "completed_at": completed_at,
            }
        )
        return copy.deepcopy(row)
