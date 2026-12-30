"""Layanan transaksi atomik HITL (`approve` / `reject`) & `outbox_items`.

Terpisah sepenuhnya dari `backend/app/agent/` dan `agent_runner.py` agar agen
tidak memiliki akses ke fungsi commit jadwal maupun penulisan `outbox_items`.
"""

from __future__ import annotations

import copy
import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Protocol
from urllib.parse import urlparse

import psycopg
from pydantic import ValidationError

from app.contracts import coerce_constraints
from app.db import (
    DatabaseError,
    DatabaseUnavailableError,
    InMemorySessionRepository,
    InvalidSessionIdError,
    open_pg_connection,
)
from app.services.optimizer import BASELINE_CLOCK
from app.services.run_store import InMemoryRunStore


class HitlBadRequestError(Exception):
    """Input HITL/outbox tidak valid (HTTP 400)."""


class HitlResourceNotFoundError(Exception):
    """Run, simulasi, atau outbox item tidak ditemukan pada sesi ini (HTTP 404)."""


class HitlConflictError(Exception):
    """Status run tidak mengizinkan approve/reject atau double-approve (HTTP 409)."""


class HitlStore(Protocol):
    """Kontrak repositori HITL (`approve`, `reject`) & `outbox_items`."""

    def approve_run(
        self,
        *,
        run_id: str,
        session_id: str,
        simulation_id: str,
        edited_customer_message: str | None = None,
        webhook_url: str | None = None,
    ) -> dict[str, Any]:
        """Komit jadwal dari `simulations.proposed_schedule` & tulis `outbox_items` secara atomik."""

    def reject_run(
        self,
        *,
        run_id: str,
        session_id: str,
        rejection_feedback: str | None = None,
        new_constraints: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Tandai `agent_runs` & `simulations` terkait menjadi `REJECTED` dan siapkan hint rerun."""

    def list_outbox(
        self,
        *,
        session_id: str,
        run_id: str | None = None,
        item_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Ambil daftar `outbox_items` khusus untuk `session_id` terkait."""

    def get_outbox_item(self, *, session_id: str, item_id: str) -> dict[str, Any] | None:
        """Ambil satu item outbox berdasarkan `item_id` dan `session_id`."""


def _parse_json_field(value: Any, default: Any) -> Any:
    if value is None:
        return copy.deepcopy(default)
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return copy.deepcopy(default)
    return copy.deepcopy(value)


def _validate_webhook_url(url: str | None) -> str | None:
    if url is None or not url.strip():
        return None
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise HitlBadRequestError("webhook_url harus memakai skema http:// atau https:// yang valid.")
    return cleaned


def _minute_to_wib(baseline_clock: str, offset_minutes: int) -> str:
    match = re.match(r"^(\d{1,2}):(\d{2})$", (baseline_clock or BASELINE_CLOCK).strip())
    base_minutes = (int(match.group(1)) * 60 + int(match.group(2))) if match else 480
    total = (base_minutes + max(0, int(offset_minutes))) % (24 * 60)
    return f"{total // 60:02d}:{total % 60:02d} WIB"


def _extract_proposed_schedule(sim_row: dict[str, Any]) -> list[dict[str, Any]]:
    schedule = _parse_json_field(sim_row.get("proposed_schedule"), [])
    if isinstance(schedule, list) and schedule:
        return schedule

    proposed_state = _parse_json_field(sim_row.get("proposed_state_json"), {})
    fallback: list[dict[str, Any]] = []
    for order in proposed_state.get("orders") or []:
        start = order.get("scheduled_start")
        end = order.get("scheduled_end")
        if start is None or end is None:
            continue
        fallback.append(
            {
                "machine_code": order.get("machine_code"),
                "order_code": str(order.get("code") or order.get("order_code") or ""),
                "start_minute": int(start),
                "end_minute": int(end),
                "sla_deadline_minute": int(order.get("sla_deadline_minute") or 720),
                "late": str(order.get("status", "")).upper() == "LATE",
            }
        )
    return fallback


def _extract_outbox_actions(sim_row: dict[str, Any]) -> list[dict[str, Any]]:
    actions = _parse_json_field(
        sim_row.get("proposed_outbox_actions") or sim_row.get("outbox_plan"),
        [],
    )
    if isinstance(actions, list) and actions:
        return actions

    spk_payload = _parse_json_field(sim_row.get("spk_payload"), [])
    if isinstance(spk_payload, list) and spk_payload:
        order_codes = sorted({str(item.get("order_code")) for item in spk_payload if item.get("order_code")})
        return [*spk_payload, {"type": "MOCK_WEBHOOK", "order_codes": order_codes}]
    return []


def _format_iso(value: Any) -> str:
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    if isinstance(value, str) and value:
        return value
    return datetime.now(timezone.utc).isoformat()


def _build_outbox_records(
    *,
    session_id: str,
    run_id: str,
    simulation_id: str,
    sim_row: dict[str, Any],
    run_row: dict[str, Any],
    authorized_at: datetime,
    edited_customer_message: str | None = None,
    webhook_url: str | None = None,
) -> list[dict[str, Any]]:
    before_snapshot = _parse_json_field(run_row.get("before_snapshot"), {})
    proposed_state = _parse_json_field(sim_row.get("proposed_state_json"), {})
    baseline_clock = str(before_snapshot.get("baseline_clock") or proposed_state.get("baseline_clock") or BASELINE_CLOCK)

    orders_by_code: dict[str, dict[str, Any]] = {}
    for src in (before_snapshot.get("orders") or [], proposed_state.get("orders") or []):
        for order in src:
            code = str(order.get("code") or order.get("order_code") or "")
            if code:
                orders_by_code[code] = {**orders_by_code.get(code, {}), **order}

    products_by_code: dict[str, dict[str, Any]] = {}
    for src in (before_snapshot.get("products") or [], proposed_state.get("products") or []):
        for prod in src:
            code = str(prod.get("code") or "")
            if code:
                products_by_code[code] = prod

    vendors_by_code: dict[str, dict[str, Any]] = {}
    for src in (before_snapshot.get("sub_vendors") or [], proposed_state.get("sub_vendors") or []):
        for vendor in src:
            code = str(vendor.get("code") or vendor.get("vendor_code") or "")
            if code:
                vendors_by_code[code] = vendor

    authorized_iso = authorized_at.astimezone(timezone.utc).isoformat()
    sim_short = re.sub(r"[^A-Za-z0-9]", "", simulation_id)[:6].upper() or "SIM"
    validated_webhook = _validate_webhook_url(webhook_url) or _validate_webhook_url(run_row.get("webhook_url"))

    actions = _extract_outbox_actions(sim_row)
    records: list[dict[str, Any]] = []
    spk_index = 0
    saw_customer_message = False
    edited_msg = edited_customer_message.strip() if edited_customer_message and edited_customer_message.strip() else None

    for action in actions:
        action_type = str(action.get("type") or action.get("item_type") or "").upper()
        if action_type == "SPK_SUBVENDOR":
            spk_index += 1
            order_code = str(action.get("order_code") or "")
            vendor_code = str(action.get("vendor_code") or "")
            order_info = orders_by_code.get(order_code, {})
            product_code = str(order_info.get("product_code") or action.get("product_code") or "-")
            product_info = products_by_code.get(product_code, {})
            vendor_info = vendors_by_code.get(vendor_code, {})

            doc_number = f"SPK-{authorized_at:%Y%m%d}-{sim_short}-{spk_index:02d}"
            deadline_min = int(action.get("deadline_minute") or vendor_info.get("lead_time_minutes") or 120)
            agreed_cost = int(
                action.get("cost_idr")
                if action.get("cost_idr") is not None
                else vendor_info.get("extra_cost_per_order_idr", 0)
            )
            payload_json = {
                "document_number": doc_number,
                "order_code": order_code,
                "product_code": product_code,
                "product_name": product_info.get("name") or product_code,
                "qty": order_info.get("qty"),
                "vendor_code": vendor_code,
                "vendor_name": vendor_info.get("name") or vendor_code,
                "vendor_contact": vendor_info.get("contact"),
                "deadline_minute": deadline_min,
                "deadline_clock": _minute_to_wib(baseline_clock, deadline_min),
                "agreed_cost_idr": agreed_cost,
                "cost_idr": agreed_cost,
                "authorized_at": authorized_iso,
                "run_id": run_id,
                "simulation_id": simulation_id,
                "session_id": session_id,
            }
            item_id = str(uuid.uuid4())
            records.append(
                {
                    "id": item_id,
                    "session_id": session_id,
                    "run_id": run_id,
                    "simulation_id": simulation_id,
                    "item_type": "SPK_SUBVENDOR",
                    "document_number": doc_number,
                    "recipient_name": str(vendor_info.get("name") or vendor_code or "Sub-Vendor"),
                    "message_body": None,
                    "payload_json": payload_json,
                    "mock_webhook_url": None,
                    "http_status_code": None,
                    "delivery_status": "READY",
                    "authorized_at": authorized_at,
                }
            )
        elif action_type == "CUSTOMER_MESSAGE":
            saw_customer_message = True
            order_code = str(action.get("order_code") or "")
            order_info = orders_by_code.get(order_code, {})
            template = str(action.get("template") or "RESCHEDULE_VOUCHER")
            default_body = sim_row.get("draft_customer_message")
            if not default_body:
                if template == "REJECT_RUSH_ORDER":
                    default_body = (
                        f"Halo Kak, mohon maaf order kilat {order_code} belum dapat diproses hari ini "
                        "karena kapasitas antrean sudah penuh."
                    )
                else:
                    voucher = int(action.get("voucher_idr") or 15000)
                    default_body = (
                        f"Halo Kak, mohon maaf jadwal produksi pesanan {order_code} mengalami penyesuaian. "
                        f"Kami sertakan voucher kompensasi Rp{voucher:,}."
                    ).replace(",", ".")

            body = edited_msg or str(default_body)
            channel = order_info.get("channel")
            recipient = f"Pembeli {order_code}" + (f" ({channel})" if channel else "")
            item_id = str(uuid.uuid4())
            records.append(
                {
                    "id": item_id,
                    "session_id": session_id,
                    "run_id": run_id,
                    "simulation_id": simulation_id,
                    "item_type": "CUSTOMER_MESSAGE",
                    "document_number": None,
                    "recipient_name": recipient,
                    "message_body": body,
                    "payload_json": {
                        "order_code": order_code,
                        "channel": channel,
                        "template": template,
                        "voucher_idr": action.get("voucher_idr"),
                        "forgone_margin_idr": action.get("forgone_margin_idr"),
                        "authorized_at": authorized_iso,
                    },
                    "mock_webhook_url": None,
                    "http_status_code": None,
                    "delivery_status": "READY_TO_COPY",
                    "authorized_at": authorized_at,
                }
            )
        elif action_type == "MOCK_WEBHOOK":
            default_vendor_hook = next(
                (v.get("webhook_url") for v in vendors_by_code.values() if v.get("webhook_url")),
                None,
            )
            target_url = validated_webhook or _validate_webhook_url(default_vendor_hook) or "https://mock.pace.local/webhook"
            affected_codes = list(
                action.get("order_codes") or _parse_json_field(sim_row.get("affected_order_codes"), [])
            )
            item_id = str(uuid.uuid4())
            records.append(
                {
                    "id": item_id,
                    "session_id": session_id,
                    "run_id": run_id,
                    "simulation_id": simulation_id,
                    "item_type": "MOCK_WEBHOOK",
                    "document_number": None,
                    "recipient_name": target_url,
                    "message_body": None,
                    "payload_json": {
                        "event": "PACE_HITL_APPROVED",
                        "run_id": run_id,
                        "simulation_id": simulation_id,
                        "session_id": session_id,
                        "option_code": sim_row.get("option_code"),
                        "strategy": sim_row.get("strategy"),
                        "order_codes": affected_codes,
                        "late_orders_count": int(sim_row.get("late_orders_count") or 0),
                        "margin_delta_idr": int(sim_row.get("margin_delta_idr") or 0),
                        "authorized_at": authorized_iso,
                    },
                    "mock_webhook_url": target_url,
                    "http_status_code": 200,
                    "delivery_status": "SENT_MOCK",
                    "authorized_at": authorized_at,
                }
            )

    if edited_msg and not saw_customer_message:
        item_id = str(uuid.uuid4())
        records.append(
            {
                "id": item_id,
                "session_id": session_id,
                "run_id": run_id,
                "simulation_id": simulation_id,
                "item_type": "CUSTOMER_MESSAGE",
                "document_number": None,
                "recipient_name": "Pembeli Terdampak",
                "message_body": edited_msg,
                "payload_json": {
                    "order_codes": _parse_json_field(sim_row.get("affected_order_codes"), []),
                    "template": str(sim_row.get("strategy") or "CUSTOM"),
                    "authorized_at": authorized_iso,
                },
                "mock_webhook_url": None,
                "http_status_code": None,
                "delivery_status": "READY_TO_COPY",
                "authorized_at": authorized_at,
            }
        )
    return records


def _validate_new_constraints(new_constraints: dict[str, Any] | None, trigger_type: str = "RISK_AUDIT") -> None:
    if not new_constraints:
        return
    probe = {**new_constraints}
    probe.setdefault("incident_type", trigger_type)
    try:
        coerce_constraints(probe)
    except ValidationError as exc:
        raise HitlBadRequestError(f"Batasan baru pada reject tidak valid: {exc.errors()[0].get('msg')}") from exc


def _build_next_run_hint(
    *,
    run_id: str,
    run_row: dict[str, Any],
    rejection_feedback: str | None,
    new_constraints: dict[str, Any] | None,
) -> dict[str, Any]:
    prev_admin = _parse_json_field(run_row.get("admin_constraints"), {})
    prev_parsed = _parse_json_field(run_row.get("parsed_constraints"), {})
    merged: dict[str, Any] = {**prev_parsed, **prev_admin}
    if new_constraints:
        for key, val in new_constraints.items():
            if val is None:
                continue
            if key in {"locked_orders", "unlock_orders"} and isinstance(val, list) and val:
                merged[key] = sorted({*(merged.get(key) or []), *(str(x) for x in val)})
            else:
                merged[key] = val
    if rejection_feedback:
        merged["raw_instruction"] = rejection_feedback
    trigger_type = str(run_row.get("trigger_type") or merged.get("incident_type") or "RISK_AUDIT")
    merged["incident_type"] = trigger_type
    validated_constraints = coerce_constraints(merged).model_dump()
    return {
        "endpoint": "/runs/start",
        "method": "POST",
        "parent_run_id": run_id,
        "trigger_type": trigger_type,
        "trigger_payload": _parse_json_field(run_row.get("trigger_payload"), {}),
        "admin_constraints": validated_constraints,
    }


def _per_order_costs(actions: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, int]]:
    extra_costs: dict[str, int] = {}
    vouchers: dict[str, int] = {}
    for action in actions:
        atype = str(action.get("type") or "").upper()
        code = str(action.get("order_code") or "")
        if not code:
            continue
        if atype == "SPK_SUBVENDOR" and action.get("cost_idr") is not None:
            extra_costs[code] = int(action["cost_idr"])
        elif atype == "CUSTOMER_MESSAGE" and action.get("voucher_idr") is not None:
            vouchers[code] = int(action["voucher_idr"])
    return extra_costs, vouchers


def _normalize_outbox_row(row: dict[str, Any]) -> dict[str, Any]:
    item_id = str(row.get("id") or "")
    item_type = str(row.get("item_type") or row.get("type") or "")
    payload_json = _parse_json_field(row.get("payload_json"), {})
    mock_url = row.get("mock_webhook_url") or row.get("webhook_target_url") or row.get("target_url")
    status_code = row.get("http_status_code") if row.get("http_status_code") is not None else row.get("webhook_http_status")
    return {
        "id": item_id,
        "session_id": str(row.get("session_id") or ""),
        "run_id": str(row.get("run_id") or ""),
        "simulation_id": str(row.get("simulation_id")) if row.get("simulation_id") is not None else None,
        "item_type": item_type,
        "document_number": row.get("document_number"),
        "recipient_name": row.get("recipient_name"),
        "message_body": row.get("message_body"),
        "payload_json": payload_json,
        "mock_webhook_url": mock_url,
        "http_status_code": int(status_code) if status_code is not None else None,
        "delivery_status": str(row.get("delivery_status") or "READY"),
        "authorized_at": _format_iso(row.get("authorized_at") or row.get("created_at")),
        "pdf_url": f"/outbox/{item_id}/pdf" if item_type == "SPK_SUBVENDOR" and item_id else None,
    }


class SupabaseHitlStore:
    """Adapter PostgreSQL Supabase untuk transaksi atomik HITL dan `outbox_items`."""

    def __init__(self, connection_factory: Callable[[], Any] = open_pg_connection) -> None:
        self._connection_factory = connection_factory
        self._schema_cols: dict[str, dict[str, str]] | None = None

    def _inspect_columns(self, cur: Any) -> dict[str, dict[str, str]]:
        if self._schema_cols is not None:
            return self._schema_cols
        cur.execute(
            """
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name IN ('demo_sessions', 'orders', 'agent_runs', 'simulations', 'outbox_items')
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
            self._schema_cols = cols
        return cols

    @staticmethod
    def _coerce(value: Any, dtype: str | None, *, field_name: str) -> Any:
        if value is None:
            return None
        if dtype == "uuid":
            try:
                return uuid.UUID(str(value))
            except ValueError as exc:
                raise InvalidSessionIdError(f"Format {field_name} tidak valid (harus UUID).") from exc
        if dtype in {"json", "jsonb"} and not isinstance(value, str):
            return json.dumps(value, ensure_ascii=False, default=str)
        return value

    def _prepare_row(
        self,
        table_cols: dict[str, str],
        candidate: dict[str, Any],
        *,
        json_fields: set[str],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for col, val in candidate.items():
            if table_cols and col not in table_cols:
                continue
            dtype = table_cols.get(col)
            if dtype is None and col in json_fields and val is not None and not isinstance(val, str):
                result[col] = json.dumps(val, ensure_ascii=False, default=str)
            else:
                result[col] = self._coerce(val, dtype, field_name=col)
        return result

    def _apply_schedule_to_db(
        self,
        cur: Any,
        *,
        cols_map: dict[str, dict[str, str]],
        session_id: str,
        sim_row: dict[str, Any],
        proposed_schedule: list[dict[str, Any]],
        actions: list[dict[str, Any]],
    ) -> list[str]:
        extra_costs, vouchers = _per_order_costs(actions)
        updated_codes: list[str] = []
        orders_cols = cols_map.get("orders", {})
        proposed_state = _parse_json_field(sim_row.get("proposed_state_json"), {})
        state_orders_by_code = {
            str(o.get("code") or o.get("order_code") or ""): o
            for o in (proposed_state.get("orders") or [])
        }

        if orders_cols or not cols_map:
            fk_col = "session_id" if "session_id" in orders_cols or not orders_cols else "demo_session_id"
            code_col = "code" if "code" in orders_cols or not orders_cols else "order_code"
            sid_param = self._coerce(session_id, orders_cols.get(fk_col), field_name="session_id")
            cur.execute(f"SELECT {code_col} FROM orders WHERE {fk_col} = %s", (sid_param,))
            existing_codes = {str(r[code_col]) for r in cur.fetchall()}

            for slot in proposed_schedule:
                code = str(slot["order_code"])
                status = "LATE" if slot.get("late") else "ON_TRACK"
                extra_cost = extra_costs.get(code, 0)
                voucher = vouchers.get(code, 0)
                if code in existing_codes:
                    update_fields = {
                        "machine_code": slot["machine_code"],
                        "scheduled_start": int(slot["start_minute"]),
                        "scheduled_end": int(slot["end_minute"]),
                        "status": status,
                        "extra_cost_idr": extra_cost,
                        "voucher_idr": voucher,
                    }
                    filtered = self._prepare_row(orders_cols, update_fields, json_fields=set())
                    set_sql = ", ".join(f"{col} = %({col})s" for col in filtered)
                    filtered["_sid"] = sid_param
                    filtered["_code"] = code
                    cur.execute(
                        f"UPDATE orders SET {set_sql} WHERE {fk_col} = %(_sid)s AND {code_col} = %(_code)s",
                        filtered,
                    )
                else:
                    src_order = state_orders_by_code.get(code, {})
                    insert_fields = {
                        "id": str(uuid.uuid4()),
                        fk_col: sid_param,
                        code_col: code,
                        "channel": src_order.get("channel") or "Direct",
                        "product_code": src_order.get("product_code") or "KAOS_SABLON",
                        "qty": int(src_order.get("qty") or 1),
                        "machine_code": slot["machine_code"],
                        "duration_minutes": int(slot["end_minute"]) - int(slot["start_minute"]),
                        "sla_deadline_minute": int(slot.get("sla_deadline_minute") or 720),
                        "value_idr": int(src_order.get("value_idr") or 0),
                        "estimated_margin_idr": int(src_order.get("estimated_margin_idr") or 0),
                        "margin_floor_idr": int(src_order.get("margin_floor_idr") or 0),
                        "scheduled_start": int(slot["start_minute"]),
                        "scheduled_end": int(slot["end_minute"]),
                        "status": status,
                        "is_rush": bool(src_order.get("is_rush", True)),
                        "is_locked": bool(src_order.get("is_locked", False)),
                        "extra_cost_idr": extra_cost,
                        "voucher_idr": voucher,
                    }
                    filtered = self._prepare_row(orders_cols, insert_fields, json_fields=set())
                    cols = list(filtered.keys())
                    placeholders = ", ".join(f"%({c})s" for c in cols)
                    cur.execute(
                        f"INSERT INTO orders ({', '.join(cols)}) VALUES ({placeholders})",
                        filtered,
                    )
                updated_codes.append(code)

        demo_cols = cols_map.get("demo_sessions", {})
        if "state_json" in demo_cols and proposed_state:
            key_col = "session_id" if "session_id" in demo_cols else "id"
            sid_param = self._coerce(session_id, demo_cols.get(key_col), field_name="session_id")
            cur.execute(
                f"UPDATE demo_sessions SET state_json = %s WHERE {key_col} = %s",
                (json.dumps(proposed_state, ensure_ascii=False, default=str), sid_param),
            )
            if not updated_codes:
                updated_codes = [str(s["order_code"]) for s in proposed_schedule]

        return updated_codes

    def approve_run(
        self,
        *,
        run_id: str,
        session_id: str,
        simulation_id: str,
        edited_customer_message: str | None = None,
        webhook_url: str | None = None,
    ) -> dict[str, Any]:
        _validate_webhook_url(webhook_url)
        authorized_at = datetime.now(timezone.utc)

        try:
            with self._connection_factory() as conn:
                try:
                    with conn.cursor() as cur:
                        cols_map = self._inspect_columns(cur)
                        run_cols = cols_map.get("agent_runs", {})
                        sim_cols = cols_map.get("simulations", {})
                        outbox_cols = cols_map.get("outbox_items", {})

                        run_id_param = self._coerce(run_id, run_cols.get("id"), field_name="run_id")
                        run_sid_param = self._coerce(session_id, run_cols.get("session_id"), field_name="session_id")
                        cur.execute(
                            "SELECT * FROM agent_runs WHERE id = %s AND session_id = %s FOR UPDATE",
                            (run_id_param, run_sid_param),
                        )
                        run_row = cur.fetchone()
                        if run_row is None:
                            raise HitlResourceNotFoundError("Run tidak ditemukan untuk session_id ini.")
                        if str(run_row.get("status")) != "AWAITING_APPROVAL":
                            raise HitlConflictError(
                                f"Run {run_id} berstatus {run_row.get('status')} dan tidak dapat disetujui ulang."
                            )

                        sim_id_col = "id" if "id" in sim_cols or not sim_cols else "simulation_id"
                        sim_id_param = self._coerce(simulation_id, sim_cols.get(sim_id_col), field_name="simulation_id")
                        sim_run_param = self._coerce(run_id, sim_cols.get("run_id"), field_name="run_id")
                        if "session_id" in sim_cols:
                            sim_sid_param = self._coerce(session_id, sim_cols.get("session_id"), field_name="session_id")
                            cur.execute(
                                f"SELECT * FROM simulations WHERE {sim_id_col} = %s AND run_id = %s AND session_id = %s LIMIT 1",
                                (sim_id_param, sim_run_param, sim_sid_param),
                            )
                        else:
                            cur.execute(
                                f"SELECT * FROM simulations WHERE {sim_id_col} = %s AND run_id = %s LIMIT 1",
                                (sim_id_param, sim_run_param),
                            )
                        sim_row = cur.fetchone()
                        if sim_row is None:
                            raise HitlResourceNotFoundError(
                                "Simulasi tidak ditemukan atau bukan milik run_id dan session_id ini."
                            )

                        proposed_schedule = _extract_proposed_schedule(sim_row)
                        actions = _extract_outbox_actions(sim_row)

                        # 1. Update orders murni dari simulations.proposed_schedule
                        updated_orders = self._apply_schedule_to_db(
                            cur,
                            cols_map=cols_map,
                            session_id=session_id,
                            sim_row=sim_row,
                            proposed_schedule=proposed_schedule,
                            actions=actions,
                        )

                        # 2. Update agent_runs -> APPROVED
                        run_updates = self._prepare_row(
                            run_cols,
                            {
                                "status": "APPROVED",
                                "selected_simulation_id": simulation_id,
                                "completed_at": authorized_at,
                            },
                            json_fields=set(),
                        )
                        set_run_sql = ", ".join(f"{col} = %({col})s" for col in run_updates)
                        run_updates["_rid"] = run_id_param
                        cur.execute(f"UPDATE agent_runs SET {set_run_sql} WHERE id = %(_rid)s", run_updates)

                        # 3. Update simulations -> APPROVED (terpilih) & REJECTED (opsi lain)
                        cur.execute(
                            f"UPDATE simulations SET approval_status = 'APPROVED' WHERE {sim_id_col} = %s",
                            (sim_id_param,),
                        )
                        cur.execute(
                            f"UPDATE simulations SET approval_status = 'REJECTED' WHERE run_id = %s AND {sim_id_col} <> %s",
                            (sim_run_param, sim_id_param),
                        )

                        # 4. Tulis outbox_items
                        outbox_records = _build_outbox_records(
                            session_id=session_id,
                            run_id=run_id,
                            simulation_id=simulation_id,
                            sim_row=sim_row,
                            run_row=run_row,
                            authorized_at=authorized_at,
                            edited_customer_message=edited_customer_message,
                            webhook_url=webhook_url,
                        )
                        json_outbox = {"payload_json"}
                        for rec in outbox_records:
                            candidate = {
                                **rec,
                                "type": rec["item_type"],
                                "webhook_target_url": rec["mock_webhook_url"],
                                "webhook_http_status": rec["http_status_code"],
                            }
                            if not outbox_cols:
                                candidate = dict(rec)
                            prepared = self._prepare_row(outbox_cols, candidate, json_fields=json_outbox)
                            cols = list(prepared.keys())
                            placeholders = ", ".join(f"%({c})s" for c in cols)
                            cur.execute(
                                f"INSERT INTO outbox_items ({', '.join(cols)}) VALUES ({placeholders})",
                                prepared,
                            )

                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
        except (HitlBadRequestError, HitlResourceNotFoundError, HitlConflictError, InvalidSessionIdError, DatabaseError):
            raise
        except psycopg.errors.DataError as exc:
            raise HitlBadRequestError("Format ID pada permintaan approve ditolak database.") from exc
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Gagal mengeksekusi transaksi approve HITL di Supabase.") from exc

        return {
            "run_id": run_id,
            "session_id": session_id,
            "selected_simulation_id": simulation_id,
            "status": "APPROVED",
            "updated_orders": updated_orders,
            "outbox_items": [_normalize_outbox_row(r) for r in outbox_records],
            "completed_at": authorized_at.isoformat(),
        }

    def reject_run(
        self,
        *,
        run_id: str,
        session_id: str,
        rejection_feedback: str | None = None,
        new_constraints: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        completed_at = datetime.now(timezone.utc)
        feedback = rejection_feedback.strip() if rejection_feedback and rejection_feedback.strip() else None
        _validate_new_constraints(new_constraints)

        try:
            with self._connection_factory() as conn:
                try:
                    with conn.cursor() as cur:
                        cols_map = self._inspect_columns(cur)
                        run_cols = cols_map.get("agent_runs", {})
                        sim_cols = cols_map.get("simulations", {})

                        run_id_param = self._coerce(run_id, run_cols.get("id"), field_name="run_id")
                        run_sid_param = self._coerce(session_id, run_cols.get("session_id"), field_name="session_id")
                        cur.execute(
                            "SELECT * FROM agent_runs WHERE id = %s AND session_id = %s FOR UPDATE",
                            (run_id_param, run_sid_param),
                        )
                        run_row = cur.fetchone()
                        if run_row is None:
                            raise HitlResourceNotFoundError("Run tidak ditemukan untuk session_id ini.")
                        if str(run_row.get("status")) != "AWAITING_APPROVAL":
                            raise HitlConflictError(
                                f"Run {run_id} berstatus {run_row.get('status')} dan tidak dapat ditolak."
                            )

                        run_updates = self._prepare_row(
                            run_cols,
                            {
                                "status": "REJECTED",
                                "completed_at": completed_at,
                                "rejection_feedback": feedback,
                                "rejection_reason": feedback,
                            },
                            json_fields=set(),
                        )
                        set_sql = ", ".join(f"{col} = %({col})s" for col in run_updates)
                        run_updates["_rid"] = run_id_param
                        cur.execute(f"UPDATE agent_runs SET {set_sql} WHERE id = %(_rid)s", run_updates)

                        sim_run_param = self._coerce(run_id, sim_cols.get("run_id"), field_name="run_id")
                        cur.execute(
                            "UPDATE simulations SET approval_status = 'REJECTED', rejection_reason = %s WHERE run_id = %s",
                            (feedback, sim_run_param),
                        )

                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
        except (HitlBadRequestError, HitlResourceNotFoundError, HitlConflictError, InvalidSessionIdError, DatabaseError):
            raise
        except psycopg.errors.DataError as exc:
            raise HitlBadRequestError("Format ID pada permintaan reject ditolak database.") from exc
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Gagal mencatat penolakan HITL di Supabase.") from exc

        hint = _build_next_run_hint(
            run_id=run_id,
            run_row=run_row,
            rejection_feedback=feedback,
            new_constraints=new_constraints,
        )
        return {
            "run_id": run_id,
            "session_id": session_id,
            "status": "REJECTED",
            "rejection_feedback": feedback,
            "next_run_hint": hint,
            "completed_at": completed_at.isoformat(),
        }

    def list_outbox(
        self,
        *,
        session_id: str,
        run_id: str | None = None,
        item_type: str | None = None,
    ) -> list[dict[str, Any]]:
        try:
            with self._connection_factory() as conn:
                with conn.cursor() as cur:
                    cols_map = self._inspect_columns(cur)
                    outbox_cols = cols_map.get("outbox_items", {})
                    sid_param = self._coerce(session_id, outbox_cols.get("session_id"), field_name="session_id")

                    clauses = ["session_id = %s"]
                    params: list[Any] = [sid_param]
                    if run_id:
                        rid_param = self._coerce(run_id, outbox_cols.get("run_id"), field_name="run_id")
                        clauses.append("run_id = %s")
                        params.append(rid_param)
                    if item_type:
                        type_col = "item_type" if "item_type" in outbox_cols or not outbox_cols else "type"
                        clauses.append(f"{type_col} = %s")
                        params.append(item_type.strip().upper())

                    order_col = "authorized_at DESC" if "authorized_at" in outbox_cols or not outbox_cols else "id"
                    sql = f"SELECT * FROM outbox_items WHERE {' AND '.join(clauses)} ORDER BY {order_col}"
                    cur.execute(sql, tuple(params))
                    rows = cur.fetchall()
        except (InvalidSessionIdError, DatabaseError):
            raise
        except psycopg.errors.DataError as exc:
            raise HitlBadRequestError("Parameter filter outbox tidak valid.") from exc
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Gagal membaca data outbox_items dari Supabase.") from exc

        return [_normalize_outbox_row(dict(r)) for r in rows]

    def get_outbox_item(self, *, session_id: str, item_id: str) -> dict[str, Any] | None:
        try:
            with self._connection_factory() as conn:
                with conn.cursor() as cur:
                    cols_map = self._inspect_columns(cur)
                    outbox_cols = cols_map.get("outbox_items", {})
                    id_param = self._coerce(item_id, outbox_cols.get("id"), field_name="item_id")
                    sid_param = self._coerce(session_id, outbox_cols.get("session_id"), field_name="session_id")
                    cur.execute(
                        "SELECT * FROM outbox_items WHERE id = %s AND session_id = %s LIMIT 1",
                        (id_param, sid_param),
                    )
                    row = cur.fetchone()
        except (InvalidSessionIdError, DatabaseError):
            raise
        except psycopg.errors.DataError as exc:
            raise HitlBadRequestError("Format item_id outbox tidak valid.") from exc
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Gagal membaca item outbox dari Supabase.") from exc

        return _normalize_outbox_row(dict(row)) if row is not None else None


class InMemoryHitlStore:
    """Store in-memory HITL & outbox yang terhubung ke InMemorySessionRepository + InMemoryRunStore."""

    def __init__(
        self,
        *,
        session_repo: InMemorySessionRepository,
        run_store: InMemoryRunStore,
    ) -> None:
        self._session_repo = session_repo
        self._run_store = run_store
        self.outbox_items: dict[str, dict[str, Any]] = {}
        self.outbox_order: list[str] = []

    def approve_run(
        self,
        *,
        run_id: str,
        session_id: str,
        simulation_id: str,
        edited_customer_message: str | None = None,
        webhook_url: str | None = None,
    ) -> dict[str, Any]:
        _validate_webhook_url(webhook_url)
        run_row = self._run_store.agent_runs.get(run_id)
        if run_row is None or run_row.get("session_id") != session_id:
            raise HitlResourceNotFoundError("Run tidak ditemukan untuk session_id ini.")
        if run_row.get("status") != "AWAITING_APPROVAL":
            raise HitlConflictError(
                f"Run {run_id} berstatus {run_row.get('status')} dan tidak dapat disetujui ulang."
            )

        sim_row = self._run_store.simulations.get(simulation_id)
        if (
            sim_row is None
            or sim_row.get("run_id") != run_id
            or sim_row.get("session_id", session_id) != session_id
        ):
            raise HitlResourceNotFoundError("Simulasi tidak ditemukan atau bukan milik run_id dan session_id ini.")

        authorized_at = datetime.now(timezone.utc)
        proposed_schedule = _extract_proposed_schedule(sim_row)
        actions = _extract_outbox_actions(sim_row)
        extra_costs, vouchers = _per_order_costs(actions)

        # Snapshot untuk rollback otomatis jika ada kegagalan di tengah transaksi.
        session_state = self._session_repo.get_session_state(session_id)
        prev_orders = copy.deepcopy(session_state.get("orders") or [])
        prev_run = copy.deepcopy(run_row)
        prev_sims = {
            sid: copy.deepcopy(s)
            for sid, s in self._run_store.simulations.items()
            if s.get("run_id") == run_id
        }
        prev_outbox = copy.deepcopy(self.outbox_items)
        prev_outbox_order = list(self.outbox_order)

        try:
            orders = session_state.get("orders") or []
            orders_by_code = {str(o.get("code")): o for o in orders}
            proposed_state_orders = {
                str(o.get("code")): o
                for o in (_parse_json_field(sim_row.get("proposed_state_json"), {}).get("orders") or [])
            }
            updated_orders: list[str] = []
            for slot in proposed_schedule:
                code = str(slot["order_code"])
                status = "LATE" if slot.get("late") else "ON_TRACK"
                extra_cost = extra_costs.get(code, 0)
                voucher = vouchers.get(code, 0)
                if code in orders_by_code:
                    target = orders_by_code[code]
                    target["machine_code"] = slot["machine_code"]
                    target["scheduled_start"] = int(slot["start_minute"])
                    target["scheduled_end"] = int(slot["end_minute"])
                    target["status"] = status
                    target["extra_cost_idr"] = extra_cost
                    target["voucher_idr"] = voucher
                else:
                    src = copy.deepcopy(proposed_state_orders.get(code, {}))
                    src.update(
                        {
                            "code": code,
                            "machine_code": slot["machine_code"],
                            "scheduled_start": int(slot["start_minute"]),
                            "scheduled_end": int(slot["end_minute"]),
                            "sla_deadline_minute": int(slot.get("sla_deadline_minute") or 720),
                            "duration_minutes": int(slot["end_minute"]) - int(slot["start_minute"]),
                            "status": status,
                            "extra_cost_idr": extra_cost,
                            "voucher_idr": voucher,
                            "is_rush": True,
                        }
                    )
                    orders.append(src)
                updated_orders.append(code)
            session_state["orders"] = orders

            run_row["status"] = "APPROVED"
            run_row["selected_simulation_id"] = simulation_id
            run_row["completed_at"] = authorized_at.isoformat()

            for sid, sim in self._run_store.simulations.items():
                if sim.get("run_id") == run_id:
                    sim["approval_status"] = "APPROVED" if sid == simulation_id else "REJECTED"

            outbox_records = _build_outbox_records(
                session_id=session_id,
                run_id=run_id,
                simulation_id=simulation_id,
                sim_row=sim_row,
                run_row=run_row,
                authorized_at=authorized_at,
                edited_customer_message=edited_customer_message,
                webhook_url=webhook_url,
            )
            normalized_outbox: list[dict[str, Any]] = []
            for rec in outbox_records:
                norm = _normalize_outbox_row(rec)
                self.outbox_items[norm["id"]] = copy.deepcopy(norm)
                self.outbox_order.append(norm["id"])
                normalized_outbox.append(norm)
        except Exception:
            session_state["orders"] = prev_orders
            self._run_store.agent_runs[run_id] = prev_run
            for sid, old_sim in prev_sims.items():
                self._run_store.simulations[sid] = old_sim
            self.outbox_items = prev_outbox
            self.outbox_order = prev_outbox_order
            raise

        return {
            "run_id": run_id,
            "session_id": session_id,
            "selected_simulation_id": simulation_id,
            "status": "APPROVED",
            "updated_orders": updated_orders,
            "outbox_items": normalized_outbox,
            "completed_at": authorized_at.isoformat(),
        }

    def reject_run(
        self,
        *,
        run_id: str,
        session_id: str,
        rejection_feedback: str | None = None,
        new_constraints: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        run_row = self._run_store.agent_runs.get(run_id)
        if run_row is None or run_row.get("session_id") != session_id:
            raise HitlResourceNotFoundError("Run tidak ditemukan untuk session_id ini.")
        if run_row.get("status") != "AWAITING_APPROVAL":
            raise HitlConflictError(
                f"Run {run_id} berstatus {run_row.get('status')} dan tidak dapat ditolak."
            )

        completed_at = datetime.now(timezone.utc)
        feedback = rejection_feedback.strip() if rejection_feedback and rejection_feedback.strip() else None
        _validate_new_constraints(new_constraints, trigger_type=str(run_row.get("trigger_type") or "RISK_AUDIT"))

        run_row["status"] = "REJECTED"
        run_row["rejection_feedback"] = feedback
        run_row["completed_at"] = completed_at.isoformat()

        for sim in self._run_store.simulations.values():
            if sim.get("run_id") == run_id:
                sim["approval_status"] = "REJECTED"
                sim["rejection_reason"] = feedback

        hint = _build_next_run_hint(
            run_id=run_id,
            run_row=run_row,
            rejection_feedback=feedback,
            new_constraints=new_constraints,
        )
        return {
            "run_id": run_id,
            "session_id": session_id,
            "status": "REJECTED",
            "rejection_feedback": feedback,
            "next_run_hint": hint,
            "completed_at": completed_at.isoformat(),
        }

    def list_outbox(
        self,
        *,
        session_id: str,
        run_id: str | None = None,
        item_type: str | None = None,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        wanted_type = item_type.strip().upper() if item_type else None
        for item_id in reversed(self.outbox_order):
            row = self.outbox_items.get(item_id)
            if not row or row.get("session_id") != session_id:
                continue
            if run_id and row.get("run_id") != run_id:
                continue
            if wanted_type and row.get("item_type") != wanted_type:
                continue
            results.append(copy.deepcopy(row))
        return results

    def get_outbox_item(self, *, session_id: str, item_id: str) -> dict[str, Any] | None:
        row = self.outbox_items.get(item_id)
        if row is None or row.get("session_id") != session_id:
            return None
        return copy.deepcopy(row)
