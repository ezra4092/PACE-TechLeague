"""Adapter penyimpanan hasil simulasi ke store/tabel `simulations`.

Dipisahkan dari `optimizer.py` agar fungsi optimasi tetap murni (tanpa DB,
tanpa network, tanpa side-effect) dan unit test tidak bergantung pada Supabase.
"""

from __future__ import annotations

import copy
import json
import uuid
from typing import Any, Callable, Protocol


class SimulationStore(Protocol):
    """Kontrak repositori untuk menyimpan dan membaca entri tabel `simulations`."""

    def save_many(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Simpan sekumpulan hasil simulasi dan kembalikan record tersimpan."""

    def get_by_id(self, simulation_id: str) -> dict[str, Any] | None:
        """Ambil satu simulasi berdasarkan `simulation_id`."""

    def list_by_run(self, run_id: str) -> list[dict[str, Any]]:
        """Ambil seluruh simulasi milik `run_id`."""


class InMemorySimulationStore:
    """Implementasi store di memori untuk unit test dan eksekusi lokal tanpa DB."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}

    def save_many(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        saved: list[dict[str, Any]] = []
        for record in records:
            sim_id = str(record["simulation_id"])
            stored = copy.deepcopy(record)
            self._records[sim_id] = stored
            saved.append(copy.deepcopy(stored))
        return saved

    def get_by_id(self, simulation_id: str) -> dict[str, Any] | None:
        found = self._records.get(str(simulation_id))
        return copy.deepcopy(found) if found is not None else None

    def list_by_run(self, run_id: str) -> list[dict[str, Any]]:
        return [
            copy.deepcopy(row)
            for row in self._records.values()
            if row.get("run_id") == run_id
        ]


class PostgresSimulationStore:
    """Adapter penyimpanan ke tabel `simulations` PostgreSQL/Supabase.

    Menerima `connection_factory` (mis. pool psycopg) agar tidak membuka koneksi
    pada waktu impor dan mudah diuji dengan koneksi mock/in-memory.
    """

    INSERT_SQL = """
        INSERT INTO simulations (
            id, run_id, option_code, title, strategy, is_relaxed, summary,
            affected_order_codes, late_orders_count, margin_delta_idr,
            violates_margin_floor, proposed_state_json, draft_customer_message,
            requires_spk, spk_payload, approval_status, rejection_reason
        ) VALUES (
            %(id)s, %(run_id)s, %(option_code)s, %(title)s, %(strategy)s,
            %(is_relaxed)s, %(summary)s, %(affected_order_codes)s,
            %(late_orders_count)s, %(margin_delta_idr)s, %(violates_margin_floor)s,
            %(proposed_state_json)s, %(draft_customer_message)s,
            %(requires_spk)s, %(spk_payload)s, %(approval_status)s, %(rejection_reason)s
        )
        ON CONFLICT (id) DO NOTHING
    """

    def __init__(self, connection_factory: Callable[[], Any]) -> None:
        self._connection_factory = connection_factory

    def save_many(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not records:
            return []
        with self._connection_factory() as conn:
            with conn.cursor() as cur:
                for record in records:
                    params = {
                        **record,
                        "affected_order_codes": json.dumps(record["affected_order_codes"]),
                        "proposed_state_json": json.dumps(record["proposed_state_json"]),
                        "spk_payload": json.dumps(record["spk_payload"]),
                    }
                    cur.execute(self.INSERT_SQL, params)
            conn.commit()
        return copy.deepcopy(records)

    def get_by_id(self, simulation_id: str) -> dict[str, Any] | None:
        with self._connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM simulations WHERE id = %s", (simulation_id,))
                row = cur.fetchone()
        return dict(row) if isinstance(row, dict) else row

    def list_by_run(self, run_id: str) -> list[dict[str, Any]]:
        with self._connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM simulations WHERE run_id = %s ORDER BY option_code", (run_id,))
                rows = cur.fetchall()
        return [dict(row) if isinstance(row, dict) else row for row in rows]


def apply_proposed_schedule(state: dict[str, Any], option: dict[str, Any]) -> dict[str, Any]:
    """Terapkan `proposed_schedule` opsi ke salinan `state_json` untuk `proposed_state_json`."""
    next_state = copy.deepcopy(state)
    slots_by_code = {slot["order_code"]: slot for slot in option.get("proposed_schedule", [])}
    orders = next_state.get("orders") or []
    existing_codes = {str(order.get("code")) for order in orders}

    for order in orders:
        code = str(order.get("code"))
        slot = slots_by_code.get(code)
        if slot is None:
            continue
        order["machine_code"] = slot["machine_code"]
        order["scheduled_start"] = slot["start_minute"]
        order["scheduled_end"] = slot["end_minute"]
        order["status"] = "LATE" if slot.get("late") else "ON_TRACK"

    for code, slot in slots_by_code.items():
        if code in existing_codes:
            continue
        orders.append(
            {
                "code": code,
                "machine_code": slot["machine_code"],
                "scheduled_start": slot["start_minute"],
                "scheduled_end": slot["end_minute"],
                "sla_deadline_minute": slot["sla_deadline_minute"],
                "status": "LATE" if slot.get("late") else "ON_TRACK",
                "is_rush": True,
            }
        )
    next_state["orders"] = orders
    return next_state


def build_simulation_records(
    result: dict[str, Any],
    *,
    run_id: str,
    state: dict[str, Any],
    is_relaxed: bool = False,
    draft_messages: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Ubah keluaran murni `generate_options` menjadi daftar baris siap simpan ke `simulations`."""
    if result.get("status") != "OK":
        return []

    records: list[dict[str, Any]] = []
    messages = draft_messages or {}
    for option in result.get("options", []):
        sim_id = str(uuid.UUID(str(option["simulation_id"])))
        outbox = option.get("outbox_plan") or []
        spk_items = [item for item in outbox if item.get("type") == "SPK_SUBVENDOR"]
        records.append(
            {
                "id": sim_id,
                "simulation_id": sim_id,
                "run_id": run_id,
                "option_code": option["option_code"],
                "title": option["title"],
                "strategy": option["strategy"],
                "is_relaxed": is_relaxed,
                "summary": option["rationale"],
                "affected_order_codes": list(option.get("affected_order_codes") or []),
                "late_orders_count": int(option["late_orders_count"]),
                "margin_delta_idr": int(option["margin_delta_idr"]),
                "violates_margin_floor": bool(option["violates_margin_floor"]),
                "proposed_state_json": apply_proposed_schedule(state, option),
                "draft_customer_message": messages.get(option["option_code"]),
                "requires_spk": bool(spk_items),
                "spk_payload": spk_items,
                "proposed_schedule": copy.deepcopy(option.get("proposed_schedule") or []),
                "proposed_outbox_actions": copy.deepcopy(outbox),
                "meta": copy.deepcopy(option.get("meta") or {}),
                "approval_status": "PENDING",
                "rejection_reason": None,
            }
        )
    return records


def persist_simulations(
    store: SimulationStore,
    result: dict[str, Any],
    *,
    run_id: str,
    state: dict[str, Any],
    is_relaxed: bool = False,
    draft_messages: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Bangun dan simpan opsi simulasi ke `store` terpisah dari modul optimizer."""
    records = build_simulation_records(
        result,
        run_id=run_id,
        state=state,
        is_relaxed=is_relaxed,
        draft_messages=draft_messages,
    )
    if not records:
        return []
    return store.save_many(records)
