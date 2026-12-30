"""Koneksi PostgreSQL Supabase & repositori isolasi sesi demo."""

from __future__ import annotations

import copy
import json
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol

import psycopg
from psycopg.rows import dict_row

from app.config import get_settings
from app.seed_data import load_default_seed

DEFAULT_SEED_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "pace_seed.json"

ALLOWED_CHILD_TABLES = ("machines", "orders", "materials", "sub_vendors", "products")
TABLE_ORDER_CLAUSE = {
    "machines": "code",
    "orders": "sla_deadline_minute, code",
    "materials": "code",
    "sub_vendors": "code",
    "products": "code",
}


class DatabaseError(Exception):
    """Base error lapisan database (pesan aman untuk dikonsumsi endpoint)."""


class DatabaseConfigError(DatabaseError):
    """DATABASE_URL belum disetel atau tidak valid."""


class DatabaseUnavailableError(DatabaseError):
    """Koneksi atau kueri ke Supabase gagal."""


class InvalidSessionIdError(Exception):
    """Format `session_id` tidak valid."""


class WorkspacePatchError(Exception):
    """Payload/target update workspace tidak valid (HTTP 400)."""


class SessionRepository(Protocol):
    """Kontrak abstrak repositori sesi agar endpoint mudah diuji tanpa Supabase."""

    def ping(self) -> int:
        """Jalankan `SELECT 1` untuk health check."""

    def get_or_create_dashboard(self, session_id: str) -> tuple[dict[str, Any], bool]:
        """Ambil state sesi; otomatis seed jika `session_id` belum ada."""

    def reset_session(self, session_id: str) -> dict[str, Any]:
        """Reset state sesi tertentu lewat `seed_or_reset_demo_session`."""

    def patch_workspace(self, session_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        """Terapkan CRUD mini workspace (mesin/bahan/order) khusus untuk `session_id`."""

    def get_last_agent_run_at(self, session_id: str) -> tuple[datetime | None, datetime]:
        """Ambil `(last_agent_run_at, current_utc_time)` untuk pengecekan cooldown."""

    def mark_agent_run_started(self, session_id: str, cooldown_seconds: int) -> tuple[bool, datetime | None, datetime]:
        """Catat timestamp eksekusi agen secara atomik jika tidak melanggar cooldown."""


@dataclass(frozen=True)
class _SchemaMeta:
    session_key_col: str
    session_key_is_uuid: bool
    seed_param_is_uuid: bool
    has_state_json: bool
    has_last_agent_run_at: bool
    child_tables: dict[str, set[str]]


@contextmanager
def open_pg_connection(database_url: str | None = None) -> Iterator[psycopg.Connection]:
    """Buka koneksi PostgreSQL Supabase menggunakan `DATABASE_URL` dari environment."""
    url = (database_url if database_url is not None else get_settings().database_url).strip()
    if not url:
        raise DatabaseConfigError("DATABASE_URL belum dikonfigurasi pada backend/.env atau environment.")
    try:
        conn = psycopg.connect(
            url,
            row_factory=dict_row,
            connect_timeout=5,
            prepare_threshold=None,
        )
    except psycopg.Error as exc:
        raise DatabaseUnavailableError("Gagal terhubung ke database PostgreSQL Supabase.") from exc

    try:
        yield conn
    finally:
        conn.close()


def _apply_workspace_patch(state: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Terapkan perubahan CRUD mini secara deterministik pada salinan state sesi."""
    next_state = copy.deepcopy(state)
    machines = [dict(m) for m in (next_state.get("machines") or [])]
    materials = [dict(m) for m in (next_state.get("materials") or [])]
    orders = [dict(o) for o in (next_state.get("orders") or [])]
    products_by_code = {str(p.get("code")): p for p in (next_state.get("products") or []) if p.get("code")}

    machine_by_code = {str(m.get("code")): m for m in machines}
    for m_patch in patch.get("machines") or []:
        code = str(m_patch.get("code") or "")
        target = machine_by_code.get(code)
        if target is None:
            raise WorkspacePatchError(f"Mesin '{code}' tidak ditemukan di workspace.")
        if m_patch.get("status") is not None:
            target["status"] = str(m_patch["status"]).upper()
            if target["status"] == "ACTIVE":
                target["down_from"] = None
                target["down_until"] = None
        if "down_from" in m_patch and m_patch["down_from"] is not None:
            target["down_from"] = int(m_patch["down_from"])
        if "down_until" in m_patch and m_patch["down_until"] is not None:
            target["down_until"] = int(m_patch["down_until"])
        if (
            target.get("status") == "DOWN"
            and target.get("down_from") is not None
            and target.get("down_until") is not None
            and int(target["down_until"]) <= int(target["down_from"])
        ):
            raise WorkspacePatchError("down_until harus lebih besar dari down_from.")

    material_by_code = {str(m.get("code")): m for m in materials}
    for mat_patch in patch.get("materials") or []:
        code = str(mat_patch.get("code") or "")
        target = material_by_code.get(code)
        if target is None:
            raise WorkspacePatchError(f"Bahan '{code}' tidak ditemukan di workspace.")
        target["stock_qty"] = float(mat_patch["stock_qty"])

    orders_by_code = {str(o.get("code")): o for o in orders}
    for o_patch in patch.get("orders") or []:
        code = str(o_patch.get("code") or "")
        existing = orders_by_code.get(code)
        if existing is not None:
            for key, val in o_patch.items():
                if key != "code" and val is not None:
                    existing[key] = val
        else:
            product_code = str(o_patch.get("product_code") or "KAOS_SABLON")
            product = products_by_code.get(product_code, {})
            qty = int(o_patch.get("qty") or 1)
            duration = o_patch.get("duration_minutes")
            if duration is None:
                duration = int(product.get("setup_minutes") or 10) + int(product.get("minutes_per_unit") or 6) * qty
            start = o_patch.get("scheduled_start")
            end = o_patch.get("scheduled_end")
            if end is None and start is not None:
                end = int(start) + int(duration)
            new_order = {
                "code": code,
                "channel": o_patch.get("channel") or "Direct",
                "product_code": product_code,
                "qty": qty,
                "machine_code": o_patch.get("machine_code") or "A",
                "duration_minutes": int(duration),
                "sla_deadline_minute": int(o_patch.get("sla_deadline_minute") or 720),
                "value_idr": int(o_patch.get("value_idr") or int(product.get("base_price_idr") or 120000) * qty),
                "estimated_margin_idr": int(
                    o_patch.get("estimated_margin_idr")
                    or max(0, (int(product.get("base_price_idr") or 120000) - int(product.get("base_cost_idr") or 75000)) * qty)
                ),
                "margin_floor_idr": int(o_patch.get("margin_floor_idr") or 0),
                "scheduled_start": start,
                "scheduled_end": end,
                "status": "ON_TRACK",
                "is_rush": bool(o_patch.get("is_rush", False)),
                "is_locked": bool(o_patch.get("is_locked", False)),
                "extra_cost_idr": 0,
                "voucher_idr": 0,
            }
            orders.append(new_order)
            orders_by_code[code] = new_order

    for code in patch.get("lock_orders") or []:
        if str(code) not in orders_by_code:
            raise WorkspacePatchError(f"Order '{code}' tidak ditemukan untuk dikunci.")
        orders_by_code[str(code)]["is_locked"] = True

    for code in patch.get("unlock_orders") or []:
        if str(code) not in orders_by_code:
            raise WorkspacePatchError(f"Order '{code}' tidak ditemukan untuk dibuka kuncinya.")
        orders_by_code[str(code)]["is_locked"] = False

    delete_codes = {str(c) for c in (patch.get("delete_order_codes") or [])}
    if delete_codes:
        orders = [o for o in orders if str(o.get("code")) not in delete_codes]

    next_state["machines"] = machines
    next_state["materials"] = materials
    next_state["orders"] = orders
    return next_state


class SupabaseSessionRepository:
    """Repositori PostgreSQL Supabase berbasis `demo_sessions` dan `seed_or_reset_demo_session`."""

    def __init__(self, connection_factory: Callable[[], Any] = open_pg_connection) -> None:
        self._connection_factory = connection_factory
        self._schema_meta: _SchemaMeta | None = None

    def _inspect_schema(self, cur: Any) -> _SchemaMeta:
        if self._schema_meta is not None:
            return self._schema_meta

        cur.execute(
            """
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name IN ('demo_sessions', 'machines', 'orders', 'materials', 'sub_vendors', 'products')
            """
        )
        rows = cur.fetchall()
        cols_by_table: dict[str, dict[str, str]] = {}
        for row in rows:
            tname = str(row["table_name"])
            cname = str(row["column_name"])
            dtype = str(row.get("data_type") or "").lower()
            cols_by_table.setdefault(tname, {})[cname] = dtype

        demo_cols = cols_by_table.get("demo_sessions", {})
        session_key_col = "session_id" if "session_id" in demo_cols else ("id" if "id" in demo_cols else "session_id")
        session_key_is_uuid = demo_cols.get(session_key_col) == "uuid"

        child_tables: dict[str, set[str]] = {}
        for tname in ALLOWED_CHILD_TABLES:
            if tname in cols_by_table:
                child_tables[tname] = set(cols_by_table[tname].keys())

        cur.execute(
            """
            SELECT data_type
            FROM information_schema.parameters
            WHERE specific_schema = 'public'
              AND specific_name LIKE 'seed_or_reset_demo_session%'
              AND parameter_mode = 'IN'
            ORDER BY ordinal_position
            LIMIT 1
            """
        )
        seed_param_rows = cur.fetchall()
        seed_param_is_uuid = (
            str(seed_param_rows[0].get("data_type") or "").lower() == "uuid"
            if seed_param_rows
            else session_key_is_uuid
        )

        meta = _SchemaMeta(
            session_key_col=session_key_col,
            session_key_is_uuid=session_key_is_uuid,
            seed_param_is_uuid=seed_param_is_uuid,
            has_state_json="state_json" in demo_cols,
            has_last_agent_run_at="last_agent_run_at" in demo_cols or not demo_cols,
            child_tables=child_tables,
        )
        if cols_by_table:
            self._schema_meta = meta
        return meta

    @staticmethod
    def _coerce_param(session_id: str, is_uuid: bool) -> str | uuid.UUID:
        if not is_uuid:
            return session_id
        try:
            return uuid.UUID(session_id)
        except ValueError as exc:
            raise InvalidSessionIdError("Format session_id tidak valid (harus UUID).") from exc

    def _assemble_state(
        self,
        cur: Any,
        meta: _SchemaMeta,
        session_row: dict[str, Any] | None,
        param: str | uuid.UUID,
    ) -> dict[str, Any]:
        row = dict(session_row or {})
        state_json = row.get("state_json")
        if isinstance(state_json, str):
            state_json = json.loads(state_json)

        if meta.has_state_json and isinstance(state_json, dict):
            assembled = copy.deepcopy(state_json)
        else:
            assembled = {
                "baseline_clock": row.get("baseline_clock"),
                "baseline_clock_min": row.get("baseline_clock_min"),
                "horizon_minutes": row.get("horizon_minutes"),
            }
            for table_name in ALLOWED_CHILD_TABLES:
                cols = meta.child_tables.get(table_name)
                if not cols:
                    assembled[table_name] = []
                    continue
                fk_col = (
                    "session_id"
                    if "session_id" in cols
                    else ("demo_session_id" if "demo_session_id" in cols else None)
                )
                order_clause = TABLE_ORDER_CLAUSE[table_name] if "code" in cols else ""
                order_sql = f" ORDER BY {order_clause}" if order_clause else ""
                if fk_col:
                    cur.execute(
                        f"SELECT * FROM {table_name} WHERE {fk_col} = %s{order_sql}",
                        (param,),
                    )
                else:
                    cur.execute(f"SELECT * FROM {table_name}{order_sql}")
                assembled[table_name] = [dict(item) for item in cur.fetchall()]

        if "last_agent_run_at" in row:
            assembled["last_agent_run_at"] = row["last_agent_run_at"]
        if "db_now" in row:
            assembled["_current_time"] = row["db_now"]
        return assembled

    def ping(self) -> int:
        try:
            with self._connection_factory() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1 AS ok")
                    row = cur.fetchone()
        except DatabaseError:
            raise
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Kueri SELECT 1 ke Supabase gagal.") from exc

        if not row or int(row.get("ok", 0)) != 1:
            raise DatabaseUnavailableError("Respons health check database tidak valid.")
        return 1

    def get_or_create_dashboard(self, session_id: str) -> tuple[dict[str, Any], bool]:
        try:
            with self._connection_factory() as conn:
                with conn.cursor() as cur:
                    meta = self._inspect_schema(cur)
                    param = self._coerce_param(session_id, meta.session_key_is_uuid)
                    cur.execute(
                        f"SELECT *, NOW() AS db_now FROM demo_sessions WHERE {meta.session_key_col} = %s LIMIT 1",
                        (param,),
                    )
                    row = cur.fetchone()
                    seed_param = self._coerce_param(session_id, meta.seed_param_is_uuid)
                    seeded = False
                    if row is None:
                        cur.execute("SELECT seed_or_reset_demo_session(%s)", (seed_param,))
                        seeded = True
                        cur.execute(
                            f"SELECT *, NOW() AS db_now FROM demo_sessions WHERE {meta.session_key_col} = %s LIMIT 1",
                            (param,),
                        )
                        row = cur.fetchone()
                    if row is None:
                        raise DatabaseUnavailableError(
                            "Sesi demo belum tersedia di demo_sessions setelah seed_or_reset_demo_session."
                        )
                    state = self._assemble_state(cur, meta, row, param)
                conn.commit()
            return state, seeded
        except (DatabaseError, InvalidSessionIdError):
            raise
        except psycopg.errors.DataError as exc:
            raise InvalidSessionIdError("Format session_id ditolak oleh database.") from exc
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Gagal memuat data dashboard sesi dari Supabase.") from exc

    def reset_session(self, session_id: str) -> dict[str, Any]:
        try:
            with self._connection_factory() as conn:
                with conn.cursor() as cur:
                    meta = self._inspect_schema(cur)
                    param = self._coerce_param(session_id, meta.session_key_is_uuid)
                    seed_param = self._coerce_param(session_id, meta.seed_param_is_uuid)
                    cur.execute("SELECT seed_or_reset_demo_session(%s)", (seed_param,))
                    cur.execute(
                        f"SELECT *, NOW() AS db_now FROM demo_sessions WHERE {meta.session_key_col} = %s LIMIT 1",
                        (param,),
                    )
                    row = cur.fetchone()
                    if row is None:
                        raise DatabaseUnavailableError(
                            "Sesi demo tidak ditemukan di demo_sessions setelah reset."
                        )
                    state = self._assemble_state(cur, meta, row, param)
                conn.commit()
            return state
        except (DatabaseError, InvalidSessionIdError):
            raise
        except psycopg.errors.DataError as exc:
            raise InvalidSessionIdError("Format session_id ditolak oleh database.") from exc
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Gagal mereset sesi demo pada Supabase.") from exc

    def patch_workspace(self, session_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        try:
            with self._connection_factory() as conn:
                try:
                    with conn.cursor() as cur:
                        meta = self._inspect_schema(cur)
                        param = self._coerce_param(session_id, meta.session_key_is_uuid)
                        cur.execute(
                            f"SELECT *, NOW() AS db_now FROM demo_sessions WHERE {meta.session_key_col} = %s LIMIT 1",
                            (param,),
                        )
                        row = cur.fetchone()
                        if row is None:
                            seed_param = self._coerce_param(session_id, meta.seed_param_is_uuid)
                            cur.execute("SELECT seed_or_reset_demo_session(%s)", (seed_param,))
                            cur.execute(
                                f"SELECT *, NOW() AS db_now FROM demo_sessions WHERE {meta.session_key_col} = %s LIMIT 1",
                                (param,),
                            )
                            row = cur.fetchone()
                        if row is None:
                            raise DatabaseUnavailableError("Sesi demo tidak ditemukan saat memperbarui workspace.")

                        current_state = self._assemble_state(cur, meta, row, param)
                        updated_state = _apply_workspace_patch(current_state, patch)

                        if meta.has_state_json:
                            payload_json = {
                                k: v
                                for k, v in updated_state.items()
                                if k not in {"last_agent_run_at", "_current_time"}
                            }
                            cur.execute(
                                f"UPDATE demo_sessions SET state_json = %s WHERE {meta.session_key_col} = %s",
                                (json.dumps(payload_json, ensure_ascii=False, default=str), param),
                            )

                        if "machines" in meta.child_tables and "session_id" in meta.child_tables["machines"]:
                            for machine in updated_state.get("machines") or []:
                                cur.execute(
                                    "UPDATE machines SET status = %s, down_from = %s, down_until = %s "
                                    "WHERE session_id = %s AND code = %s",
                                    (
                                        machine.get("status", "ACTIVE"),
                                        machine.get("down_from"),
                                        machine.get("down_until"),
                                        param,
                                        machine["code"],
                                    ),
                                )
                        if "materials" in meta.child_tables and "session_id" in meta.child_tables["materials"]:
                            for mat in updated_state.get("materials") or []:
                                cur.execute(
                                    "UPDATE materials SET stock_qty = %s WHERE session_id = %s AND code = %s",
                                    (mat.get("stock_qty", 0), param, mat["code"]),
                                )
                        if "orders" in meta.child_tables and "session_id" in meta.child_tables["orders"]:
                            delete_codes = [str(c) for c in (patch.get("delete_order_codes") or [])]
                            for del_code in delete_codes:
                                cur.execute(
                                    "DELETE FROM orders WHERE session_id = %s AND code = %s",
                                    (param, del_code),
                                )
                            cur.execute("SELECT code FROM orders WHERE session_id = %s", (param,))
                            existing_codes = {str(r["code"]) for r in cur.fetchall()}
                            for order in updated_state.get("orders") or []:
                                if order["code"] in existing_codes:
                                    cur.execute(
                                        "UPDATE orders SET machine_code = %s, scheduled_start = %s, scheduled_end = %s, "
                                        "sla_deadline_minute = %s, qty = %s, duration_minutes = %s, is_locked = %s "
                                        "WHERE session_id = %s AND code = %s",
                                        (
                                            order.get("machine_code"),
                                            order.get("scheduled_start"),
                                            order.get("scheduled_end"),
                                            order.get("sla_deadline_minute"),
                                            order.get("qty"),
                                            order.get("duration_minutes"),
                                            bool(order.get("is_locked", False)),
                                            param,
                                            order["code"],
                                        ),
                                    )
                                else:
                                    cur.execute(
                                        "INSERT INTO orders (session_id, code, channel, product_code, qty, machine_code, "
                                        "duration_minutes, sla_deadline_minute, value_idr, estimated_margin_idr, "
                                        "margin_floor_idr, scheduled_start, scheduled_end, status, is_rush, is_locked) "
                                        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                                        (
                                            param,
                                            order["code"],
                                            order.get("channel"),
                                            order.get("product_code"),
                                            order.get("qty"),
                                            order.get("machine_code"),
                                            order.get("duration_minutes"),
                                            order.get("sla_deadline_minute"),
                                            order.get("value_idr", 0),
                                            order.get("estimated_margin_idr", 0),
                                            order.get("margin_floor_idr", 0),
                                            order.get("scheduled_start"),
                                            order.get("scheduled_end"),
                                            order.get("status", "ON_TRACK"),
                                            bool(order.get("is_rush", False)),
                                            bool(order.get("is_locked", False)),
                                        ),
                                    )
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
            return updated_state
        except (DatabaseError, InvalidSessionIdError, WorkspacePatchError):
            raise
        except psycopg.errors.DataError as exc:
            raise InvalidSessionIdError("Format session_id ditolak oleh database.") from exc
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Gagal memperbarui workspace pada Supabase.") from exc

    def get_last_agent_run_at(self, session_id: str) -> tuple[datetime | None, datetime]:
        try:
            with self._connection_factory() as conn:
                with conn.cursor() as cur:
                    meta = self._inspect_schema(cur)
                    param = self._coerce_param(session_id, meta.session_key_is_uuid)
                    cur.execute(
                        f"SELECT last_agent_run_at, NOW() AS db_now FROM demo_sessions WHERE {meta.session_key_col} = %s LIMIT 1",
                        (param,),
                    )
                    row = cur.fetchone()
                    if row is None:
                        cur.execute("SELECT NOW() AS db_now")
                        now_row = cur.fetchone()
                        db_now = (now_row or {}).get("db_now") or datetime.now(timezone.utc)
                        return None, db_now
                    return row.get("last_agent_run_at"), row.get("db_now") or datetime.now(timezone.utc)
        except (DatabaseError, InvalidSessionIdError):
            raise
        except psycopg.errors.DataError as exc:
            raise InvalidSessionIdError("Format session_id ditolak oleh database.") from exc
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Gagal memeriksa status cooldown sesi di Supabase.") from exc

    def mark_agent_run_started(
        self,
        session_id: str,
        cooldown_seconds: int,
    ) -> tuple[bool, datetime | None, datetime]:
        try:
            with self._connection_factory() as conn:
                with conn.cursor() as cur:
                    meta = self._inspect_schema(cur)
                    param = self._coerce_param(session_id, meta.session_key_is_uuid)
                    cur.execute(
                        f"SELECT 1 FROM demo_sessions WHERE {meta.session_key_col} = %s LIMIT 1",
                        (param,),
                    )
                    if cur.fetchone() is None:
                        seed_param = self._coerce_param(session_id, meta.seed_param_is_uuid)
                        cur.execute("SELECT seed_or_reset_demo_session(%s)", (seed_param,))

                    cur.execute(
                        f"""
                        UPDATE demo_sessions
                        SET last_agent_run_at = NOW()
                        WHERE {meta.session_key_col} = %s
                          AND (
                              last_agent_run_at IS NULL
                              OR last_agent_run_at <= NOW() - (%s * INTERVAL '1 second')
                          )
                        RETURNING last_agent_run_at, NOW() AS db_now
                        """,
                        (param, cooldown_seconds),
                    )
                    updated = cur.fetchone()
                    if updated is not None:
                        conn.commit()
                        now_val = updated.get("db_now") or datetime.now(timezone.utc)
                        return True, updated.get("last_agent_run_at"), now_val

                    cur.execute(
                        f"SELECT last_agent_run_at, NOW() AS db_now FROM demo_sessions WHERE {meta.session_key_col} = %s LIMIT 1",
                        (param,),
                    )
                    row = cur.fetchone() or {}
                conn.commit()
            return False, row.get("last_agent_run_at"), row.get("db_now") or datetime.now(timezone.utc)
        except (DatabaseError, InvalidSessionIdError):
            raise
        except psycopg.errors.DataError as exc:
            raise InvalidSessionIdError("Format session_id ditolak oleh database.") from exc
        except psycopg.Error as exc:
            raise DatabaseUnavailableError("Gagal memperbarui timestamp cooldown agen.") from exc


class InMemorySessionRepository:
    """Repositori in-memory untuk unit test lokal tanpa ketergantungan Supabase/network."""

    def __init__(
        self,
        seed_template: dict[str, Any] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if seed_template is None:
            if DEFAULT_SEED_PATH.exists():
                seed_template = json.loads(DEFAULT_SEED_PATH.read_text(encoding="utf-8"))
            else:
                seed_template = load_default_seed()
        self._seed_template = copy.deepcopy(seed_template)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._sessions: dict[str, dict[str, Any]] = {}
        self._last_run_at: dict[str, datetime | None] = {}
        self.seed_calls: list[str] = []

    def ping(self) -> int:
        return 1

    def seed_or_reset_demo_session(self, session_id: str) -> dict[str, Any]:
        self.seed_calls.append(session_id)
        self._sessions[session_id] = copy.deepcopy(self._seed_template)
        self._last_run_at.setdefault(session_id, None)
        return self._snapshot(session_id)

    def _snapshot(self, session_id: str) -> dict[str, Any]:
        data = copy.deepcopy(self._sessions[session_id])
        data["last_agent_run_at"] = self._last_run_at.get(session_id)
        data["_current_time"] = self._clock()
        return data

    def get_or_create_dashboard(self, session_id: str) -> tuple[dict[str, Any], bool]:
        if session_id not in self._sessions:
            return self.seed_or_reset_demo_session(session_id), True
        return self._snapshot(session_id), False

    def reset_session(self, session_id: str) -> dict[str, Any]:
        return self.seed_or_reset_demo_session(session_id)

    def patch_workspace(self, session_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        if session_id not in self._sessions:
            self.seed_or_reset_demo_session(session_id)
        updated = _apply_workspace_patch(self._sessions[session_id], patch)
        self._sessions[session_id] = updated
        return self._snapshot(session_id)

    def get_session_state(self, session_id: str) -> dict[str, Any]:
        """Akses internal test untuk memodifikasi state sesi tertentu."""
        if session_id not in self._sessions:
            self.seed_or_reset_demo_session(session_id)
        return self._sessions[session_id]

    def set_last_agent_run_at(self, session_id: str, timestamp: datetime | None) -> None:
        if session_id not in self._sessions:
            self.seed_or_reset_demo_session(session_id)
        self._last_run_at[session_id] = timestamp

    def get_last_agent_run_at(self, session_id: str) -> tuple[datetime | None, datetime]:
        return self._last_run_at.get(session_id), self._clock()

    def mark_agent_run_started(
        self,
        session_id: str,
        cooldown_seconds: int,
    ) -> tuple[bool, datetime | None, datetime]:
        if session_id not in self._sessions:
            self.seed_or_reset_demo_session(session_id)
        now = self._clock()
        prev = self._last_run_at.get(session_id)
        if prev is not None:
            prev_utc = prev if prev.tzinfo is not None else prev.replace(tzinfo=timezone.utc)
            now_utc = now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
            if (now_utc - prev_utc).total_seconds() < cooldown_seconds:
                return False, prev, now
        self._last_run_at[session_id] = now
        return True, now, now
