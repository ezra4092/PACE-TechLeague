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


class SessionRepository(Protocol):
    """Kontrak abstrak repositori sesi agar endpoint mudah diuji tanpa Supabase."""

    def ping(self) -> int:
        """Jalankan `SELECT 1` untuk health check."""

    def get_or_create_dashboard(self, session_id: str) -> tuple[dict[str, Any], bool]:
        """Ambil state sesi; otomatis seed jika `session_id` belum ada."""

    def reset_session(self, session_id: str) -> dict[str, Any]:
        """Reset state sesi tertentu lewat `seed_or_reset_demo_session`."""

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
            seed_template = json.loads(DEFAULT_SEED_PATH.read_text(encoding="utf-8"))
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
