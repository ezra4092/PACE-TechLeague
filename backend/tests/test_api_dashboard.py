"""Unit & API integration tests untuk koneksi Supabase, /health, /dashboard, /demo/reset, cooldown, & /docs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import Depends
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.db import (
    DatabaseConfigError,
    DatabaseUnavailableError,
    InMemorySessionRepository,
    SupabaseSessionRepository,
)
from app.dependencies import (
    acquire_agent_cooldown_slot,
    compute_cooldown_remaining,
    get_session_repository,
    require_agent_cooldown,
)
from app.main import create_app


class _FakeClock:
    def __init__(self, initial: datetime | None = None) -> None:
        self.now = initial or datetime(2026, 12, 25, 8, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def _make_test_app(
    repo: Any,
    *,
    cooldown_seconds: int = 12,
    mount_cooldown_routes: bool = False,
):
    app = create_app()
    test_settings = Settings(
        database_url="",
        agent_cooldown_seconds=cooldown_seconds,
        cors_origins=["http://localhost:3000"],
    )
    app.dependency_overrides[get_session_repository] = lambda: repo
    app.dependency_overrides[get_settings] = lambda: test_settings

    if mount_cooldown_routes:

        @app.post("/test-agent/check", dependencies=[Depends(require_agent_cooldown)])
        def _test_check_cooldown():
            return {"allowed": True}

        @app.post("/test-agent/run")
        def _test_acquire_cooldown(session_id: str = Depends(acquire_agent_cooldown_slot)):
            return {"allowed": True, "session_id": session_id}

    return app


# 1. GET /health & error handling 500 -----------------------------------------


def test_health_endpoint_ok():
    repo = InMemorySessionRepository()
    app = _make_test_app(repo)
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database"] == "connected"
    assert body["select_result"] == 1
    assert isinstance(body["db_latency_ms"], int)
    assert body["db_latency_ms"] >= 0
    assert body["llm_mode"] in {"GEMINI", "DEEPSEEK", "SAFE_MODE_FALLBACK"}
    assert body["force_safe_mode"] is False


def test_health_endpoint_returns_500_without_leaking_secrets():
    class _BrokenRepo(InMemorySessionRepository):
        def ping(self) -> int:
            raise DatabaseUnavailableError("Gagal terhubung ke database PostgreSQL Supabase.")

    app = _make_test_app(_BrokenRepo())
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/health")
    assert resp.status_code == 500
    assert "detail" in resp.json()
    assert "postgresql://" not in resp.text.lower()


def test_health_endpoint_unexpected_error_returns_clean_500():
    class _CrashRepo(InMemorySessionRepository):
        def ping(self) -> int:
            raise RuntimeError("postgresql://user:secret@host/db crash")

    app = _make_test_app(_CrashRepo())
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/health")
    assert resp.status_code == 500
    assert resp.json() == {"detail": "Terjadi kesalahan internal pada server."}
    assert "secret" not in resp.text


def test_health_endpoint_missing_database_url_returns_500():
    class _MissingConfigRepo(InMemorySessionRepository):
        def ping(self) -> int:
            raise DatabaseConfigError("DATABASE_URL belum dikonfigurasi pada backend/.env atau environment.")

    app = _make_test_app(_MissingConfigRepo())
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/health")
    assert resp.status_code == 500
    assert "DATABASE_URL" in resp.json()["detail"]


# 2. GET /dashboard & deterministic status calculation ------------------------


def test_dashboard_auto_seeds_on_first_visit_and_computes_statuses():
    repo = InMemorySessionRepository()
    app = _make_test_app(repo)
    session_id = "11111111-1111-4111-8111-111111111111"

    with TestClient(app) as client:
        first = client.get("/dashboard", headers={"X-Session-Id": session_id})
        second = client.get("/dashboard", params={"session_id": session_id})

    assert first.status_code == 200
    body = first.json()
    assert body["session_id"] == session_id
    assert body["seeded"] is True
    assert body["baseline_clock"] == "08:00"
    assert len(body["machines"]) == 2
    assert len(body["orders"]) == 6
    assert len(body["materials"]) == 3
    assert len(body["sub_vendors"]) == 1
    assert repo.seed_calls == [session_id]

    statuses = {order["code"]: order["status"] for order in body["orders"]}
    # ORD-03 memiliki slack 4 menit (480 - 476) -> AT_RISK; 5 order lain -> ON_TRACK
    assert statuses["ORD-03"] == "AT_RISK"
    assert statuses["ORD-01"] == "ON_TRACK"
    assert body["kpi"]["on_track_count"] == 5
    assert body["kpi"]["at_risk_count"] == 1
    assert body["kpi"]["late_count"] == 0
    assert body["kpi"]["low_stock_materials_count"] == 1

    # Pemanggilan kedua tidak melakukan auto-seed ulang.
    assert second.status_code == 200
    assert second.json()["seeded"] is False
    assert repo.seed_calls == [session_id]


def test_dashboard_detects_late_overlap_machine_down_and_material_shortage():
    repo = InMemorySessionRepository()
    sid = "sess-risk"
    state = repo.get_session_state(sid)
    # ORD-01 melewati SLA -> LATE
    state["orders"][0]["scheduled_end"] = 350
    # ORD-02 bentrok dengan ORD-01 -> AT_RISK (SCHEDULE_OVERLAP)
    state["orders"][1]["scheduled_start"] = 200
    # Mesin B DOWN pada slot ORD-04 -> AT_RISK (MACHINE_DOWN:B)
    state["machines"][1]["status"] = "DOWN"
    state["machines"][1]["down_from"] = 0
    state["machines"][1]["down_until"] = 180
    # Stok KAIN_COTTON tidak cukup -> material SHORTAGE & order terdampak AT_RISK
    state["materials"][0]["stock_qty"] = 5

    app = _make_test_app(repo)
    with TestClient(app) as client:
        resp = client.get("/dashboard", headers={"X-Session-Id": sid})

    assert resp.status_code == 200
    data = resp.json()
    by_code = {order["code"]: order for order in data["orders"]}
    assert by_code["ORD-01"]["status"] == "LATE"
    assert "SLA_EXCEEDED" in by_code["ORD-01"]["risk_reasons"]
    assert by_code["ORD-02"]["status"] == "AT_RISK"
    assert "SCHEDULE_OVERLAP" in by_code["ORD-02"]["risk_reasons"]
    assert by_code["ORD-04"]["status"] == "AT_RISK"
    assert "MACHINE_DOWN:B" in by_code["ORD-04"]["risk_reasons"]
    assert data["materials"][0]["status"] == "SHORTAGE"
    assert data["kpi"]["late_count"] == 1


def test_dashboard_session_validation_returns_400():
    repo = InMemorySessionRepository()
    app = _make_test_app(repo)
    with TestClient(app) as client:
        missing = client.get("/dashboard")
        mismatch = client.get(
            "/dashboard",
            headers={"X-Session-Id": "sess-a"},
            params={"session_id": "sess-b"},
        )
        invalid_ws = client.get("/dashboard", headers={"X-Session-Id": "bad session"})

    assert missing.status_code == 400
    assert mismatch.status_code == 400
    assert invalid_ws.status_code == 400


# 3. POST /demo/reset & isolasi antar sesi -----------------------------------


def test_demo_reset_restores_only_target_session_and_keeps_other_sessions():
    clock = _FakeClock()
    repo = InMemorySessionRepository(clock=clock)
    sid_a = "sess-alpha"
    sid_b = "sess-beta"

    repo.get_session_state(sid_a)["machines"][0]["status"] = "DOWN"
    repo.get_session_state(sid_a)["orders"][0]["scheduled_end"] = 399
    repo.set_last_agent_run_at(sid_a, clock())

    repo.get_session_state(sid_b)["machines"][1]["status"] = "DOWN"

    app = _make_test_app(repo, cooldown_seconds=12)
    with TestClient(app) as client:
        reset_resp = client.post("/demo/reset", headers={"X-Session-Id": sid_a})
        other_resp = client.get("/dashboard", headers={"X-Session-Id": sid_b})
        bad_body = client.post("/demo/reset", json={"unexpected": True})

    assert reset_resp.status_code == 200
    reset_data = reset_resp.json()
    assert reset_data["session_id"] == sid_a
    assert reset_data["seeded"] is True
    assert reset_data["machines"][0]["status"] == "ACTIVE"
    assert reset_data["orders"][0]["scheduled_end"] == 154
    assert reset_data["kpi"]["late_count"] == 0
    # Cooldown tetap dipertahankan setelah reset demo (PRD §2.2 & §3.4).
    assert reset_data["retry_after_seconds"] == 12

    # Sesi B tidak ikut ter-reset.
    assert other_resp.status_code == 200
    assert other_resp.json()["machines"][1]["status"] == "DOWN"
    # Body tidak valid ditolak dengan 422.
    assert bad_body.status_code == 422


def test_demo_reset_supports_json_body_and_query_param():
    repo = InMemorySessionRepository()
    app = _make_test_app(repo)
    with TestClient(app) as client:
        by_body = client.post("/demo/reset", json={"session_id": "sess-body"})
        by_query = client.post("/demo/reset", params={"session_id": "sess-query"})
        mismatch = client.post(
            "/demo/reset",
            headers={"X-Session-Id": "sess-1"},
            json={"session_id": "sess-2"},
        )

    assert by_body.status_code == 200
    assert by_body.json()["session_id"] == "sess-body"
    assert by_query.status_code == 200
    assert by_query.json()["session_id"] == "sess-query"
    assert mismatch.status_code == 400


# 4. Rate Limit / Cooldown ringan per session_id ------------------------------


def test_agent_cooldown_dependency_returns_429_with_retry_after_seconds():
    clock = _FakeClock()
    repo = InMemorySessionRepository(clock=clock)
    app = _make_test_app(repo, cooldown_seconds=12, mount_cooldown_routes=True)

    with TestClient(app) as client:
        # Eksekusi pertama sukses dan mencatat last_agent_run_at.
        first = client.post("/test-agent/run", headers={"X-Session-Id": "sess-1"})
        assert first.status_code == 200

        # Maju 3 detik (< 12 detik) -> diblokir dengan 429 dan sisa waktu 9 detik.
        clock.advance(3)
        blocked_acquire = client.post("/test-agent/run", headers={"X-Session-Id": "sess-1"})
        blocked_check = client.post("/test-agent/check", headers={"X-Session-Id": "sess-1"})

        # Sesi berbeda tidak terpengaruh cooldown sess-1.
        other_session = client.post("/test-agent/run", headers={"X-Session-Id": "sess-2"})

        # Lewati sisa cooldown (+9 detik -> total 12 detik) -> diizinkan kembali.
        clock.advance(9)
        after_wait = client.post("/test-agent/run", headers={"X-Session-Id": "sess-1"})

    assert blocked_acquire.status_code == 429
    assert blocked_acquire.headers["Retry-After"] == "9"
    assert blocked_acquire.json()["retry_after_seconds"] == 9
    assert blocked_acquire.json()["cooldown_seconds"] == 12

    assert blocked_check.status_code == 429
    assert blocked_check.json()["retry_after_seconds"] == 9

    assert other_session.status_code == 200
    assert after_wait.status_code == 200


def test_compute_cooldown_remaining_edge_cases():
    now = datetime(2026, 12, 25, 8, 0, 10, tzinfo=timezone.utc)
    assert compute_cooldown_remaining(None, 12, now=now) == 0
    assert compute_cooldown_remaining(now - timedelta(seconds=12), 12, now=now) == 0
    assert compute_cooldown_remaining(now - timedelta(seconds=2.2), 12, now=now) == 10
    assert compute_cooldown_remaining((now - timedelta(seconds=5)).isoformat(), 12, now=now) == 7


# 5. Swagger /docs & verifikasi SQL SupabaseSessionRepository -----------------


def test_swagger_docs_and_openapi_load_without_error():
    repo = InMemorySessionRepository()
    app = _make_test_app(repo)
    with TestClient(app) as client:
        docs = client.get("/docs")
        schema = client.get("/openapi.json")

    assert docs.status_code == 200
    assert "swagger" in docs.text.lower()
    assert schema.status_code == 200
    paths = schema.json()["paths"]
    assert "/health" in paths
    assert "/dashboard" in paths
    assert "/demo/reset" in paths


def test_supabase_repository_sql_queries_with_mock_connection():
    executed: list[tuple[str, Any]] = []
    now = datetime(2026, 12, 25, 8, 0, 0, tzinfo=timezone.utc)

    class _FakeCursor:
        def __init__(self, state_box: dict[str, Any]) -> None:
            self._box = state_box
            self._result: Any = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params: Any = None) -> None:
            normalized = " ".join(sql.split())
            executed.append((normalized, params))
            if "information_schema.columns" in normalized:
                self._result = [
                    {"table_name": "demo_sessions", "column_name": "session_id", "data_type": "text"},
                    {"table_name": "demo_sessions", "column_name": "state_json", "data_type": "jsonb"},
                    {"table_name": "demo_sessions", "column_name": "last_agent_run_at", "data_type": "timestamptz"},
                ]
            elif "information_schema.parameters" in normalized:
                self._result = [{"data_type": "text"}]
            elif normalized == "SELECT 1 AS ok":
                self._result = {"ok": 1}
            elif "FROM demo_sessions WHERE session_id = %s" in normalized:
                self._result = (
                    {
                        "session_id": params[0],
                        "state_json": {
                            "baseline_clock": "08:00",
                            "machines": [],
                            "orders": [],
                            "materials": [],
                            "sub_vendors": [],
                        },
                        "last_agent_run_at": self._box.get("last_run"),
                        "db_now": now,
                    }
                    if self._box["seeded"]
                    else None
                )
            elif "SELECT seed_or_reset_demo_session(%s)" in normalized:
                self._box["seeded"] = True
                self._result = {"seed_or_reset_demo_session": None}
            elif normalized.startswith("UPDATE demo_sessions SET last_agent_run_at = NOW()"):
                self._box["last_run"] = now
                self._result = {"last_agent_run_at": now, "db_now": now}

        def fetchone(self):
            return self._result

        def fetchall(self):
            return self._result if isinstance(self._result, list) else []

    class _FakeConn:
        def __init__(self, state_box: dict[str, Any]) -> None:
            self._box = state_box
            self.committed = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return _FakeCursor(self._box)

        def commit(self):
            self.committed = True

    box: dict[str, Any] = {"seeded": False, "last_run": None}
    repo = SupabaseSessionRepository(connection_factory=lambda: _FakeConn(box))

    assert repo.ping() == 1
    state, seeded = repo.get_or_create_dashboard("sess-pg")
    assert seeded is True
    assert state["baseline_clock"] == "08:00"
    assert any("seed_or_reset_demo_session" in sql for sql, _ in executed)

    allowed, _, _ = repo.mark_agent_run_started("sess-pg", 12)
    assert allowed is True
    assert any(sql.startswith("UPDATE demo_sessions SET last_agent_run_at = NOW()") for sql, _ in executed)


def test_supabase_repository_relational_tables_and_reset():
    executed: list[str] = []
    now = datetime(2026, 12, 25, 8, 0, 0, tzinfo=timezone.utc)

    class _FakeCursor:
        def __init__(self) -> None:
            self._result: Any = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params: Any = None) -> None:
            normalized = " ".join(sql.split())
            executed.append(normalized)
            if "information_schema.columns" in normalized:
                self._result = [
                    {"table_name": "demo_sessions", "column_name": "session_id", "data_type": "uuid"},
                    {"table_name": "demo_sessions", "column_name": "baseline_clock", "data_type": "text"},
                    {"table_name": "demo_sessions", "column_name": "last_agent_run_at", "data_type": "timestamptz"},
                    {"table_name": "machines", "column_name": "session_id", "data_type": "uuid"},
                    {"table_name": "machines", "column_name": "code", "data_type": "text"},
                    {"table_name": "orders", "column_name": "session_id", "data_type": "uuid"},
                    {"table_name": "orders", "column_name": "code", "data_type": "text"},
                    {"table_name": "materials", "column_name": "session_id", "data_type": "uuid"},
                    {"table_name": "materials", "column_name": "code", "data_type": "text"},
                    {"table_name": "sub_vendors", "column_name": "session_id", "data_type": "uuid"},
                    {"table_name": "sub_vendors", "column_name": "code", "data_type": "text"},
                ]
            elif "information_schema.parameters" in normalized:
                self._result = [{"data_type": "uuid"}]
            elif "FROM demo_sessions WHERE session_id = %s" in normalized:
                self._result = {
                    "session_id": params[0],
                    "baseline_clock": "08:00",
                    "last_agent_run_at": None,
                    "db_now": now,
                }
            elif "FROM machines WHERE session_id = %s" in normalized:
                self._result = [{"code": "A", "name": "Mesin A", "status": "ACTIVE"}]
            elif "FROM orders WHERE session_id = %s" in normalized:
                self._result = [{"code": "ORD-01", "duration_minutes": 60, "sla_deadline_minute": 300}]
            elif "FROM materials WHERE session_id = %s" in normalized:
                self._result = [{"code": "KAIN_COTTON", "stock_qty": 40, "min_stock_threshold": 10}]
            elif "FROM sub_vendors WHERE session_id = %s" in normalized:
                self._result = [{"code": "SV-01", "extra_cost_per_order_idr": 45000}]
            elif "SELECT seed_or_reset_demo_session(%s)" in normalized:
                self._result = {"seed_or_reset_demo_session": None}

        def fetchone(self):
            return self._result

        def fetchall(self):
            return self._result if isinstance(self._result, list) else []

    class _FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return _FakeCursor()

        def commit(self):
            pass

    repo = SupabaseSessionRepository(connection_factory=lambda: _FakeConn())
    sid = "11111111-1111-4111-8111-111111111111"
    reset_state = repo.reset_session(sid)

    assert reset_state["baseline_clock"] == "08:00"
    assert reset_state["machines"][0]["code"] == "A"
    assert reset_state["orders"][0]["code"] == "ORD-01"
    assert reset_state["materials"][0]["code"] == "KAIN_COTTON"
    assert reset_state["sub_vendors"][0]["code"] == "SV-01"
    assert any("SELECT seed_or_reset_demo_session(%s)" in sql for sql in executed)
