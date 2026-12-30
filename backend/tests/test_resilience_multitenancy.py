"""Pengujian ketahanan v2.1: /health cron, isolasi multi-sesi, Langkah 0, fallback DEEPSEEK, & SAFE_MODE."""

from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.db import InMemorySessionRepository, SupabaseSessionRepository
from app.dependencies import (
    _default_agent_runner,
    get_agent_runner,
    get_hitl_store,
    get_run_store,
    get_session_repository,
)
from app.main import create_app
from app.services.agent_runner import DeterministicAgentRunner
from app.services.hitl_store import InMemoryHitlStore
from app.services.llm_adapter import LLMAdapter, LLMConfig
from app.services.run_store import InMemoryRunStore

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from smoke_live import run_smoke_checks  # noqa: E402


class _FakeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 30, 8, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if ev_name and data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def _build_app(
    *,
    runner: Any = None,
    settings: Settings | None = None,
    clock: _FakeClock | None = None,
):
    clk = clock or _FakeClock()
    s_repo = InMemorySessionRepository(clock=clk)
    r_store = InMemoryRunStore()
    h_store = InMemoryHitlStore(session_repo=s_repo, run_store=r_store)
    app = create_app()
    app.dependency_overrides[get_session_repository] = lambda: s_repo
    app.dependency_overrides[get_run_store] = lambda: r_store
    app.dependency_overrides[get_hitl_store] = lambda: h_store
    if runner is not None:
        app.dependency_overrides[get_agent_runner] = lambda: runner
    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: settings
    return app, s_repo, r_store, h_store, clk


# 1. Audit /health untuk cron keep-alive & error DB sementara ---------------


def test_health_reports_active_llm_mode_and_handles_transient_db_error():
    settings_gemini = Settings(
        database_url="",
        agent_cooldown_seconds=12,
        cors_origins=["*"],
        gemini_api_key="test-gemini-key",
        gemini_model="gemini-3.5-flash-lite",
        force_safe_mode=False,
    )
    app, _s_repo, _r_store, _h_store, _clk = _build_app(settings=settings_gemini)
    with TestClient(app) as client:
        ok_resp = client.get("/health")
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["status"] == "ok"
    assert body["database"] == "connected"
    assert body["select_result"] == 1
    assert body["llm_mode"] == "GEMINI"
    assert body["active_model"] == "gemini-3.5-flash-lite"
    assert body["force_safe_mode"] is False
    assert "test-gemini-key" not in ok_resp.text

    settings_safe = Settings(
        database_url="",
        agent_cooldown_seconds=12,
        cors_origins=["*"],
        gemini_api_key="secret-gemini-key",
        force_safe_mode=True,
    )
    app_safe, *_ = _build_app(settings=settings_safe)
    with TestClient(app_safe) as client:
        safe_resp = client.get("/health")
    assert safe_resp.status_code == 200
    assert safe_resp.json()["llm_mode"] == "SAFE_MODE_FALLBACK"
    assert safe_resp.json()["force_safe_mode"] is True
    assert safe_resp.json()["active_model"] is None
    assert "secret-gemini-key" not in safe_resp.text

    # Error koneksi DB sementara -> HTTP 500 rapi, bukan crash unhandled & tanpa secret
    def _failing_conn():
        raise psycopg.OperationalError("connection to server at secret.supabase.co failed")

    real_repo = SupabaseSessionRepository(connection_factory=_failing_conn)
    app_broken = create_app()
    app_broken.dependency_overrides[get_session_repository] = lambda: real_repo
    with TestClient(app_broken, raise_server_exceptions=False) as client:
        err_resp = client.get("/health")
    assert err_resp.status_code == 500
    assert "detail" in err_resp.json()
    assert "secret.supabase.co" not in err_resp.text


# 2. Isolasi Multi-Sesi (Session A & B) + PATCH /api/workspace + Reset --------


def test_multi_session_workspace_patch_and_reset_keeps_cooldown():
    clock = _FakeClock()
    settings = Settings(database_url="", agent_cooldown_seconds=12, cors_origins=["*"])
    app, s_repo, _r_store, _h_store, _ = _build_app(settings=settings, clock=clock)
    sid_a = "11111111-1111-4111-8111-111111111111"
    sid_b = "22222222-2222-4222-8222-222222222222"

    # Set last_agent_run_at pada Session A untuk verifikasi cooldown bertahan setelah reset
    s_repo.set_last_agent_run_at(sid_a, clock())
    clock.advance(4)  # sisa cooldown = 8 detik

    with TestClient(app) as client:
        # Ubah mesin, stok bahan, lock order, tambah order, dan hapus order pada Session A
        patch_a = client.patch(
            "/api/workspace",
            headers={"X-Session-Id": sid_a},
            json={
                "machines": [{"code": "A", "status": "DOWN", "down_from": 0, "down_until": 240}],
                "materials": [{"code": "KAIN_COTTON", "stock_qty": 15}],
                "lock_orders": ["ORD-01"],
                "orders": [
                    {
                        "code": "ORD-07",
                        "product_code": "KAOS_SABLON",
                        "qty": 6,
                        "machine_code": "B",
                        "sla_deadline_minute": 680,
                        "scheduled_start": 430,
                        "scheduled_end": 476,
                    }
                ],
                "delete_order_codes": ["ORD-06"],
            },
        )
        assert patch_a.status_code == 200
        a_data = patch_a.json()
        assert a_data["machines"][0]["status"] == "DOWN"
        assert a_data["materials"][0]["stock_qty"] == 15
        assert {o["code"] for o in a_data["orders"]} == {"ORD-01", "ORD-02", "ORD-03", "ORD-04", "ORD-05", "ORD-07"}
        assert next(o for o in a_data["orders"] if o["code"] == "ORD-01")["is_locked"] is True

        # Session B harus tetap bersih sesuai seed awal
        b_data = client.get("/api/workspace", headers={"X-Session-Id": sid_b}).json()
        assert b_data["machines"][0]["status"] == "ACTIVE"
        assert b_data["materials"][0]["stock_qty"] == 40
        assert len(b_data["orders"]) == 6

        # Reset Session B -> tidak boleh memengaruhi Session A
        reset_b = client.post("/api/workspace/reset", headers={"X-Session-Id": sid_b})
        assert reset_b.status_code == 200
        a_still_modified = client.get("/api/workspace", headers={"X-Session-Id": sid_a}).json()
        assert a_still_modified["machines"][0]["status"] == "DOWN"
        assert a_still_modified["materials"][0]["stock_qty"] == 15

        # Reset Session A -> kembali ke seed awal, namun last_agent_run_at (cooldown) TETAP ADA
        reset_a = client.post("/api/workspace/reset", headers={"X-Session-Id": sid_a})
        assert reset_a.status_code == 200
        reset_a_data = reset_a.json()
        assert reset_a_data["machines"][0]["status"] == "ACTIVE"
        assert reset_a_data["materials"][0]["stock_qty"] == 40
        assert len(reset_a_data["orders"]) == 6
        assert reset_a_data["retry_after_seconds"] == 8
        assert reset_a_data["last_agent_run_at"] is not None

        # Verifikasi cooldown tetap memblokir /runs/start Session A pasca-reset
        blocked = client.post(
            "/runs/start",
            headers={"X-Session-Id": sid_a},
            json={"trigger_type": "RISK_AUDIT", "trigger_payload": {"is_preset": True}},
        )
        assert blocked.status_code == 429
        assert blocked.json()["retry_after_seconds"] == 8


def test_supabase_repository_patch_workspace_transaction_and_rollback():
    tracker = {"committed": 0, "rolled_back": 0}
    queries: list[str] = []

    class _MockCursor:
        def __init__(self, fail_update: bool) -> None:
            self._fail = fail_update
            self._one: Any = None
            self._all: list[Any] = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params: Any = None) -> None:
            norm = " ".join(sql.split())
            queries.append(norm)
            if "information_schema.columns" in norm:
                self._all = [
                    {"table_name": "demo_sessions", "column_name": "session_id", "data_type": "text"},
                    {"table_name": "demo_sessions", "column_name": "state_json", "data_type": "jsonb"},
                    {"table_name": "demo_sessions", "column_name": "last_agent_run_at", "data_type": "timestamptz"},
                ]
            elif "information_schema.parameters" in norm:
                self._all = [{"data_type": "text"}]
            elif "FROM demo_sessions WHERE session_id = %s" in norm:
                self._one = {
                    "session_id": params[0],
                    "state_json": {
                        "baseline_clock": "08:00",
                        "machines": [{"code": "A", "status": "ACTIVE"}],
                        "materials": [{"code": "KAIN_COTTON", "stock_qty": 40}],
                        "orders": [],
                        "sub_vendors": [],
                    },
                    "last_agent_run_at": None,
                }
            elif norm.startswith("UPDATE demo_sessions SET state_json = %s") and self._fail:
                raise psycopg.OperationalError("Simulated DB error on patch")

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._all

    class _MockConn:
        def __init__(self, fail_update: bool) -> None:
            self._fail = fail_update

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return _MockCursor(self._fail)

        def commit(self):
            tracker["committed"] += 1

        def rollback(self):
            tracker["rolled_back"] += 1

    repo_ok = SupabaseSessionRepository(connection_factory=lambda: _MockConn(False))
    updated = repo_ok.patch_workspace("sess-pg", {"materials": [{"code": "KAIN_COTTON", "stock_qty": 22}]})
    assert updated["materials"][0]["stock_qty"] == 22
    assert tracker["committed"] == 1

    repo_fail = SupabaseSessionRepository(connection_factory=lambda: _MockConn(True))
    with pytest.raises(Exception):
        repo_fail.patch_workspace("sess-pg", {"materials": [{"code": "KAIN_COTTON", "stock_qty": 10}]})
    assert tracker["rolled_back"] == 1


# 3. Jalur Preset Langkah 0 (3 pemicu, 0 panggilan LLM, 0 HTTP 500) -----------


@pytest.mark.parametrize(
    ("trigger_type", "trigger_payload", "prompt", "expected_min_opts"),
    [
        ("RISK_AUDIT", {"is_preset": True}, "Cek risiko antrean hari ini", 1),
        ("MACHINE_DOWN", {"is_preset": True}, "Mesin A mati 4 jam", 3),
        ("RUSH_ORDER", {"is_preset": True}, "Ada order kilat 10 kaos deadline 4 jam", 3),
    ],
)
def test_all_three_presets_use_step_zero_with_zero_llm_calls(
    trigger_type: str,
    trigger_payload: dict[str, Any],
    prompt: str,
    expected_min_opts: int,
):
    llm_http_calls: list[str] = []

    def forbid_http(request: httpx.Request) -> httpx.Response:
        llm_http_calls.append(str(request.url))
        raise AssertionError(f"Jalur preset Langkah 0 tidak boleh memanggil LLM: {request.url}")

    adapter = LLMAdapter(
        config=LLMConfig(
            gemini_api_key="real-looking-key",
            llm_api_key="real-looking-deepseek",
            force_safe_mode=False,
        ),
        transport=httpx.MockTransport(forbid_http),
    )
    runner = DeterministicAgentRunner(llm_adapter=adapter)
    app, _s_repo, r_store, _h_store, _ = _build_app(runner=runner)

    with TestClient(app) as client:
        resp = client.post(
            "/runs/start",
            headers={"X-Session-Id": f"sess-preset-{trigger_type}"},
            json={
                "trigger_type": trigger_type,
                "trigger_payload": trigger_payload,
                "natural_language_prompt": prompt,
            },
        )
    assert resp.status_code == 200
    assert llm_http_calls == []
    events = _parse_sse(resp.text)
    hitl = next(p for n, p in events if n == "hitl_ready")
    gen_step = next(p for n, p in events if n == "step_log" and p["tool_name"] == "generate_recovery_options")
    assert gen_step["fallback_reason"] == "preset_deterministic"
    assert len(hitl["proposals"]) >= expected_min_opts
    for opt in hitl["proposals"]:
        assert str(uuid.UUID(opt["simulation_id"])) == opt["simulation_id"]
        assert opt["simulation_id"] in r_store.simulations


# 4. Fallback DEEPSEEK saat Gemini gagal (429 / 503 / timeout / key salah) ----


@pytest.mark.parametrize(
    ("gemini_mode", "expected_gemini_calls", "expected_reason"),
    [
        ("429", 2, "gemini:http_429_rate_limit"),
        ("503", 2, "gemini:http_503"),
        ("timeout", 1, "gemini:timeout_5s"),
        ("bad_key_401", 1, "gemini:http_401"),
    ],
)
def test_gemini_failures_retry_max_once_and_fallback_to_deepseek_without_500(
    gemini_mode: str,
    expected_gemini_calls: int,
    expected_reason: str,
):
    gemini_calls = 0
    deepseek_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls, deepseek_calls
        url = str(request.url)
        if "generativelanguage.googleapis.com" in url:
            gemini_calls += 1
            if gemini_mode == "429":
                return httpx.Response(429, headers={"Retry-After": "0"})
            if gemini_mode == "503":
                return httpx.Response(503)
            if gemini_mode == "timeout":
                raise httpx.ReadTimeout("Gemini timeout 5s", request=request)
            return httpx.Response(401, json={"error": {"message": "API key not valid"}})

        deepseek_calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "incident_type": "MACHINE_DOWN",
                                    "affected_machine": "A",
                                    "downtime_minutes": 240,
                                    "rush_order": False,
                                    "locked_orders": [],
                                    "forbid_subvendor": False,
                                }
                            )
                        }
                    }
                ]
            },
        )

    adapter = LLMAdapter(
        config=LLMConfig(
            gemini_api_key="invalid-or-rate-limited-key",
            gemini_model="gemini-3.5-flash-lite",
            gemini_timeout_seconds=5.0,
            llm_base_url="https://api.modeluxai.com/v1",
            llm_api_key="valid-deepseek-key",
            llm_model="deepseek-v4.1-flash",
            llm_timeout_seconds=12.0,
            force_safe_mode=False,
        ),
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _s: None,
    )
    runner = DeterministicAgentRunner(llm_adapter=adapter)
    app, _s_repo, r_store, _h_store, _ = _build_app(runner=runner)

    with TestClient(app) as client:
        resp = client.post(
            "/runs/start",
            headers={"X-Session-Id": f"sess-fallback-{gemini_mode}"},
            json={
                "trigger_type": "MACHINE_DOWN",
                "natural_language_prompt": "Mesin A mati 4 jam, cari opsi terbaik",
            },
        )
    assert resp.status_code == 200
    assert gemini_calls == expected_gemini_calls
    assert deepseek_calls == 1

    events = _parse_sse(resp.text)
    hitl = next(p for n, p in events if n == "hitl_ready")
    gen_step = next(p for n, p in events if n == "step_log" and p["tool_name"] == "generate_recovery_options")
    assert hitl["execution_mode"] == "DEEPSEEK"
    assert hitl["engine"] == "deepseek-v4.1-flash"
    assert gen_step["fallback_reason"] == expected_reason
    assert len(hitl["proposals"]) == 3
    assert r_store.agent_runs[hitl["run_id"]]["status"] == "AWAITING_APPROVAL"


# 5. FORCE_SAFE_MODE=true & Total Fallback (0 HTTP 500, 2-3 opsi + tool_logs)


def test_total_provider_failure_and_force_safe_mode_produce_options_without_500(monkeypatch):
    # A. Lapis 1 & Lapis 2 sama-sama gagal -> SAFE_MODE_FALLBACK + 3 opsi + tool_logs lengkap
    def all_fail_handler(request: httpx.Request) -> httpx.Response:
        if "generativelanguage.googleapis.com" in str(request.url):
            return httpx.Response(503)
        raise httpx.ReadTimeout("DeepSeek timeout 12s", request=request)

    adapter = LLMAdapter(
        config=LLMConfig(
            gemini_api_key="key-1",
            llm_api_key="key-2",
            force_safe_mode=False,
        ),
        transport=httpx.MockTransport(all_fail_handler),
        sleep_fn=lambda _s: None,
    )
    app_fail, _s_repo, r_store, _h_store, _ = _build_app(runner=DeterministicAgentRunner(llm_adapter=adapter))
    with TestClient(app_fail) as client:
        resp_fail = client.post(
            "/runs/start",
            headers={"X-Session-Id": "sess-total-fallback"},
            json={
                "trigger_type": "MACHINE_DOWN",
                "natural_language_prompt": "Mesin A mati 4 jam",
            },
        )
    assert resp_fail.status_code == 200
    events_fail = _parse_sse(resp_fail.text)
    hitl_fail = next(p for n, p in events_fail if n == "hitl_ready")
    assert hitl_fail["execution_mode"] == "SAFE_MODE_FALLBACK"
    assert 2 <= len(hitl_fail["proposals"]) <= 3
    assert len(r_store.agent_tool_logs[hitl_fail["run_id"]]) >= 3
    assert "gemini:http_503" in (
        next(p for n, p in events_fail if n == "step_log" and p["tool_name"] == "generate_recovery_options")[
            "fallback_reason"
        ]
    )

    # B. FORCE_SAFE_MODE=true via env -> lewati LLM sepenuhnya, 0 HTTP 500
    monkeypatch.setenv("FORCE_SAFE_MODE", "true")
    get_settings.cache_clear()
    _default_agent_runner.cache_clear()
    try:
        app_forced, _s_repo2, r_store2, _h_store2, _ = _build_app()
        with TestClient(app_forced) as client:
            resp_forced = client.post(
                "/runs/start",
                headers={"X-Session-Id": "sess-force-safe"},
                json={
                    "trigger_type": "MACHINE_DOWN",
                    "natural_language_prompt": "Mesin A rusak 4 jam",
                },
            )
        assert resp_forced.status_code == 200
        events_forced = _parse_sse(resp_forced.text)
        hitl_forced = next(p for n, p in events_forced if n == "hitl_ready")
        assert hitl_forced["execution_mode"] == "SAFE_MODE_FALLBACK"
        assert 2 <= len(hitl_forced["proposals"]) <= 3
        assert len(r_store2.agent_tool_logs[hitl_forced["run_id"]]) >= 3
    finally:
        get_settings.cache_clear()
        _default_agent_runner.cache_clear()


# 6. Verifikasi smoke_live.py script terhadap FastAPI app ---------------------


def test_smoke_live_script_passes_against_app(monkeypatch):
    monkeypatch.setenv("FORCE_SAFE_MODE", "true")
    get_settings.cache_clear()
    _default_agent_runner.cache_clear()
    try:
        app, *_ = _build_app()
        with TestClient(app) as client:
            summary = run_smoke_checks(client)
        assert summary["health"]["database"] == "connected"
        assert summary["preset_execution_mode"] == "SAFE_MODE_FALLBACK"
        assert summary["preset_proposals_count"] == 3
    finally:
        get_settings.cache_clear()
        _default_agent_runner.cache_clear()
