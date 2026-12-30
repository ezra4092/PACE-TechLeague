"""Integration tests: FastAPI + LLMAdapter (3 lapis & FORCE_SAFE_MODE), CORS, & aset HF Spaces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from app.config import get_settings
from app.db import InMemorySessionRepository
from app.dependencies import (
    _default_agent_runner,
    get_agent_runner,
    get_hitl_store,
    get_run_store,
    get_session_repository,
)
from app.main import create_app
from app.seed_data import DEFAULT_SEED_JSON
from app.services.agent_runner import DeterministicAgentRunner
from app.services.hitl_store import InMemoryHitlStore
from app.services.llm_adapter import LLMAdapter, LLMConfig
from app.services.run_store import InMemoryRunStore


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


def test_env_v21_settings_and_cors_expose_content_disposition(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "http://localhost:3000, https://pace-demo.vercel.app/")
    monkeypatch.setenv("FORCE_SAFE_MODE", "true")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("LLM_MODEL", "deepseek-v4.1-flash")
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12")
    get_settings.cache_clear()
    _default_agent_runner.cache_clear()

    try:
        settings = get_settings()
        assert settings.allowed_origins == ["http://localhost:3000", "https://pace-demo.vercel.app"]
        assert settings.force_safe_mode is True
        assert settings.gemini_model == "gemini-3.5-flash-lite"
        assert settings.llm_model == "deepseek-v4.1-flash"
        assert settings.gemini_timeout_seconds == 5.0
        assert settings.llm_timeout_seconds == 12.0

        s_repo = InMemorySessionRepository()
        r_store = InMemoryRunStore()
        h_store = InMemoryHitlStore(session_repo=s_repo, run_store=r_store)

        app = create_app()
        app.dependency_overrides[get_session_repository] = lambda: s_repo
        app.dependency_overrides[get_run_store] = lambda: r_store
        app.dependency_overrides[get_hitl_store] = lambda: h_store
        # Sengaja TIDAK meng-override get_agent_runner -> uji koneksi langsung ke agent_runner + llm_adapter!

        sid = "sess-safe-e2e"
        with TestClient(app) as client:
            preflight = client.options(
                "/outbox",
                headers={
                    "Origin": "https://pace-demo.vercel.app",
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Headers": "X-Session-Id, session_id, Content-Type",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers["access-control-allow-origin"] == "https://pace-demo.vercel.app"
            allowed_hdrs = preflight.headers["access-control-allow-headers"].lower()
            assert "x-session-id" in allowed_hdrs
            assert "session_id" in allowed_hdrs

            sse_resp = client.post(
                "/runs/start",
                headers={"X-Session-Id": sid},
                json={
                    "trigger_type": "MACHINE_DOWN",
                    "natural_language_prompt": "Mesin A mati 4 jam, kunci ORD-02",
                },
            )
            assert sse_resp.status_code == 200
            events = _parse_sse(sse_resp.text)
            assert events[0][0] == "run_started"
            assert events[-1][0] == "done"

            hitl = next(p for n, p in events if n == "hitl_ready")
            assert hitl["execution_mode"] == "SAFE_MODE_FALLBACK"
            assert hitl["engine"] == "safe-mode"
            assert len(hitl["proposals"]) >= 1

            gen_step = next(
                p for n, p in events if n == "step_log" and p["tool_name"] == "generate_recovery_options"
            )
            assert gen_step["fallback_reason"] == "force_safe_mode"
            assert gen_step["engine"] == "safe-mode"

            # Setujui opsi sub-vendor lalu download PDF SPK sambil cek expose_headers Content-Disposition
            sub_opt = next(p for p in hitl["proposals"] if p["strategy"] == "SUBVENDOR_OFFLOAD")
            approve_resp = client.post(
                f"/runs/{hitl['run_id']}/approve",
                headers={"X-Session-Id": sid},
                json={"simulation_id": sub_opt["simulation_id"]},
            )
            assert approve_resp.status_code == 200
            spk_item = next(
                item for item in approve_resp.json()["outbox_items"] if item["item_type"] == "SPK_SUBVENDOR"
            )

            pdf_resp = client.get(
                spk_item["pdf_url"],
                headers={"Origin": "http://localhost:3000", "X-Session-Id": sid},
            )
            assert pdf_resp.status_code == 200
            assert pdf_resp.headers["content-type"] == "application/pdf"
            assert pdf_resp.content.startswith(b"%PDF-")
            assert "content-disposition" in pdf_resp.headers.get("access-control-expose-headers", "").lower()
    finally:
        get_settings.cache_clear()
        _default_agent_runner.cache_clear()


def test_runs_start_streams_gemini_to_deepseek_fallback_metadata(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "http://localhost:3000")
    monkeypatch.setenv("FORCE_SAFE_MODE", "false")
    get_settings.cache_clear()

    def handler(request: httpx.Request) -> httpx.Response:
        if "generativelanguage.googleapis.com" in str(request.url):
            return httpx.Response(429, headers={"Retry-After": "0"})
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
                                    "locked_orders": ["ORD-02"],
                                    "forbid_subvendor": False,
                                }
                            )
                        }
                    }
                ]
            },
        )

    cfg = LLMConfig(
        gemini_api_key="test-gemini",
        gemini_model="gemini-3.5-flash-lite",
        gemini_timeout_seconds=5.0,
        llm_base_url="https://api.modeluxai.com/v1",
        llm_api_key="test-deepseek",
        llm_model="deepseek-v4.1-flash",
        llm_timeout_seconds=12.0,
        force_safe_mode=False,
    )
    adapter = LLMAdapter(config=cfg, transport=httpx.MockTransport(handler), sleep_fn=lambda _s: None)
    runner = DeterministicAgentRunner(llm_adapter=adapter)

    s_repo = InMemorySessionRepository()
    r_store = InMemoryRunStore()
    h_store = InMemoryHitlStore(session_repo=s_repo, run_store=r_store)
    app = create_app()
    app.dependency_overrides[get_session_repository] = lambda: s_repo
    app.dependency_overrides[get_run_store] = lambda: r_store
    app.dependency_overrides[get_hitl_store] = lambda: h_store
    app.dependency_overrides[get_agent_runner] = lambda: runner

    try:
        with TestClient(app) as client:
            resp = client.post(
                "/runs/start",
                headers={"X-Session-Id": "sess-deepseek-fallback"},
                json={
                    "trigger_type": "MACHINE_DOWN",
                    "natural_language_prompt": "Mesin A mati 4 jam, kunci ORD-02",
                },
            )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        hitl = next(p for n, p in events if n == "hitl_ready")
        gen_step = next(
            p for n, p in events if n == "step_log" and p["tool_name"] == "generate_recovery_options"
        )
        assert hitl["execution_mode"] == "DEEPSEEK"
        assert hitl["engine"] == "deepseek-v4.1-flash"
        assert gen_step["fallback_reason"] == "gemini:http_429_rate_limit"
        assert gen_step["status"] == "FALLBACK"
        assert r_store.agent_runs[hitl["run_id"]]["execution_mode"] == "DEEPSEEK"
    finally:
        get_settings.cache_clear()


def test_docker_and_seed_data_ready_without_tests_dir(monkeypatch):
    backend_root = Path(__file__).resolve().parents[1]
    seed_fixture = json.loads((backend_root / "tests" / "fixtures" / "pace_seed.json").read_text(encoding="utf-8"))
    assert DEFAULT_SEED_JSON == seed_fixture

    # Simulasikan container Docker yang mengecualikan tests/ via .dockerignore
    import app.db as db_mod

    monkeypatch.setattr(db_mod, "DEFAULT_SEED_PATH", backend_root / "nonexistent_tests" / "pace_seed.json")
    repo = InMemorySessionRepository()
    state, seeded = repo.get_or_create_dashboard("sess-docker")
    assert seeded is True
    assert len(state["orders"]) == 6

    dockerfile = (backend_root / "Dockerfile").read_text(encoding="utf-8")
    assert "python:3.12-slim" in dockerfile
    assert "7860" in dockerfile
    assert "0.0.0.0" in dockerfile
    assert "app.main:app" in dockerfile

    dockerignore = (backend_root / ".dockerignore").read_text(encoding="utf-8")
    for pattern in (".venv", ".env", "__pycache__", "tests/", ".git"):
        assert pattern in dockerignore
