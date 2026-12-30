"""Unit & integration tests untuk endpoint `POST /runs/start` (SSE), lifecycle DB, & error handling."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.db import InMemorySessionRepository
from app.dependencies import get_agent_runner, get_run_store, get_session_repository
from app.main import create_app
from app.services.agent_runner import AgentRunnerEvent, AgentStepEvent, DeterministicAgentRunner
from app.services.run_store import InMemoryRunStore, SupabaseRunStore


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if event_name and data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _make_sse_test_app(
    *,
    session_repo: InMemorySessionRepository | None = None,
    run_store: Any = None,
    runner: Any = None,
    cooldown_seconds: int = 12,
):
    app = create_app()
    s_repo = session_repo or InMemorySessionRepository()
    r_store = run_store or InMemoryRunStore()
    a_runner = runner or DeterministicAgentRunner()
    test_settings = Settings(
        database_url="",
        agent_cooldown_seconds=cooldown_seconds,
        cors_origins=["http://localhost:3000"],
    )
    app.dependency_overrides[get_session_repository] = lambda: s_repo
    app.dependency_overrides[get_run_store] = lambda: r_store
    app.dependency_overrides[get_agent_runner] = lambda: a_runner
    app.dependency_overrides[get_settings] = lambda: test_settings
    return app, s_repo, r_store


# 1. Happy path SSE + penyimpanan lengkap ke agent_runs, agent_tool_logs, simulations


def test_runs_start_streams_sse_events_and_persists_db_lifecycle():
    app, session_repo, run_store = _make_sse_test_app()
    sid = "sess-sse-1"
    parent_id = str(uuid.uuid4())

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/runs/start",
            headers={"X-Session-Id": sid},
            json={
                "trigger_type": "MACHINE_DOWN",
                "trigger_payload": {
                    "affected_machine": "A",
                    "downtime_minutes": 240,
                    "raw_instruction": "Mesin A mati 4 jam, cek bahan juga",
                },
                "admin_constraints": {"forbid_subvendor": False},
                "parent_run_id": parent_id,
            },
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            assert resp.headers["cache-control"] == "no-cache"
            assert resp.headers["connection"] == "keep-alive"
            assert resp.headers["x-accel-buffering"] == "no"
            raw_stream = resp.read().decode("utf-8")

    events = _parse_sse_events(raw_stream)
    event_names = [name for name, _ in events]
    assert event_names[0] == "run_started"
    assert event_names[-2:] == ["hitl_ready", "done"]
    step_events = [payload for name, payload in events if name == "step_log"]
    assert len(step_events) >= 3
    assert [s["step_number"] for s in step_events] == list(range(1, len(step_events) + 1))

    run_started = events[0][1]
    run_id = run_started["run_id"]
    assert run_started["status"] == "RUNNING"
    assert run_started["max_steps"] == 6
    assert run_started["parent_run_id"] == parent_id

    hitl_ready = events[-2][1]
    assert hitl_ready["status"] == "AWAITING_APPROVAL"
    assert hitl_ready["steps_used"] == len(step_events)
    assert len(hitl_ready["proposals"]) == 3
    assert hitl_ready["recommendation"] == "B"

    # Verifikasi DB in-memory: agent_runs, agent_tool_logs, simulations
    saved_run = run_store.agent_runs[run_id]
    assert saved_run["status"] == "AWAITING_APPROVAL"
    assert saved_run["steps_used"] == len(step_events)
    assert saved_run["completed_at"] is not None
    assert saved_run["before_snapshot"]["kpi"]["total_orders"] == 6

    saved_logs = run_store.agent_tool_logs[run_id]
    assert len(saved_logs) == len(step_events)
    assert saved_logs[0]["tool_name"] == "inspect_operational_state"
    assert saved_logs[-1]["tool_name"] == "stage_hitl_proposals"
    for log in saved_logs:
        assert len(log["thought_summary"]) <= 140
        assert len(log["tool_result_summary"]) <= 200
        assert "tool_args" in log and "tool_result_raw" in log

    for proposal in hitl_ready["proposals"]:
        sim_id = proposal["simulation_id"]
        assert str(uuid.UUID(sim_id)) == sim_id
        assert sim_id in run_store.simulations
        assert run_store.simulations[sim_id]["margin_delta_idr"] == proposal["margin_delta_idr"]

    # Cooldown tercatat pada demo_sessions.last_agent_run_at
    last_run, _ = session_repo.get_last_agent_run_at(sid)
    assert last_run is not None


# 2. Mock LLM extractor + fallback + adaptive relaxation via SSE ---------------


def test_runs_start_with_mock_llm_fallback_and_adaptive_relaxation():
    def _failing_llm_extractor(_trigger_type: str, _payload: dict, _admin: dict | None) -> dict:
        raise TimeoutError("Mock Gemini 5s timeout")

    runner = DeterministicAgentRunner(
        constraint_extractor=_failing_llm_extractor,
        engine="gemini-3.5-flash-lite",
        execution_mode="GEMINI",
        model_id="gemini-3.5-flash-lite",
    )
    app, _s_repo, run_store = _make_sse_test_app(runner=runner)

    # Mesin B mati 4 jam memicu bentrok ORD-04 -> relaksasi 1x melepaskan kunci ORD-04
    with TestClient(app) as client:
        resp = client.post(
            "/runs/start",
            json={
                "session_id": "sess-relax",
                "trigger_type": "MACHINE_DOWN",
                "trigger_payload": {"affected_machine": "B", "downtime_minutes": 240},
            },
        )
    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    step_logs = [p for name, p in events if name == "step_log"]
    assert any(s["status"] == "FALLBACK" for s in step_logs)
    hitl = next(p for name, p in events if name == "hitl_ready")
    assert hitl["relaxation_note"] is not None
    assert len(hitl["proposals"]) >= 1
    assert run_store.agent_runs[hitl["run_id"]]["status"] == "AWAITING_APPROVAL"


# 3. Validasi sesi, 422, dan cooldown 429 ------------------------------------


def test_runs_start_validates_session_422_and_enforces_429_cooldown():
    app, session_repo, _run_store = _make_sse_test_app(cooldown_seconds=12)

    with TestClient(app) as client:
        invalid_trigger = client.post(
            "/runs/start",
            headers={"X-Session-Id": "sess-cd"},
            json={"trigger_type": "INVALID_EVENT"},
        )
        assert invalid_trigger.status_code == 422
        assert session_repo.get_last_agent_run_at("sess-cd")[0] is None

        missing_sid = client.post(
            "/runs/start",
            json={"trigger_type": "RISK_AUDIT"},
        )
        mismatch_sid = client.post(
            "/runs/start",
            headers={"X-Session-Id": "sess-a"},
            json={"session_id": "sess-b", "trigger_type": "RISK_AUDIT"},
        )
        first = client.post(
            "/runs/start",
            json={"session_id": "sess-cd", "trigger_type": "RISK_AUDIT"},
        )
        second_blocked = client.post(
            "/runs/start",
            headers={"X-Session-Id": "sess-cd"},
            json={"trigger_type": "RISK_AUDIT"},
        )

    assert missing_sid.status_code == 400
    assert mismatch_sid.status_code == 400
    assert first.status_code == 200
    assert second_blocked.status_code == 429
    assert second_blocked.json()["retry_after_seconds"] > 0
    assert "Retry-After" in second_blocked.headers


# 4. Error handling selama stream -> agent_runs FAILED + SSE error & done -----


def test_runs_start_error_during_stream_marks_failed_and_emits_error_event():
    class _CrashingRunner:
        async def stream_phase1(self, **_kwargs) -> AsyncIterator[AgentRunnerEvent]:
            yield AgentStepEvent(
                step_number=1,
                phase="PRE_HITL",
                thought_summary="Inspeksi awal sebelum error simulasi.",
                tool_name="inspect_operational_state",
                tool_args={"session_id": "sess-err"},
                tool_result_summary="6 pesanan dimuat",
                tool_result_raw={"orders": 6},
                latency_ms=5,
            )
            raise RuntimeError("Simulasi kegagalan internal")

    app, _s_repo, run_store = _make_sse_test_app(runner=_CrashingRunner())
    with TestClient(app) as client:
        resp = client.post(
            "/runs/start",
            headers={"X-Session-Id": "sess-err"},
            json={"trigger_type": "RISK_AUDIT"},
        )

    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    assert [name for name, _ in events] == ["run_started", "step_log", "error", "done"]
    run_id = events[0][1]["run_id"]
    err_payload = events[2][1]
    assert err_payload["status"] == "FAILED"
    assert err_payload["error_message"]

    failed_row = run_store.agent_runs[run_id]
    assert failed_row["status"] == "FAILED"
    assert failed_row["steps_used"] == 1
    assert failed_row["error_message"] == err_payload["error_message"]
    assert failed_row["completed_at"] is not None


# 5. Mid-stream disconnect + verifikasi nol kebocoran koneksi DB --------------


@pytest.mark.anyio
async def test_supabase_run_store_closes_connections_even_on_midstream_disconnect():
    stats = {"opened": 0, "closed": 0, "committed": 0}
    queries: list[str] = []

    class _TrackedCursor:
        def __init__(self) -> None:
            self._result: Any = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params: Any = None) -> None:
            norm = " ".join(sql.split())
            queries.append(norm)
            if "information_schema.columns" in norm:
                self._result = [
                    {"table_name": "agent_runs", "column_name": "id", "data_type": "uuid"},
                    {"table_name": "agent_runs", "column_name": "session_id", "data_type": "uuid"},
                    {"table_name": "agent_runs", "column_name": "trigger_type", "data_type": "text"},
                    {"table_name": "agent_runs", "column_name": "before_snapshot", "data_type": "jsonb"},
                    {"table_name": "agent_runs", "column_name": "status", "data_type": "text"},
                    {"table_name": "agent_runs", "column_name": "max_steps", "data_type": "integer"},
                    {"table_name": "agent_runs", "column_name": "steps_used", "data_type": "integer"},
                    {"table_name": "agent_runs", "column_name": "error_message", "data_type": "text"},
                    {"table_name": "agent_runs", "column_name": "completed_at", "data_type": "timestamptz"},
                    {"table_name": "agent_tool_logs", "column_name": "id", "data_type": "uuid"},
                    {"table_name": "agent_tool_logs", "column_name": "run_id", "data_type": "uuid"},
                    {"table_name": "agent_tool_logs", "column_name": "step_number", "data_type": "integer"},
                    {"table_name": "agent_tool_logs", "column_name": "thought_summary", "data_type": "text"},
                    {"table_name": "agent_tool_logs", "column_name": "tool_name", "data_type": "text"},
                    {"table_name": "agent_tool_logs", "column_name": "tool_args", "data_type": "jsonb"},
                    {"table_name": "agent_tool_logs", "column_name": "tool_result_summary", "data_type": "text"},
                    {"table_name": "agent_tool_logs", "column_name": "tool_result_raw", "data_type": "jsonb"},
                    {"table_name": "agent_tool_logs", "column_name": "status", "data_type": "text"},
                    {"table_name": "agent_tool_logs", "column_name": "latency_ms", "data_type": "integer"},
                ]

        def fetchall(self):
            return self._result

    class _TrackedConn:
        def __enter__(self):
            stats["opened"] += 1
            return self

        def __exit__(self, *args):
            stats["closed"] += 1
            return False

        def cursor(self):
            return _TrackedCursor()

        def commit(self):
            stats["committed"] += 1

    pg_run_store = SupabaseRunStore(connection_factory=lambda: _TrackedConn())

    class _MultiStepRunner:
        async def stream_phase1(self, **_kwargs) -> AsyncIterator[AgentRunnerEvent]:
            for step_num in (1, 2, 3):
                yield AgentStepEvent(
                    step_number=step_num,
                    phase="PRE_HITL",
                    thought_summary=f"Langkah {step_num}",
                    tool_name="inspect_operational_state",
                    tool_args={"step": step_num},
                    tool_result_summary="ok",
                    tool_result_raw={"step": step_num},
                    latency_ms=3,
                )

    app, _s_repo, _ = _make_sse_test_app(run_store=pg_run_store, runner=_MultiStepRunner())
    sid = "11111111-1111-4111-8111-111111111111"

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        async with client.stream(
            "POST",
            "/runs/start",
            headers={"X-Session-Id": sid},
            json={"trigger_type": "RISK_AUDIT"},
        ) as resp:
            assert resp.status_code == 200
            line_iter = resp.aiter_lines()
            # Baca hanya event pertama lalu putus stream di tengah jalan.
            first_line = await line_iter.__anext__()
            assert first_line.startswith("event: run_started")

    assert stats["opened"] > 0
    assert stats["opened"] == stats["closed"] == stats["committed"]
    assert any("INSERT INTO agent_runs" in q for q in queries)
    assert any("INSERT INTO agent_tool_logs" in q for q in queries)
    assert any(q.startswith("UPDATE agent_runs SET") for q in queries)


def test_openapi_schema_includes_runs_start():
    app, _s_repo, _r_store = _make_sse_test_app()
    with TestClient(app) as client:
        docs = client.get("/docs")
        schema = client.get("/openapi.json")
    assert docs.status_code == 200
    assert schema.status_code == 200
    assert "/runs/start" in schema.json()["paths"]
