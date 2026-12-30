"""Unit & integration tests untuk HITL (/approve, /reject), /outbox, & PDF SPK fpdf2."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import psycopg
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.db import InMemorySessionRepository
from app.dependencies import (
    get_agent_runner,
    get_hitl_store,
    get_run_store,
    get_session_repository,
)
from app.main import create_app
from app.services.agent_runner import DeterministicAgentRunner
from app.services.hitl_store import InMemoryHitlStore, SupabaseHitlStore
from app.services.run_store import InMemoryRunStore


class _FakeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 29, 8, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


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


def _make_hitl_test_app(*, cooldown_seconds: int = 12):
    clock = _FakeClock()
    s_repo = InMemorySessionRepository(clock=clock)
    r_store = InMemoryRunStore()
    h_store = InMemoryHitlStore(session_repo=s_repo, run_store=r_store)
    runner = DeterministicAgentRunner()

    app = create_app()
    test_settings = Settings(
        database_url="",
        agent_cooldown_seconds=cooldown_seconds,
        cors_origins=["http://localhost:3000"],
    )
    app.dependency_overrides[get_session_repository] = lambda: s_repo
    app.dependency_overrides[get_run_store] = lambda: r_store
    app.dependency_overrides[get_hitl_store] = lambda: h_store
    app.dependency_overrides[get_agent_runner] = lambda: runner
    app.dependency_overrides[get_settings] = lambda: test_settings
    return app, s_repo, r_store, h_store, clock


def _start_machine_down_run(client: TestClient, session_id: str) -> tuple[str, dict[str, Any]]:
    resp = client.post(
        "/runs/start",
        headers={"X-Session-Id": session_id},
        json={
            "trigger_type": "MACHINE_DOWN",
            "trigger_payload": {"affected_machine": "A", "downtime_minutes": 240},
        },
    )
    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    hitl = next(payload for name, payload in events if name == "hitl_ready")
    return hitl["run_id"], hitl


# 1. Alur Approve + Update Orders + Outbox Items + Download PDF SPK ----------


def test_approve_commits_orders_creates_outbox_and_streams_spk_pdf():
    app, _s_repo, r_store, _h_store, _clock = _make_hitl_test_app()
    sid = "sess-hitl-approve"

    with TestClient(app) as client:
        run_id, hitl = _start_machine_down_run(client, sid)
        subvendor_opt = next(p for p in hitl["proposals"] if p["strategy"] == "SUBVENDOR_OFFLOAD")
        sim_id = subvendor_opt["simulation_id"]

        approve_resp = client.post(
            f"/runs/{run_id}/approve",
            headers={"X-Session-Id": sid},
            json={
                "simulation_id": sim_id,
                "webhook_url": "https://webhook.site/demo-pace",
            },
        )
        assert approve_resp.status_code == 200
        approved = approve_resp.json()
        assert approved["status"] == "APPROVED"
        assert approved["selected_simulation_id"] == sim_id
        assert set(approved["updated_orders"]) == {"ORD-01", "ORD-02", "ORD-03", "ORD-04", "ORD-05", "ORD-06"}

        # Cek status agent_runs dan simulations
        run_row = r_store.agent_runs[run_id]
        assert run_row["status"] == "APPROVED"
        assert run_row["selected_simulation_id"] == sim_id
        assert run_row["completed_at"] is not None
        assert r_store.simulations[sim_id]["approval_status"] == "APPROVED"
        other_sims = [s for k, s in r_store.simulations.items() if s["run_id"] == run_id and k != sim_id]
        assert len(other_sims) == 2
        assert all(s["approval_status"] == "REJECTED" for s in other_sims)

        # Cek tabel orders pada GET /dashboard sudah diperbarui sesuai proposed_schedule
        dash = client.get("/dashboard", headers={"X-Session-Id": sid}).json()
        orders_by_code = {o["code"]: o for o in dash["orders"]}
        assert orders_by_code["ORD-01"]["machine_code"] == "SV-01"
        assert orders_by_code["ORD-01"]["scheduled_start"] == 0
        assert orders_by_code["ORD-01"]["scheduled_end"] == 120
        assert orders_by_code["ORD-01"]["extra_cost_idr"] == 45000
        assert orders_by_code["ORD-01"]["status"] == "ON_TRACK"
        assert dash["kpi"]["late_count"] == 0

        # Cek GET /outbox
        outbox_resp = client.get("/outbox", headers={"X-Session-Id": sid})
        assert outbox_resp.status_code == 200
        outbox_data = outbox_resp.json()
        assert outbox_data["session_id"] == sid
        assert outbox_data["total"] == 4  # 3 SPK_SUBVENDOR + 1 MOCK_WEBHOOK

        spk_items = [item for item in outbox_data["items"] if item["item_type"] == "SPK_SUBVENDOR"]
        webhook_items = [item for item in outbox_data["items"] if item["item_type"] == "MOCK_WEBHOOK"]
        assert len(spk_items) == 3
        assert len(webhook_items) == 1

        wh = webhook_items[0]
        assert wh["delivery_status"] == "SENT_MOCK"
        assert wh["http_status_code"] == 200
        assert wh["mock_webhook_url"] == "https://webhook.site/demo-pace"
        assert wh["payload_json"]["event"] == "PACE_HITL_APPROVED"

        first_spk = spk_items[0]
        assert first_spk["document_number"].startswith("SPK-")
        assert first_spk["payload_json"]["agreed_cost_idr"] == 45000
        assert first_spk["payload_json"]["deadline_minute"] == 120
        assert first_spk["payload_json"]["deadline_clock"] == "10:00 WIB"
        assert first_spk["pdf_url"] == f"/outbox/{first_spk['id']}/pdf"

        # Cek download PDF SPK fpdf2
        pdf_resp = client.get(first_spk["pdf_url"], headers={"X-Session-Id": sid})
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        disposition = pdf_resp.headers["content-disposition"]
        assert "attachment;" in disposition
        assert f'filename="{first_spk["document_number"]}.pdf"' in disposition
        assert pdf_resp.content.startswith(b"%PDF-")
        assert len(pdf_resp.content) > 500

        # Non-SPK item tidak bisa diunduh sebagai PDF SPK
        non_spk_pdf = client.get(f"/outbox/{wh['id']}/pdf", headers={"X-Session-Id": sid})
        assert non_spk_pdf.status_code == 400


def test_approve_voucher_option_saves_ready_to_copy_customer_messages():
    app, _s_repo, _r_store, _h_store, _clock = _make_hitl_test_app()
    sid = "sess-voucher"

    with TestClient(app) as client:
        run_id, hitl = _start_machine_down_run(client, sid)
        voucher_opt = next(p for p in hitl["proposals"] if p["strategy"] == "RESCHEDULE_VOUCHER")

        resp = client.post(
            f"/runs/{run_id}/approve",
            headers={"X-Session-Id": sid},
            json={
                "simulation_id": voucher_opt["simulation_id"],
                "edited_customer_message": "Halo Kak, pesanan dijadwal ulang dengan voucher Rp15.000.",
            },
        )
        assert resp.status_code == 200

        outbox = client.get("/outbox", headers={"X-Session-Id": sid}, params={"item_type": "CUSTOMER_MESSAGE"}).json()
        assert outbox["total"] == 3
        for item in outbox["items"]:
            assert item["delivery_status"] == "READY_TO_COPY"
            assert item["message_body"] == "Halo Kak, pesanan dijadwal ulang dengan voucher Rp15.000."


# 2. Blokir Double-Approve (409) & Isolasi Lintas Session (404) --------------


def test_double_approve_returns_409_and_cross_session_is_isolated():
    app, _s_repo, _r_store, _h_store, _clock = _make_hitl_test_app()
    sid_a = "sess-owner"
    sid_b = "sess-intruder"

    with TestClient(app) as client:
        run_id, hitl = _start_machine_down_run(client, sid_a)
        sim_id = next(p for p in hitl["proposals"] if p["strategy"] == "SUBVENDOR_OFFLOAD")["simulation_id"]

        # Sesi lain tidak bisa mengakses atau approve run milik sid_a
        intruder_approve = client.post(
            f"/runs/{run_id}/approve",
            headers={"X-Session-Id": sid_b},
            json={"simulation_id": sim_id},
        )
        assert intruder_approve.status_code == 404

        first = client.post(
            f"/runs/{run_id}/approve",
            headers={"X-Session-Id": sid_a},
            json={"simulation_id": sim_id},
        )
        assert first.status_code == 200

        # Double approve ditolak dengan HTTP 409 Conflict
        second = client.post(
            f"/runs/{run_id}/approve",
            headers={"X-Session-Id": sid_a},
            json={"simulation_id": sim_id},
        )
        assert second.status_code == 409

        # Outbox & PDF milik sid_a terisolasi dari sid_b
        assert client.get("/outbox", headers={"X-Session-Id": sid_b}).json()["total"] == 0
        spk_id = client.get("/outbox", headers={"X-Session-Id": sid_a}).json()["items"][0]["id"]
        assert client.get(f"/outbox/{spk_id}/pdf", headers={"X-Session-Id": sid_b}).status_code == 404


# 3. Alur Reject & Rerun dengan parent_run_id --------------------------------


def test_reject_marks_rejected_preserves_orders_and_supports_rerun():
    app, _s_repo, r_store, _h_store, clock = _make_hitl_test_app(cooldown_seconds=12)
    sid = "sess-reject"

    with TestClient(app) as client:
        before_dash = client.get("/dashboard", headers={"X-Session-Id": sid}).json()
        run_id, hitl = _start_machine_down_run(client, sid)

        reject_resp = client.post(
            f"/runs/{run_id}/reject",
            headers={"X-Session-Id": sid},
            json={
                "rejection_feedback": "Jangan pakai sub-vendor, kunci ORD-02",
                "new_constraints": {"forbid_subvendor": True, "locked_orders": ["ORD-02"]},
            },
        )
        assert reject_resp.status_code == 200
        rej = reject_resp.json()
        assert rej["status"] == "REJECTED"
        assert rej["next_run_hint"]["parent_run_id"] == run_id
        assert rej["next_run_hint"]["admin_constraints"]["forbid_subvendor"] is True
        assert "ORD-02" in rej["next_run_hint"]["admin_constraints"]["locked_orders"]

        # Orders & outbox tidak berubah setelah reject
        after_dash = client.get("/dashboard", headers={"X-Session-Id": sid}).json()
        assert after_dash["orders"] == before_dash["orders"]
        assert client.get("/outbox", headers={"X-Session-Id": sid}).json()["total"] == 0

        # Tidak boleh approve / reject ulang run yang sudah REJECTED
        sim_id = hitl["proposals"][0]["simulation_id"]
        assert client.post(f"/runs/{run_id}/approve", headers={"X-Session-Id": sid}, json={"simulation_id": sim_id}).status_code == 409
        assert client.post(f"/runs/{run_id}/reject", headers={"X-Session-Id": sid}).status_code == 409

        # Lewati cooldown lalu picu ulang POST /runs/start dengan parent_run_id dari next_run_hint
        clock.advance(12)
        hint = rej["next_run_hint"]
        rerun_resp = client.post(
            hint["endpoint"],
            headers={"X-Session-Id": sid},
            json={
                "trigger_type": hint["trigger_type"],
                "trigger_payload": hint["trigger_payload"],
                "admin_constraints": hint["admin_constraints"],
                "parent_run_id": hint["parent_run_id"],
            },
        )
        assert rerun_resp.status_code == 200
        rerun_events = _parse_sse_events(rerun_resp.text)
        assert rerun_events[0][1]["parent_run_id"] == run_id
        rerun_hitl = next(p for n, p in rerun_events if n == "hitl_ready")
        assert all(p["strategy"] != "SUBVENDOR_OFFLOAD" for p in rerun_hitl["proposals"])
        assert r_store.agent_runs[rerun_hitl["run_id"]]["status"] == "AWAITING_APPROVAL"


# 4. Rollback Transaksi SupabaseHitlStore saat Error di Tengah Proses ---------


def test_supabase_hitl_store_rolls_back_transaction_on_mid_commit_error():
    state_tracker = {"committed": 0, "rolled_back": 0, "closed": 0}
    queries: list[str] = []

    class _FailingCursor:
        def __init__(self) -> None:
            self._result: Any = None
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
                    {"table_name": "agent_runs", "column_name": "id", "data_type": "text"},
                    {"table_name": "agent_runs", "column_name": "session_id", "data_type": "text"},
                    {"table_name": "agent_runs", "column_name": "status", "data_type": "text"},
                    {"table_name": "agent_runs", "column_name": "selected_simulation_id", "data_type": "text"},
                    {"table_name": "agent_runs", "column_name": "completed_at", "data_type": "timestamptz"},
                    {"table_name": "simulations", "column_name": "id", "data_type": "text"},
                    {"table_name": "simulations", "column_name": "run_id", "data_type": "text"},
                    {"table_name": "simulations", "column_name": "approval_status", "data_type": "text"},
                    {"table_name": "simulations", "column_name": "proposed_schedule", "data_type": "jsonb"},
                    {"table_name": "simulations", "column_name": "proposed_outbox_actions", "data_type": "jsonb"},
                    {"table_name": "orders", "column_name": "session_id", "data_type": "text"},
                    {"table_name": "orders", "column_name": "code", "data_type": "text"},
                    {"table_name": "orders", "column_name": "machine_code", "data_type": "text"},
                    {"table_name": "orders", "column_name": "scheduled_start", "data_type": "integer"},
                    {"table_name": "orders", "column_name": "scheduled_end", "data_type": "integer"},
                    {"table_name": "orders", "column_name": "status", "data_type": "text"},
                    {"table_name": "outbox_items", "column_name": "id", "data_type": "text"},
                    {"table_name": "outbox_items", "column_name": "session_id", "data_type": "text"},
                    {"table_name": "outbox_items", "column_name": "run_id", "data_type": "text"},
                    {"table_name": "outbox_items", "column_name": "item_type", "data_type": "text"},
                ]
            elif "FROM agent_runs WHERE id = %s" in norm:
                self._result = {
                    "id": "run-1",
                    "session_id": "sess-1",
                    "status": "AWAITING_APPROVAL",
                    "before_snapshot": {"baseline_clock": "08:00", "orders": [], "products": [], "sub_vendors": []},
                }
            elif "FROM simulations WHERE id = %s" in norm:
                self._result = {
                    "id": "sim-1",
                    "run_id": "run-1",
                    "option_code": "B",
                    "strategy": "SUBVENDOR_OFFLOAD",
                    "proposed_schedule": [
                        {"machine_code": "SV-01", "order_code": "ORD-01", "start_minute": 0, "end_minute": 120, "late": False}
                    ],
                    "proposed_outbox_actions": [
                        {"type": "SPK_SUBVENDOR", "order_code": "ORD-01", "vendor_code": "SV-01", "cost_idr": 45000, "deadline_minute": 120}
                    ],
                }
            elif "SELECT code FROM orders" in norm:
                self._all = [{"code": "ORD-01"}]
            elif norm.startswith("INSERT INTO outbox_items"):
                raise psycopg.OperationalError("Simulated failure during outbox insert")

        def fetchone(self):
            return self._result

        def fetchall(self):
            return self._all

    class _TrackedConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            state_tracker["closed"] += 1
            return False

        def cursor(self):
            return _FailingCursor()

        def commit(self):
            state_tracker["committed"] += 1

        def rollback(self):
            state_tracker["rolled_back"] += 1

    store = SupabaseHitlStore(connection_factory=lambda: _TrackedConn())
    try:
        store.approve_run(run_id="run-1", session_id="sess-1", simulation_id="sim-1")
        raise AssertionError("approve_run seharusnya gagal dan memicu rollback")
    except Exception as exc:
        assert "Gagal mengeksekusi transaksi approve HITL" in str(exc)

    assert state_tracker["committed"] == 0
    assert state_tracker["rolled_back"] == 1
    assert state_tracker["closed"] == 1
    assert any("FOR UPDATE" in q for q in queries)


# 5. Isolasi Agen & Dokumentasi OpenAPI -------------------------------------


def test_agent_layer_has_no_commit_or_outbox_access():
    backend_app = Path(__file__).resolve().parents[1] / "app"
    forbidden = ("hitl_store", "spk_pdf", "approve_run", "reject_run", "outbox_items")

    runner_src = (backend_app / "services" / "agent_runner.py").read_text(encoding="utf-8")
    for token in forbidden:
        assert token not in runner_src

    agent_dir = backend_app / "agent"
    for py_file in agent_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in content


def test_openapi_schema_exposes_hitl_outbox_and_pdf_endpoints():
    app, *_ = _make_hitl_test_app()
    with TestClient(app) as client:
        schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    assert "/runs/{run_id}/approve" in paths
    assert "/runs/{run_id}/reject" in paths
    assert "/outbox" in paths
    assert "/outbox/{item_id}/pdf" in paths
