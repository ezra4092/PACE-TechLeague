"""Smoke test ringan untuk verifikasi deployment live (Hugging Face Spaces / lokal).

Menguji:
  1. GET /health (koneksi DB SELECT 1, status 200, mode LLM aktif)
  2. Isolasi multi-sesi (X-Session-Id A vs B, PATCH /api/workspace, POST /api/workspace/reset)
  3. 1 pemicu preset Langkah 0 via POST /runs/start (SSE, 0 HTTP 500, opsi simulasi valid)

Cara pakai:
  python scripts/smoke_live.py --base-url https://<user>-<space>.hf.space
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from typing import Any

import httpx


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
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


def run_smoke_checks(client: httpx.Client) -> dict[str, Any]:
    """Jalankan rangkaian verifikasi live terhadap `client` dan kembalikan ringkasan."""
    # 1. GET /health
    health_resp = client.get("/health")
    if health_resp.status_code != 200:
        raise AssertionError(f"/health gagal: status={health_resp.status_code}, body={health_resp.text}")
    health = health_resp.json()
    if health.get("database") != "connected" or health.get("select_result") != 1:
        raise AssertionError(f"/health payload tidak valid: {health}")

    # 2. Isolasi Multi-Sesi + PATCH + Reset
    sid_a = str(uuid.uuid4())
    sid_b = str(uuid.uuid4())

    ws_a = client.get("/api/workspace", headers={"X-Session-Id": sid_a})
    ws_b = client.get("/api/workspace", headers={"X-Session-Id": sid_b})
    if ws_a.status_code != 200 or ws_b.status_code != 200:
        raise AssertionError(f"Gagal init workspace multi-sesi: A={ws_a.status_code}, B={ws_b.status_code}")

    patch_a = client.patch(
        "/api/workspace",
        headers={"X-Session-Id": sid_a},
        json={
            "machines": [{"code": "A", "status": "DOWN", "down_from": 0, "down_until": 240}],
            "materials": [{"code": "KAIN_COTTON", "stock_qty": 18}],
        },
    )
    if patch_a.status_code != 200:
        raise AssertionError(f"PATCH /api/workspace Session A gagal: {patch_a.status_code} {patch_a.text}")

    # Pastikan Session B tidak terpengaruh perubahan Session A
    ws_b_after = client.get("/api/workspace", headers={"X-Session-Id": sid_b})
    if ws_b_after.status_code != 200:
        raise AssertionError(f"GET /api/workspace Session B gagal: {ws_b_after.status_code}")
    b_data = ws_b_after.json()
    if b_data["machines"][0]["status"] != "ACTIVE" or b_data["materials"][0]["stock_qty"] != 40:
        raise AssertionError("Kebocoran isolasi sesi: perubahan Session A memengaruhi Session B.")

    # Reset Session B -> Session A wajib tetap termodifikasi
    reset_b = client.post("/api/workspace/reset", headers={"X-Session-Id": sid_b})
    if reset_b.status_code != 200:
        raise AssertionError(f"POST /api/workspace/reset Session B gagal: {reset_b.status_code}")
    ws_a_check = client.get("/api/workspace", headers={"X-Session-Id": sid_a}).json()
    if ws_a_check["machines"][0]["status"] != "DOWN" or ws_a_check["materials"][0]["stock_qty"] != 18:
        raise AssertionError("Reset Session B ikut mereset Session A.")

    # Reset Session A kembali bersih sebelum preset test
    reset_a = client.post("/api/workspace/reset", headers={"X-Session-Id": sid_a})
    if reset_a.status_code != 200 or reset_a.json()["machines"][0]["status"] != "ACTIVE":
        raise AssertionError("POST /api/workspace/reset Session A gagal memulihkan state awal.")

    # 3. Uji 1 pemicu preset Langkah 0 via POST /runs/start (SSE)
    with client.stream(
        "POST",
        "/runs/start",
        headers={"X-Session-Id": sid_a},
        json={
            "trigger_type": "MACHINE_DOWN",
            "trigger_payload": {
                "is_preset": True,
                "affected_machine": "A",
                "downtime_minutes": 240,
            },
        },
    ) as sse_resp:
        if sse_resp.status_code != 200:
            raise AssertionError(f"POST /runs/start preset gagal: {sse_resp.status_code}")
        raw_sse = sse_resp.read().decode("utf-8")

    events = _parse_sse(raw_sse)
    hitl = next((payload for name, payload in events if name == "hitl_ready"), None)
    if hitl is None or hitl.get("status") != "AWAITING_APPROVAL":
        raise AssertionError(f"Event hitl_ready tidak valid: {events}")
    if not hitl.get("proposals"):
        raise AssertionError("Preset Langkah 0 tidak menghasilkan opsi simulasi.")

    # Bersihkan kedua sesi uji setelah selesai
    client.post("/api/workspace/reset", headers={"X-Session-Id": sid_a})
    client.post("/api/workspace/reset", headers={"X-Session-Id": sid_b})

    return {
        "health": health,
        "session_a": sid_a,
        "session_b": sid_b,
        "preset_run_id": hitl["run_id"],
        "preset_execution_mode": hitl.get("execution_mode"),
        "preset_proposals_count": len(hitl["proposals"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test live endpoint PACE (HF Spaces / lokal).")
    parser.add_argument("--base-url", required=True, help="Base URL backend, mis. https://user-pace.hf.space")
    parser.add_argument("--timeout", type=float, default=15.0, help="Timeout HTTP per request (detik)")
    args = parser.parse_args()

    base_url = args.base_url.strip().rstrip("/")
    try:
        with httpx.Client(base_url=base_url, timeout=args.timeout) as client:
            summary = run_smoke_checks(client)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] Smoke test live gagal: {exc}")
        return 1

    print("[PASS] /health             :", summary["health"])
    print("[PASS] Multi-sesi & reset  : A & B terisolasi sempurna")
    print(
        "[PASS] Preset Langkah 0    :",
        f"run_id={summary['preset_run_id']} mode={summary['preset_execution_mode']} "
        f"opsi={summary['preset_proposals_count']}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
