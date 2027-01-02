r"""Server lokal interaktif Wireframe Playground untuk menguji Backend + AI Agent PACE.

Berjalan TANPA mengubah file produksi `backend/app/*`.
Otomatis memakai penyimpanan in-memory apabila `DATABASE_URL` belum diset di
`backend/.env` (atau saat diberi flag `--in-memory`), sementara AI Agent tetap
menggunakan `create_agent_runner_from_env()` (3 lapis: Gemini -> DeepSeek -> Safe-Mode).

Cara pakai (PowerShell dari folder `backend/`):
  .\.venv\Scripts\python.exe scripts\wireframe_server.py
  .\.venv\Scripts\python.exe scripts\wireframe_server.py --in-memory --port 8000
  .\.venv\Scripts\python.exe scripts\wireframe_server.py --safe-mode
"""

from __future__ import annotations

import argparse
import copy
import sys
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, Header
from fastapi.responses import HTMLResponse
import uvicorn

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings, load_backend_env  # noqa: E402
from app.db import InMemorySessionRepository  # noqa: E402
from app.seed_data import DEFAULT_SEED_JSON  # noqa: E402
from app.dependencies import (  # noqa: E402
    get_agent_runner,
    get_hitl_store,
    get_run_store,
    get_session_repository,
)
from app.main import create_app  # noqa: E402
from app.services.agent_runner import AgentRunner, DeterministicAgentRunner  # noqa: E402
from app.services.hitl_store import InMemoryHitlStore  # noqa: E402
from app.services.llm_adapter import LLMAdapter, LLMConfig, resolve_llm_status  # noqa: E402
from app.services.run_store import InMemoryRunStore  # noqa: E402

UI_FILE = Path(__file__).resolve().parent / "wireframe_ui.html"


def _is_placeholder_db_url(url: str) -> bool:
    cleaned = (url or "").strip().lower()
    return not cleaned or "<project-ref>" in cleaned or "<db-password>" in cleaned or "project_ref" in cleaned


def build_playground_seed(*, order_count: int = 20, machine_count: int = 2) -> dict[str, Any]:
    """Bangun seed dummy skalabel (default 20 order) untuk uji beban UI & AI Agent."""
    state = copy.deepcopy(DEFAULT_SEED_JSON)
    if order_count <= 6 and machine_count <= 2:
        return state

    machine_codes = [chr(ord("A") + i) for i in range(max(2, machine_count))]
    state["machines"] = [
        {"code": code, "name": f"Mesin {code}", "status": "ACTIVE", "down_from": None, "down_until": None}
        for code in machine_codes
    ]

    if order_count > 6:
        channels = ["Shopee", "Tokopedia", "TikTok Shop"]
        orders: list[dict[str, Any]] = []
        cursor_by_machine = {code: 0 for code in machine_codes}
        durations = [54, 48, 60, 42, 66, 50, 45, 58, 52, 64]

        for idx in range(order_count):
            code = f"ORD-{idx + 1:02d}"
            machine = machine_codes[idx % len(machine_codes)]
            dur = durations[idx % len(durations)]
            start = cursor_by_machine[machine]
            end = start + dur
            cursor_by_machine[machine] = end + 8

            # Buat variasi realistis: sebagian ketat (AT_RISK/LATE), sebagian longgar (ON_TRACK)
            slack = 18 if idx % 5 == 1 else (-10 if idx % 7 == 6 else 75)
            sla = max(60, min(720, end + slack))
            qty = 8 + (idx % 4) * 4
            val = qty * 120_000
            margin = qty * 35_000
            orders.append(
                {
                    "code": code,
                    "channel": channels[idx % len(channels)],
                    "product_code": "KAOS_SABLON",
                    "qty": qty,
                    "machine_code": machine,
                    "duration_minutes": dur,
                    "sla_deadline_minute": sla,
                    "value_idr": val,
                    "estimated_margin_idr": margin,
                    "margin_floor_idr": int(margin * 0.55),
                    "scheduled_start": start,
                    "scheduled_end": end,
                    "status": "ON_TRACK",
                    "is_rush": False,
                    "is_locked": idx in {0, 3},
                    "extra_cost_idr": 0,
                    "voucher_idr": 0,
                }
            )
        state["orders"] = orders

        # Sesuaikan stok bahan agar tetap realistis (TINTA_DTF menipis, lainnya cukup)
        total_qty = sum(o["qty"] for o in orders)
        state["materials"] = [
            {
                "code": "KAIN_COTTON",
                "name": "Kain Cotton Combed 30s",
                "kind": "KAIN",
                "unit": "kg",
                "stock_qty": round(total_qty * 0.25 + 15.0, 1),
                "min_stock_threshold": 10.0,
                "cost_per_unit_idr": 95000,
            },
            {
                "code": "TINTA_DTF",
                "name": "Tinta DTF CMYK+W",
                "kind": "TINTA",
                "unit": "liter",
                "stock_qty": round(total_qty * 0.05 + 1.5, 1),
                "min_stock_threshold": 3.0,
                "cost_per_unit_idr": 210000,
            },
            {
                "code": "PLASTIK_PACK",
                "name": "Plastik Kemasan Polybag",
                "kind": "PACKING",
                "unit": "pcs",
                "stock_qty": float(total_qty + 50),
                "min_stock_threshold": 30.0,
                "cost_per_unit_idr": 500,
            },
        ]
    return state


def build_playground_app(
    *,
    in_memory: bool = False,
    cooldown_seconds: int = 2,
    force_safe_mode: bool = False,
    order_count: int = 20,
    machine_count: int = 2,
) -> FastAPI:
    """Bangun instance FastAPI PACE lengkap dengan UI Wireframe di `GET /`."""
    load_backend_env()
    base_settings = get_settings()
    use_in_memory = in_memory or _is_placeholder_db_url(base_settings.database_url)
    db_mode = "in-memory" if use_in_memory else "supabase"

    llm_cfg = LLMConfig.from_env()
    if force_safe_mode:
        llm_cfg = replace(llm_cfg, force_safe_mode=True)

    playground_settings = replace(
        base_settings,
        agent_cooldown_seconds=max(1, cooldown_seconds),
        force_safe_mode=llm_cfg.force_safe_mode,
    )

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: playground_settings

    if use_in_memory:
        seed_template = build_playground_seed(order_count=order_count, machine_count=machine_count)
        session_repo = InMemorySessionRepository(seed_template=seed_template)
        run_store = InMemoryRunStore()
        hitl_store = InMemoryHitlStore(session_repo=session_repo, run_store=run_store)
        app.dependency_overrides[get_session_repository] = lambda: session_repo
        app.dependency_overrides[get_run_store] = lambda: run_store
        app.dependency_overrides[get_hitl_store] = lambda: hitl_store

    runners_by_mode = {
        "auto": DeterministicAgentRunner(llm_adapter=LLMAdapter(config=llm_cfg)),
        "gemini": DeterministicAgentRunner(
            llm_adapter=LLMAdapter(config=replace(llm_cfg, llm_api_key="", force_safe_mode=False))
        ),
        "deepseek": DeterministicAgentRunner(
            llm_adapter=LLMAdapter(config=replace(llm_cfg, gemini_api_key="", force_safe_mode=False))
        ),
        "safe-mode": DeterministicAgentRunner(
            llm_adapter=LLMAdapter(config=replace(llm_cfg, force_safe_mode=True))
        ),
    }

    def playground_agent_runner(
        x_playground_engine: Annotated[str | None, Header(alias="X-Playground-Engine")] = None,
    ) -> AgentRunner:
        if force_safe_mode:
            return runners_by_mode["safe-mode"]
        key = (x_playground_engine or "auto").strip().lower()
        return runners_by_mode.get(key, runners_by_mode["auto"])

    app.dependency_overrides[get_agent_runner] = playground_agent_runner

    @app.get("/", include_in_schema=False, response_class=HTMLResponse)
    def serve_wireframe_ui() -> HTMLResponse:
        return HTMLResponse(content=UI_FILE.read_text(encoding="utf-8"))

    @app.get("/_playground/info", include_in_schema=False)
    def playground_info() -> dict[str, Any]:
        return {
            "db_mode": db_mode,
            "cooldown_seconds": playground_settings.agent_cooldown_seconds,
            "llm_status": resolve_llm_status(llm_cfg),
        }

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Jalankan server Wireframe Playground PACE.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--in-memory", action="store_true", help="Paksa penyimpanan in-memory (tanpa Supabase).")
    parser.add_argument("--safe-mode", action="store_true", help="Paksa FORCE_SAFE_MODE=true tanpa panggilan LLM.")
    parser.add_argument("--cooldown", type=int, default=2, help="Cooldown antar run agen dalam detik (default: 2).")
    parser.add_argument("--orders", type=int, default=20, help="Jumlah order dummy di mode in-memory (default: 20).")
    parser.add_argument("--machines", type=int, default=2, help="Jumlah mesin dummy di mode in-memory (default: 2).")
    args = parser.parse_args()

    app = build_playground_app(
        in_memory=args.in_memory,
        cooldown_seconds=args.cooldown,
        force_safe_mode=args.safe_mode,
        order_count=args.orders,
        machine_count=args.machines,
    )
    print(f"PACE Wireframe Playground aktif di http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
