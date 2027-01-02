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
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import uvicorn

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings, load_backend_env  # noqa: E402
from app.db import InMemorySessionRepository  # noqa: E402
from app.dependencies import (  # noqa: E402
    get_agent_runner,
    get_hitl_store,
    get_run_store,
    get_session_repository,
)
from app.main import create_app  # noqa: E402
from app.services.agent_runner import DeterministicAgentRunner, create_agent_runner_from_env  # noqa: E402
from app.services.hitl_store import InMemoryHitlStore  # noqa: E402
from app.services.llm_adapter import LLMAdapter, LLMConfig, resolve_llm_status  # noqa: E402
from app.services.run_store import InMemoryRunStore  # noqa: E402

UI_FILE = Path(__file__).resolve().parent / "wireframe_ui.html"


def _is_placeholder_db_url(url: str) -> bool:
    cleaned = (url or "").strip().lower()
    return not cleaned or "<project-ref>" in cleaned or "<db-password>" in cleaned or "project_ref" in cleaned


def build_playground_app(
    *,
    in_memory: bool = False,
    cooldown_seconds: int = 2,
    force_safe_mode: bool = False,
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
        session_repo = InMemorySessionRepository()
        run_store = InMemoryRunStore()
        hitl_store = InMemoryHitlStore(session_repo=session_repo, run_store=run_store)
        app.dependency_overrides[get_session_repository] = lambda: session_repo
        app.dependency_overrides[get_run_store] = lambda: run_store
        app.dependency_overrides[get_hitl_store] = lambda: hitl_store

    if force_safe_mode:
        runner = DeterministicAgentRunner(llm_adapter=LLMAdapter(config=llm_cfg))
    else:
        runner = create_agent_runner_from_env()
    app.dependency_overrides[get_agent_runner] = lambda: runner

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
    args = parser.parse_args()

    app = build_playground_app(
        in_memory=args.in_memory,
        cooldown_seconds=args.cooldown,
        force_safe_mode=args.safe_mode,
    )
    print(f"PACE Wireframe Playground aktif di http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
