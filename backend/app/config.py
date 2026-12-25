"""Konfigurasi environment backend PACE tanpa kredensial hardcoded."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parents[1]


def load_backend_env() -> None:
    """Muat `backend/.env` bila ada tanpa menimpa environment variable sistem."""
    env_file = BACKEND_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)


def _parse_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _parse_cors_origins(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return ["*"]
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["*"]


@dataclass(frozen=True)
class Settings:
    """Konfigurasi runtime aplikasi yang dibaca dari environment."""

    database_url: str
    agent_cooldown_seconds: int
    cors_origins: list[str]
    app_title: str = "PACE Backend API"
    app_version: str = "2.1.0"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_backend_env()
    return Settings(
        database_url=os.getenv("DATABASE_URL", "").strip(),
        agent_cooldown_seconds=_parse_int("AGENT_COOLDOWN_SECONDS", 12, minimum=1),
        cors_origins=_parse_cors_origins(os.getenv("CORS_ORIGINS")),
    )
