"""Konfigurasi environment backend PACE tanpa kredensial hardcoded (PRD v2.1)."""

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


def _parse_float(name: str, default: float, *, minimum: float = 0.5) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


def _parse_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "ya", "on"}


def _parse_cors_origins(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return ["*"]
    origins: list[str] = []
    for item in raw.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        origins.append(cleaned if cleaned == "*" else cleaned.rstrip("/"))
    return origins or ["*"]


@dataclass(frozen=True)
class Settings:
    """Konfigurasi runtime aplikasi yang dibaca dari environment."""

    database_url: str
    agent_cooldown_seconds: int
    cors_origins: list[str]
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_timeout_seconds: float = 5.0
    llm_base_url: str = "https://api.modeluxai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-v4.1-flash"
    llm_timeout_seconds: float = 12.0
    force_safe_mode: bool = False
    default_webhook_url: str = ""
    app_title: str = "PACE Backend API"
    app_version: str = "2.1.0"

    @property
    def allowed_origins(self) -> list[str]:
        return self.cors_origins


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_backend_env()
    origins_raw = os.getenv("ALLOWED_ORIGINS")
    if not origins_raw or not origins_raw.strip():
        origins_raw = os.getenv("CORS_ORIGINS")

    return Settings(
        database_url=os.getenv("DATABASE_URL", "").strip(),
        agent_cooldown_seconds=_parse_int("AGENT_COOLDOWN_SECONDS", 12, minimum=1),
        cors_origins=_parse_cors_origins(origins_raw),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        gemini_timeout_seconds=_parse_float("GEMINI_TIMEOUT_SECONDS", 5.0),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.modeluxai.com/v1").strip().rstrip("/"),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "deepseek-v4.1-flash").strip() or "deepseek-v4.1-flash",
        llm_timeout_seconds=_parse_float("LLM_TIMEOUT_SECONDS", 12.0),
        force_safe_mode=_parse_bool("FORCE_SAFE_MODE", False),
        default_webhook_url=os.getenv("DEFAULT_WEBHOOK_URL", "").strip(),
    )
