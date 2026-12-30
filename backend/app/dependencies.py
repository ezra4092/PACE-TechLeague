"""FastAPI dependencies: isolasi `session_id`, repositori DB, dan cooldown agen."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Header, Query

from app.config import Settings, get_settings, load_backend_env
from app.db import InvalidSessionIdError, SessionRepository, SupabaseSessionRepository
from app.schemas import RunStartRequest
from app.services.agent_runner import (
    AgentRunner,
    DeterministicAgentRunner,
    create_agent_runner_from_env,
)
from app.services.hitl_store import HitlStore, SupabaseHitlStore
from app.services.run_store import RunStore, SupabaseRunStore


class MissingSessionIdError(Exception):
    """`session_id` tidak dikirim di header maupun query."""


class SessionMismatchError(Exception):
    """`session_id` pada header `X-Session-Id` dan query berbeda."""


class CooldownExceededError(Exception):
    """Eksekusi agen masih berada di dalam jendela cooldown sesi."""

    def __init__(self, *, session_id: str, retry_after_seconds: int, cooldown_seconds: int) -> None:
        self.session_id = session_id
        self.retry_after_seconds = retry_after_seconds
        self.cooldown_seconds = cooldown_seconds
        super().__init__(
            f"Rate limit cooldown aktif untuk sesi {session_id}. Coba lagi dalam {retry_after_seconds} detik."
        )


def resolve_session_id(
    x_session_id: Annotated[str | None, Header(alias="X-Session-Id")] = None,
    session_id: Annotated[str | None, Query(description="ID sesi demo terisolasi")] = None,
) -> str:
    """Ambil dan validasi `session_id` dari header `X-Session-Id` atau query `session_id`."""
    header_val = x_session_id.strip() if x_session_id is not None else ""
    query_val = session_id.strip() if session_id is not None else ""

    if header_val and query_val and header_val != query_val:
        raise SessionMismatchError("session_id pada header X-Session-Id dan query parameter tidak cocok.")

    resolved = header_val or query_val
    if not resolved:
        raise MissingSessionIdError("session_id wajib dikirim melalui header X-Session-Id atau query parameter session_id.")

    if len(resolved) > 128 or any(ch.isspace() for ch in resolved):
        raise InvalidSessionIdError("Format session_id tidak valid (maks. 128 karakter tanpa spasi).")
    return resolved


@lru_cache(maxsize=1)
def _default_repository() -> SupabaseSessionRepository:
    return SupabaseSessionRepository()


def get_session_repository() -> SessionRepository:
    """Dependency penyedia repositori Supabase (mudah di-override di unit test)."""
    return _default_repository()


@lru_cache(maxsize=1)
def _default_run_store() -> SupabaseRunStore:
    return SupabaseRunStore()


def get_run_store() -> RunStore:
    """Dependency penyedia store siklus `agent_runs`, `agent_tool_logs`, & `simulations`."""
    return _default_run_store()


@lru_cache(maxsize=1)
def _default_agent_runner() -> DeterministicAgentRunner:
    load_backend_env()
    return create_agent_runner_from_env()


def get_agent_runner() -> AgentRunner:
    """Dependency penyedia async runner agen Fase 1."""
    return _default_agent_runner()


@lru_cache(maxsize=1)
def _default_hitl_store() -> SupabaseHitlStore:
    return SupabaseHitlStore()


def get_hitl_store() -> HitlStore:
    """Dependency penyedia repositori HITL (`approve`, `reject`) dan `outbox_items`."""
    return _default_hitl_store()


def _as_utc(value: datetime | str) -> datetime:
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        parsed = value
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def compute_cooldown_remaining(
    last_agent_run_at: datetime | str | None,
    cooldown_seconds: int,
    now: datetime | None = None,
) -> int:
    """Hitung sisa waktu tunggu (detik bulat ke atas) berdasarkan `last_agent_run_at`."""
    if last_agent_run_at is None or cooldown_seconds <= 0:
        return 0
    current = _as_utc(now or datetime.now(timezone.utc))
    previous = _as_utc(last_agent_run_at)
    elapsed = (current - previous).total_seconds()
    if elapsed >= cooldown_seconds:
        return 0
    if elapsed < 0:
        return cooldown_seconds
    return max(1, math.ceil(cooldown_seconds - elapsed))


def check_session_cooldown(
    repo: SessionRepository,
    session_id: str,
    *,
    cooldown_seconds: int,
) -> int:
    """Periksa apakah `session_id` masih terkena cooldown; lempar `CooldownExceededError` jika ya."""
    last_run_at, current_time = repo.get_last_agent_run_at(session_id)
    remaining = compute_cooldown_remaining(last_run_at, cooldown_seconds, now=current_time)
    if remaining > 0:
        raise CooldownExceededError(
            session_id=session_id,
            retry_after_seconds=remaining,
            cooldown_seconds=cooldown_seconds,
        )
    return 0


def require_agent_cooldown(
    session_id: str = Depends(resolve_session_id),
    repo: SessionRepository = Depends(get_session_repository),
    settings: Settings = Depends(get_settings),
) -> str:
    """FastAPI dependency cooldown per `session_id` siap dipasang pada endpoint eksekusi agen."""
    check_session_cooldown(repo, session_id, cooldown_seconds=settings.agent_cooldown_seconds)
    return session_id


def resolve_any_session_id(
    *,
    x_session_id: str | None = None,
    query_session_id: str | None = None,
    body_session_id: str | None = None,
) -> str:
    """Validasi `session_id` yang bisa berasal dari header `X-Session-Id`, query, atau body."""
    header_val = x_session_id.strip() if x_session_id is not None else ""
    query_val = query_session_id.strip() if query_session_id is not None else ""
    body_val = body_session_id.strip() if body_session_id is not None else ""

    provided = [val for val in (header_val, query_val, body_val) if val]
    if len(set(provided)) > 1:
        raise SessionMismatchError(
            "session_id pada header X-Session-Id, query parameter, dan body harus sama."
        )
    if not provided:
        raise MissingSessionIdError(
            "session_id wajib dikirim melalui header X-Session-Id, query parameter, atau body."
        )
    resolved = provided[0]
    if len(resolved) > 128 or any(ch.isspace() for ch in resolved):
        raise InvalidSessionIdError("Format session_id tidak valid (maks. 128 karakter tanpa spasi).")
    return resolved


def resolve_run_start_session_id(
    payload: RunStartRequest,
    x_session_id: Annotated[str | None, Header(alias="X-Session-Id")] = None,
    session_id: Annotated[str | None, Query(description="ID sesi demo terisolasi")] = None,
) -> str:
    """Ambil dan validasi `session_id` untuk `POST /runs/start` dari header, query, atau body."""
    return resolve_any_session_id(
        x_session_id=x_session_id,
        query_session_id=session_id,
        body_session_id=payload.session_id,
    )


def acquire_agent_cooldown_slot(
    session_id: str = Depends(resolve_session_id),
    repo: SessionRepository = Depends(get_session_repository),
    settings: Settings = Depends(get_settings),
) -> str:
    """Dependency atomik: cek cooldown dan catat `last_agent_run_at = NOW()` saat eksekusi agen dimulai."""
    allowed, last_run_at, current_time = repo.mark_agent_run_started(
        session_id,
        settings.agent_cooldown_seconds,
    )
    if not allowed:
        remaining = compute_cooldown_remaining(
            last_run_at,
            settings.agent_cooldown_seconds,
            now=current_time,
        )
        raise CooldownExceededError(
            session_id=session_id,
            retry_after_seconds=max(1, remaining),
            cooldown_seconds=settings.agent_cooldown_seconds,
        )
    return session_id


def acquire_run_start_cooldown(
    session_id: str = Depends(resolve_run_start_session_id),
    repo: SessionRepository = Depends(get_session_repository),
    settings: Settings = Depends(get_settings),
) -> str:
    """Dependency cooldown khusus `POST /runs/start` berbasis `demo_sessions.last_agent_run_at`."""
    allowed, last_run_at, current_time = repo.mark_agent_run_started(
        session_id,
        settings.agent_cooldown_seconds,
    )
    if not allowed:
        remaining = compute_cooldown_remaining(
            last_run_at,
            settings.agent_cooldown_seconds,
            now=current_time,
        )
        raise CooldownExceededError(
            session_id=session_id,
            retry_after_seconds=max(1, remaining),
            cooldown_seconds=settings.agent_cooldown_seconds,
        )
    return session_id
