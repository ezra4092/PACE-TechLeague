"""Entry point FastAPI backend PACE."""

from __future__ import annotations

import asyncio
import functools
import json
import time
import uuid
from typing import Annotated, Any, AsyncIterator

import anyio
from fastapi import Body, Depends, FastAPI, Header, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings, get_settings
from app.db import DatabaseError, InvalidSessionIdError, SessionRepository, WorkspacePatchError
from app.dependencies import (
    CooldownExceededError,
    MissingSessionIdError,
    SessionMismatchError,
    acquire_run_start_cooldown,
    compute_cooldown_remaining,
    get_agent_runner,
    get_hitl_store,
    get_run_store,
    get_session_repository,
    resolve_any_session_id,
    resolve_session_id,
)
from app.schemas import (
    ApproveRunRequest,
    ApproveRunResponse,
    CooldownErrorResponse,
    DashboardResponse,
    ErrorResponse,
    HealthResponse,
    OutboxListResponse,
    RejectRunRequest,
    RejectRunResponse,
    RunStartRequest,
    WorkspacePatchRequest,
)
from app.services.agent_runner import AgentProposalEvent, AgentRunner, AgentStepEvent
from app.services.dashboard_service import build_dashboard_response
from app.services.hitl_store import (
    HitlBadRequestError,
    HitlConflictError,
    HitlResourceNotFoundError,
    HitlStore,
)
from app.services.llm_adapter import LLMConfig, resolve_llm_status
from app.services.run_store import RunStore
from app.services.spk_pdf import build_spk_filename, render_spk_pdf

MAX_AGENT_STEPS = 6


def _format_sse_event(event_name: str, data: dict[str, Any]) -> str:
    encoded = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event_name}\ndata: {encoded}\n\n"


def _safe_error_message(exc: Exception) -> str:
    if isinstance(exc, (DatabaseError, InvalidSessionIdError)):
        return str(exc)
    return "Terjadi kesalahan saat menjalankan simulasi agen."


class ResetDemoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str | None = Field(default=None, min_length=1, max_length=128)


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title=settings.app_title,
        version=settings.app_version,
        description="Backend API PACE: health check Supabase, dashboard terisolasi sesi, reset demo, dan cooldown.",
    )

    allow_credentials = "*" not in settings.allowed_origins
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition", "Retry-After"],
    )

    @application.exception_handler(MissingSessionIdError)
    @application.exception_handler(SessionMismatchError)
    @application.exception_handler(InvalidSessionIdError)
    @application.exception_handler(WorkspacePatchError)
    @application.exception_handler(HitlBadRequestError)
    async def handle_bad_session_id(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.exception_handler(HitlResourceNotFoundError)
    async def handle_hitl_not_found(_request: Request, exc: HitlResourceNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @application.exception_handler(HitlConflictError)
    async def handle_hitl_conflict(_request: Request, exc: HitlConflictError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @application.exception_handler(CooldownExceededError)
    async def handle_cooldown_exceeded(_request: Request, exc: CooldownExceededError) -> JSONResponse:
        payload = CooldownErrorResponse(
            detail=str(exc),
            retry_after_seconds=exc.retry_after_seconds,
            retry_after=exc.retry_after_seconds,
            cooldown_seconds=exc.cooldown_seconds,
            session_id=exc.session_id,
        )
        return JSONResponse(
            status_code=429,
            content=payload.model_dump(),
            headers={"Retry-After": str(exc.retry_after_seconds)},
        )

    @application.exception_handler(DatabaseError)
    async def handle_database_error(_request: Request, exc: DatabaseError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    @application.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": "Terjadi kesalahan internal pada server."},
        )

    @application.get(
        "/health",
        response_model=HealthResponse,
        responses={500: {"model": ErrorResponse}},
        tags=["System"],
    )
    def health_check(
        repo: SessionRepository = Depends(get_session_repository),
        app_settings: Settings = Depends(get_settings),
    ) -> HealthResponse:
        """Pastikan server hidup dan koneksi Supabase PostgreSQL aktif (`SELECT 1`)."""
        started = time.perf_counter()
        result = repo.ping()
        latency_ms = max(0, int((time.perf_counter() - started) * 1000))
        llm_info = resolve_llm_status(
            LLMConfig(
                gemini_api_key=app_settings.gemini_api_key,
                gemini_model=app_settings.gemini_model,
                gemini_timeout_seconds=app_settings.gemini_timeout_seconds,
                llm_base_url=app_settings.llm_base_url,
                llm_api_key=app_settings.llm_api_key,
                llm_model=app_settings.llm_model,
                llm_timeout_seconds=app_settings.llm_timeout_seconds,
                force_safe_mode=app_settings.force_safe_mode,
            )
        )
        return HealthResponse(
            status="ok",
            database="connected",
            select_result=result,
            db_latency_ms=latency_ms,
            llm_mode=llm_info["llm_mode"],
            force_safe_mode=llm_info["force_safe_mode"],
            active_model=llm_info["active_model"],
        )

    @application.get(
        "/dashboard",
        response_model=DashboardResponse,
        responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["Dashboard"],
    )
    def get_dashboard(
        session_id: str = Depends(resolve_session_id),
        repo: SessionRepository = Depends(get_session_repository),
        app_settings: Settings = Depends(get_settings),
    ) -> DashboardResponse:
        """Ambil state dashboard terisolasi per `session_id` (auto-seed bila belum terdaftar)."""
        raw_state, seeded = repo.get_or_create_dashboard(session_id)
        retry_after = compute_cooldown_remaining(
            raw_state.get("last_agent_run_at"),
            app_settings.agent_cooldown_seconds,
            now=raw_state.get("_current_time"),
        )
        return build_dashboard_response(
            raw_state,
            session_id=session_id,
            cooldown_seconds=app_settings.agent_cooldown_seconds,
            retry_after_seconds=retry_after,
            seeded=seeded,
        )

    @application.get(
        "/api/workspace",
        response_model=DashboardResponse,
        responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["Workspace"],
    )
    def get_workspace(
        session_id: str = Depends(resolve_session_id),
        repo: SessionRepository = Depends(get_session_repository),
        app_settings: Settings = Depends(get_settings),
    ) -> DashboardResponse:
        """Baca workspace terisolasi per `session_id` (kontrak PRD v2.1 §3.4)."""
        return get_dashboard(session_id=session_id, repo=repo, app_settings=app_settings)

    @application.patch(
        "/api/workspace",
        response_model=DashboardResponse,
        responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["Workspace"],
    )
    def patch_workspace(
        payload: WorkspacePatchRequest,
        session_id: str = Depends(resolve_session_id),
        repo: SessionRepository = Depends(get_session_repository),
        app_settings: Settings = Depends(get_settings),
    ) -> DashboardResponse:
        """CRUD mini workspace terisolasi per `session_id` (mesin, stok bahan, lock/edit/hapus order)."""
        raw_state = repo.patch_workspace(session_id, payload.model_dump(exclude_none=True))
        retry_after = compute_cooldown_remaining(
            raw_state.get("last_agent_run_at"),
            app_settings.agent_cooldown_seconds,
            now=raw_state.get("_current_time"),
        )
        return build_dashboard_response(
            raw_state,
            session_id=session_id,
            cooldown_seconds=app_settings.agent_cooldown_seconds,
            retry_after_seconds=retry_after,
            seeded=False,
        )

    @application.post(
        "/demo/reset",
        response_model=DashboardResponse,
        responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["Dashboard"],
    )
    def reset_demo(
        x_session_id: Annotated[str | None, Header(alias="X-Session-Id")] = None,
        session_id: Annotated[str | None, Query(description="ID sesi demo yang direset")] = None,
        payload: Annotated[ResetDemoRequest | None, Body()] = None,
        repo: SessionRepository = Depends(get_session_repository),
        app_settings: Settings = Depends(get_settings),
    ) -> DashboardResponse:
        """Reset data demo khusus `session_id` terkait lewat `seed_or_reset_demo_session`."""
        body_session = payload.session_id if payload is not None else None
        if body_session is not None:
            body_clean = body_session.strip()
            if (x_session_id and x_session_id.strip() != body_clean) or (
                session_id and session_id.strip() != body_clean
            ):
                raise SessionMismatchError(
                    "session_id pada body tidak cocok dengan header X-Session-Id atau query parameter."
                )
            resolved_id = resolve_session_id(x_session_id=x_session_id, session_id=session_id or body_clean)
        else:
            resolved_id = resolve_session_id(x_session_id=x_session_id, session_id=session_id)

        raw_state = repo.reset_session(resolved_id)
        retry_after = compute_cooldown_remaining(
            raw_state.get("last_agent_run_at"),
            app_settings.agent_cooldown_seconds,
            now=raw_state.get("_current_time"),
        )
        return build_dashboard_response(
            raw_state,
            session_id=resolved_id,
            cooldown_seconds=app_settings.agent_cooldown_seconds,
            retry_after_seconds=retry_after,
            seeded=True,
        )

    @application.post(
        "/api/workspace/reset",
        response_model=DashboardResponse,
        responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["Workspace"],
    )
    def reset_workspace(
        x_session_id: Annotated[str | None, Header(alias="X-Session-Id")] = None,
        session_id: Annotated[str | None, Query(description="ID sesi demo yang direset")] = None,
        payload: Annotated[ResetDemoRequest | None, Body()] = None,
        repo: SessionRepository = Depends(get_session_repository),
        app_settings: Settings = Depends(get_settings),
    ) -> DashboardResponse:
        """Reset Demo 1-klik per `session_id` tanpa menghapus `last_agent_run_at` (PRD v2.1 §3.4)."""
        return reset_demo(
            x_session_id=x_session_id,
            session_id=session_id,
            payload=payload,
            repo=repo,
            app_settings=app_settings,
        )

    @application.post(
        "/runs/start",
        responses={
            200: {"content": {"text/event-stream": {}}, "description": "Aliran progres agen via SSE"},
            400: {"model": ErrorResponse},
            422: {"description": "Payload tidak valid"},
            429: {"model": CooldownErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["Agent Runs"],
    )
    async def start_agent_run(
        payload: RunStartRequest,
        session_id: str = Depends(acquire_run_start_cooldown),
        session_repo: SessionRepository = Depends(get_session_repository),
        run_store: RunStore = Depends(get_run_store),
        runner: AgentRunner = Depends(get_agent_runner),
        app_settings: Settings = Depends(get_settings),
    ) -> StreamingResponse:
        """Mulai eksekusi agen Fase 1 secara streaming SSE dan simpan seluruh log ke Supabase."""
        run_id = str(uuid.uuid4())
        raw_state, _seeded = await anyio.to_thread.run_sync(
            session_repo.get_or_create_dashboard,
            session_id,
        )
        before_snapshot = build_dashboard_response(
            raw_state,
            session_id=session_id,
            cooldown_seconds=app_settings.agent_cooldown_seconds,
        ).model_dump(mode="json")

        prompt_text = (
            payload.natural_language_prompt
            or str(payload.trigger_payload.get("raw_instruction") or payload.trigger_payload.get("instruction") or "")
            or str((payload.admin_constraints or {}).get("raw_instruction") or "")
        )

        created_run = await anyio.to_thread.run_sync(
            functools.partial(
                run_store.create_run,
                run_id=run_id,
                session_id=session_id,
                trigger_type=payload.trigger_type,
                trigger_payload=payload.trigger_payload,
                admin_constraints=payload.admin_constraints,
                parent_run_id=payload.parent_run_id,
                before_snapshot=before_snapshot,
                natural_language_prompt=prompt_text,
                webhook_url=payload.webhook_url,
                max_steps=MAX_AGENT_STEPS,
            )
        )
        run_started_payload = {
            "run_id": run_id,
            "session_id": session_id,
            "status": "RUNNING",
            "trigger_type": payload.trigger_type,
            "parent_run_id": payload.parent_run_id,
            "max_steps": MAX_AGENT_STEPS,
            "started_at": created_run.get("started_at"),
        }

        async def event_stream() -> AsyncIterator[str]:
            steps_used = 0
            completed = False
            try:
                yield _format_sse_event("run_started", run_started_payload)
                await asyncio.sleep(0)

                proposal_event: AgentProposalEvent | None = None
                async for item in runner.stream_phase1(
                    run_id=run_id,
                    session_id=session_id,
                    state=raw_state,
                    trigger_type=payload.trigger_type,
                    trigger_payload=payload.trigger_payload,
                    admin_constraints=payload.admin_constraints,
                    natural_language_prompt=prompt_text,
                    max_steps=MAX_AGENT_STEPS,
                ):
                    if isinstance(item, AgentStepEvent):
                        if item.step_number > MAX_AGENT_STEPS:
                            raise RuntimeError("Langkah agen melebihi batas max_steps.")
                        saved_log = await anyio.to_thread.run_sync(
                            functools.partial(
                                run_store.append_tool_log,
                                run_id=run_id,
                                log_entry=item.to_log_dict(),
                            )
                        )
                        steps_used = int(saved_log["step_number"])
                        yield _format_sse_event("step_log", saved_log)
                        await asyncio.sleep(0)
                    elif isinstance(item, AgentProposalEvent):
                        proposal_event = item

                if proposal_event is None:
                    raise RuntimeError("Runner agen selesai tanpa menghasilkan proposal simulasi.")

                saved_sims = await anyio.to_thread.run_sync(
                    functools.partial(
                        run_store.save_simulations,
                        run_id=run_id,
                        session_id=session_id,
                        result=proposal_event.optimizer_result,
                        state=raw_state,
                        is_relaxed=proposal_event.is_relaxed,
                        draft_messages=proposal_event.draft_messages,
                    )
                )
                draft_by_sim_id = {
                    row["simulation_id"]: row.get("draft_customer_message")
                    for row in saved_sims
                }

                opt_result = proposal_event.optimizer_result
                await anyio.to_thread.run_sync(
                    functools.partial(
                        run_store.complete_run,
                        run_id=run_id,
                        steps_used=steps_used,
                        parsed_constraints=proposal_event.parsed_constraints,
                        recommendation=opt_result.get("recommended_option_code"),
                        relaxation_note=proposal_event.relaxation_note,
                        execution_mode=proposal_event.execution_mode,
                        engine=proposal_event.engine,
                        model_id=proposal_event.model_id,
                    )
                )

                proposals_payload = [
                    {
                        **opt,
                        "is_relaxed": proposal_event.is_relaxed,
                        "draft_customer_message": draft_by_sim_id.get(
                            opt["simulation_id"],
                            proposal_event.draft_messages.get(opt["option_code"]),
                        ),
                    }
                    for opt in (opt_result.get("options") or [])
                ]

                completed = True
                yield _format_sse_event(
                    "hitl_ready",
                    {
                        "run_id": run_id,
                        "session_id": session_id,
                        "status": "AWAITING_APPROVAL",
                        "optimizer_status": opt_result.get("status"),
                        "steps_used": steps_used,
                        "execution_mode": proposal_event.execution_mode,
                        "engine": proposal_event.engine,
                        "model_id": proposal_event.model_id,
                        "recommendation": opt_result.get("recommended_option_code"),
                        "recommended_reason": opt_result.get("recommended_reason"),
                        "relaxation_note": proposal_event.relaxation_note,
                        "conflicts": opt_result.get("conflicts") or [],
                        "baseline_schedule": opt_result.get("baseline_schedule") or [],
                        "proposals": proposals_payload,
                    },
                )
                await asyncio.sleep(0)
                yield _format_sse_event(
                    "done",
                    {
                        "run_id": run_id,
                        "session_id": session_id,
                        "status": "AWAITING_APPROVAL",
                        "steps_used": steps_used,
                        "execution_mode": proposal_event.execution_mode,
                    },
                )
                await asyncio.sleep(0)
            except Exception as exc:
                safe_msg = _safe_error_message(exc)
                try:
                    await anyio.to_thread.run_sync(
                        functools.partial(
                            run_store.fail_run,
                            run_id=run_id,
                            error_message=safe_msg,
                            steps_used=steps_used,
                        )
                    )
                except Exception:
                    pass
                completed = True
                yield _format_sse_event(
                    "error",
                    {
                        "run_id": run_id,
                        "session_id": session_id,
                        "status": "FAILED",
                        "error_message": safe_msg,
                    },
                )
                await asyncio.sleep(0)
                yield _format_sse_event(
                    "done",
                    {
                        "run_id": run_id,
                        "session_id": session_id,
                        "status": "FAILED",
                        "steps_used": steps_used,
                    },
                )
                await asyncio.sleep(0)
            finally:
                if not completed:
                    try:
                        run_store.fail_run(
                            run_id=run_id,
                            error_message="Koneksi stream SSE diputus oleh client sebelum selesai.",
                            steps_used=steps_used,
                        )
                    except Exception:
                        pass

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.post(
        "/runs/{run_id}/approve",
        response_model=ApproveRunResponse,
        responses={
            400: {"model": ErrorResponse},
            404: {"model": ErrorResponse},
            409: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["HITL"],
    )
    def approve_agent_run(
        run_id: str,
        payload: ApproveRunRequest,
        x_session_id: Annotated[str | None, Header(alias="X-Session-Id")] = None,
        session_id: Annotated[str | None, Query(description="ID sesi demo terisolasi")] = None,
        hitl_store: HitlStore = Depends(get_hitl_store),
        app_settings: Settings = Depends(get_settings),
    ) -> ApproveRunResponse:
        """Setujui satu opsi simulasi secara atomik (komit jadwal ke `orders` & tulis `outbox_items`)."""
        if payload.approved is False:
            raise HitlBadRequestError("Gunakan endpoint POST /runs/{run_id}/reject untuk penolakan.")
        resolved_session_id = resolve_any_session_id(
            x_session_id=x_session_id,
            query_session_id=session_id,
            body_session_id=payload.session_id,
        )
        result = hitl_store.approve_run(
            run_id=run_id.strip(),
            session_id=resolved_session_id,
            simulation_id=payload.simulation_id.strip(),
            edited_customer_message=payload.edited_customer_message,
            webhook_url=payload.webhook_url or app_settings.default_webhook_url or None,
        )
        return ApproveRunResponse(**result)

    @application.post(
        "/runs/{run_id}/reject",
        response_model=RejectRunResponse,
        responses={
            400: {"model": ErrorResponse},
            404: {"model": ErrorResponse},
            409: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["HITL"],
    )
    def reject_agent_run(
        run_id: str,
        payload: Annotated[RejectRunRequest | None, Body()] = None,
        x_session_id: Annotated[str | None, Header(alias="X-Session-Id")] = None,
        session_id: Annotated[str | None, Query(description="ID sesi demo terisolasi")] = None,
        hitl_store: HitlStore = Depends(get_hitl_store),
    ) -> RejectRunResponse:
        """Tolak opsi simulasi saat ini, tandai `REJECTED`, dan kembalikan info rerun (`parent_run_id`)."""
        body = payload or RejectRunRequest()
        if body.approved is True:
            raise HitlBadRequestError("Gunakan endpoint POST /runs/{run_id}/approve untuk persetujuan.")
        resolved_session_id = resolve_any_session_id(
            x_session_id=x_session_id,
            query_session_id=session_id,
            body_session_id=body.session_id,
        )
        feedback = body.rejection_feedback or body.rejection_reason
        constraints = body.new_constraints if body.new_constraints is not None else body.admin_constraints
        result = hitl_store.reject_run(
            run_id=run_id.strip(),
            session_id=resolved_session_id,
            rejection_feedback=feedback,
            new_constraints=constraints,
        )
        return RejectRunResponse(**result)

    @application.get(
        "/outbox",
        response_model=OutboxListResponse,
        responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["Outbox"],
    )
    def list_outbox_items(
        session_id: str = Depends(resolve_session_id),
        run_id: Annotated[str | None, Query(description="Filter opsional berdasarkan run_id")] = None,
        item_type: Annotated[str | None, Query(description="Filter opsional tipe outbox")] = None,
        hitl_store: HitlStore = Depends(get_hitl_store),
    ) -> OutboxListResponse:
        """Ambil daftar `outbox_items` terisolasi per `session_id`."""
        items = hitl_store.list_outbox(
            session_id=session_id,
            run_id=run_id.strip() if run_id and run_id.strip() else None,
            item_type=item_type.strip() if item_type and item_type.strip() else None,
        )
        return OutboxListResponse(session_id=session_id, total=len(items), items=items)

    @application.get(
        "/outbox/{item_id}/pdf",
        responses={
            200: {"content": {"application/pdf": {}}, "description": "Berkas PDF SPK Sub-Vendor"},
            400: {"model": ErrorResponse},
            404: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["Outbox"],
    )
    def download_spk_pdf(
        item_id: str,
        session_id: str = Depends(resolve_session_id),
        hitl_store: HitlStore = Depends(get_hitl_store),
    ) -> Response:
        """Render & unduh PDF SPK Sub-Vendor on-the-fly dari `outbox_items.payload_json`."""
        item = hitl_store.get_outbox_item(session_id=session_id, item_id=item_id.strip())
        if item is None:
            raise HitlResourceNotFoundError("Item outbox tidak ditemukan untuk session_id ini.")
        if item.get("item_type") != "SPK_SUBVENDOR":
            raise HitlBadRequestError("Item outbox bukan bertipe SPK_SUBVENDOR sehingga tidak memiliki PDF SPK.")

        pdf_bytes = render_spk_pdf(
            item.get("payload_json") or {},
            document_number=item.get("document_number"),
        )
        filename = build_spk_filename(item.get("document_number"), item_id)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return application


app = create_app()
