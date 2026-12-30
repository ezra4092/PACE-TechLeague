"""Skema Pydantic request/response REST API PACE (di luar kontrak internal agen)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.contracts import IncidentType, TracePhase

OrderSlaStatus = Literal["ON_TRACK", "AT_RISK", "LATE"]
MaterialStockStatus = Literal["AVAILABLE", "LOW_STOCK", "SHORTAGE"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    database: Literal["connected"] = "connected"
    select_result: int = 1
    db_latency_ms: int = 0
    llm_mode: Literal["GEMINI", "DEEPSEEK", "SAFE_MODE_FALLBACK"] = "SAFE_MODE_FALLBACK"
    force_safe_mode: bool = False
    active_model: str | None = None


class MachineState(BaseModel):
    model_config = ConfigDict(extra="allow")

    code: str
    name: str | None = None
    status: str = "ACTIVE"
    down_from: int | None = None
    down_until: int | None = None


class SubVendorState(BaseModel):
    model_config = ConfigDict(extra="allow")

    code: str
    name: str | None = None
    extra_cost_per_order_idr: int = 0
    extra_cost_per_hour_idr: int = 0
    daily_capacity_minutes: int = 480
    lead_time_minutes: int = 120


class MaterialState(BaseModel):
    model_config = ConfigDict(extra="allow")

    code: str
    name: str | None = None
    kind: str | None = None
    unit: str | None = None
    stock_qty: float = 0
    min_stock_threshold: float = 0
    cost_per_unit_idr: int = 0
    status: MaterialStockStatus = "AVAILABLE"
    needed_qty: float = 0
    remaining_qty: float = 0


class OrderState(BaseModel):
    model_config = ConfigDict(extra="allow")

    code: str
    channel: str | None = None
    product_code: str | None = None
    qty: int = 1
    machine_code: str | None = None
    duration_minutes: int = 0
    sla_deadline_minute: int = 720
    value_idr: int = 0
    estimated_margin_idr: int = 0
    margin_floor_idr: int = 0
    scheduled_start: int | None = None
    scheduled_end: int | None = None
    status: OrderSlaStatus = "ON_TRACK"
    slack_minutes: int = 0
    risk_reasons: list[str] = Field(default_factory=list)
    is_rush: bool = False
    is_locked: bool = False


class DashboardKpi(BaseModel):
    total_orders: int = 0
    on_track_count: int = 0
    at_risk_count: int = 0
    late_count: int = 0
    total_estimated_margin_idr: int = 0
    low_stock_materials_count: int = 0


class DashboardResponse(BaseModel):
    session_id: str
    baseline_clock: str
    horizon_minutes: int = 720
    machines: list[MachineState]
    orders: list[OrderState]
    materials: list[MaterialState]
    sub_vendors: list[SubVendorState]
    products: list[dict[str, Any]] = Field(default_factory=list)
    kpi: DashboardKpi
    seeded: bool = False
    last_agent_run_at: str | None = None
    cooldown_seconds: int = 12
    retry_after_seconds: int = 0


class ErrorResponse(BaseModel):
    detail: str


class CooldownErrorResponse(BaseModel):
    detail: str
    retry_after_seconds: int
    retry_after: int
    cooldown_seconds: int
    session_id: str


class RunStartRequest(BaseModel):
    """Payload permintaan untuk memulai eksekusi agen Fase 1 via SSE (`POST /runs/start`)."""

    model_config = ConfigDict(extra="forbid")

    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    trigger_type: IncidentType
    trigger_payload: dict[str, Any] = Field(default_factory=dict)
    admin_constraints: dict[str, Any] | None = None
    parent_run_id: str | None = Field(default=None, min_length=1, max_length=128)
    natural_language_prompt: str | None = None
    webhook_url: str | None = None


class SseStepLogPayload(BaseModel):
    run_id: str
    step_number: int = Field(ge=1)
    phase: TracePhase = "PRE_HITL"
    thought_summary: str = Field(max_length=140)
    tool_name: str
    tool_args: dict[str, Any] = Field(default_factory=dict)
    tool_result_summary: str = Field(max_length=200)
    tool_result_raw: dict[str, Any] = Field(default_factory=dict)
    status: Literal["OK", "ERROR", "FALLBACK"] = "OK"
    latency_ms: int = Field(ge=0)


class OutboxItemResponse(BaseModel):
    id: str
    session_id: str
    run_id: str
    simulation_id: str | None = None
    item_type: str
    document_number: str | None = None
    recipient_name: str | None = None
    message_body: str | None = None
    payload_json: dict[str, Any] = Field(default_factory=dict)
    mock_webhook_url: str | None = None
    http_status_code: int | None = None
    delivery_status: str
    authorized_at: str
    pdf_url: str | None = None


class OutboxListResponse(BaseModel):
    session_id: str
    total: int
    items: list[OutboxItemResponse]


class ApproveRunRequest(BaseModel):
    """Payload persetujuan HITL pada `POST /runs/{run_id}/approve`."""

    model_config = ConfigDict(extra="forbid")

    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    simulation_id: str = Field(min_length=1, max_length=128)
    approved: bool | None = True
    edited_customer_message: str | None = None
    webhook_url: str | None = None


class ApproveRunResponse(BaseModel):
    run_id: str
    session_id: str
    selected_simulation_id: str
    status: Literal["APPROVED"] = "APPROVED"
    updated_orders: list[str]
    outbox_items: list[OutboxItemResponse]
    completed_at: str


class RejectRunRequest(BaseModel):
    """Payload penolakan HITL pada `POST /runs/{run_id}/reject`."""

    model_config = ConfigDict(extra="forbid")

    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    simulation_id: str | None = Field(default=None, min_length=1, max_length=128)
    approved: bool | None = False
    rejection_feedback: str | None = Field(default=None, max_length=1000)
    rejection_reason: str | None = Field(default=None, max_length=1000)
    new_constraints: dict[str, Any] | None = None
    admin_constraints: dict[str, Any] | None = None


class RejectRunResponse(BaseModel):
    run_id: str
    session_id: str
    status: Literal["REJECTED"] = "REJECTED"
    rejection_feedback: str | None = None
    next_run_hint: dict[str, Any]
    completed_at: str


class WorkspaceMachinePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=32)
    status: Literal["ACTIVE", "DOWN"] | None = None
    down_from: int | None = Field(default=None, ge=0, le=720)
    down_until: int | None = Field(default=None, ge=0, le=720)


class WorkspaceMaterialPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=64)
    stock_qty: float = Field(ge=0)


class WorkspaceOrderPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=64)
    channel: str | None = None
    product_code: str | None = None
    qty: int | None = Field(default=None, gt=0)
    machine_code: str | None = None
    duration_minutes: int | None = Field(default=None, gt=0)
    sla_deadline_minute: int | None = Field(default=None, ge=0)
    value_idr: int | None = Field(default=None, ge=0)
    estimated_margin_idr: int | None = Field(default=None, ge=0)
    margin_floor_idr: int | None = Field(default=None, ge=0)
    scheduled_start: int | None = Field(default=None, ge=0)
    scheduled_end: int | None = Field(default=None, gt=0)
    is_locked: bool | None = None
    is_rush: bool | None = None


class WorkspacePatchRequest(BaseModel):
    """Payload CRUD mini pada `PATCH /api/workspace` (PRD v2.1 §2.2 poin 3)."""

    model_config = ConfigDict(extra="forbid")

    machines: list[WorkspaceMachinePatch] | None = None
    materials: list[WorkspaceMaterialPatch] | None = None
    orders: list[WorkspaceOrderPatch] | None = None
    lock_orders: list[str] | None = None
    unlock_orders: list[str] | None = None
    delete_order_codes: list[str] | None = None
