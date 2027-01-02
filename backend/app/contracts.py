"""Kontrak data modul AI & Agent PACE (PRD v2).

Satu-satunya sumber kebenaran bentuk payload antara:
- `optimizer.generate_options` (Ramdhan)
- REST API / tabel `agent_runs`, `simulations` (Ezra)
- panel Live Agent Trace & kartu HITL (Ahza)

Jangan ubah nama field tanpa memperbarui docs/agent-contract.md.
"""

from __future__ import annotations

import json
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

IncidentType = Literal["RISK_AUDIT", "MACHINE_DOWN", "RUSH_ORDER"]
Strategy = Literal["INTERNAL_RESEQUENCE", "SUBVENDOR_OFFLOAD", "RESCHEDULE_VOUCHER", "REJECT_RUSH"]
IncidentMachine = Literal["A", "B"]
AgentRunStatus = Literal["RUNNING", "AWAITING_APPROVAL", "COMMITTED", "REJECTED", "FAILED", "SAFE_MODE"]
TracePhase = Literal["PRE_HITL", "POST_HITL"]
OutboxType = Literal["SPK_SUBVENDOR", "CUSTOMER_MESSAGE", "MOCK_WEBHOOK"]

ExecutionMode = Literal["GEMINI", "DEEPSEEK", "SAFE_MODE_FALLBACK"]

# Engine LLM yang boleh muncul di trace. Urutan prioritas produksi (PRD v2.1):
# gemini-3.5-flash-lite (primer) -> deepseek-v4.1-flash (sekunder) -> safe-mode deterministik.
LLMEngine = Literal[
    "gemini-3.5-flash-lite",
    "gemini",
    "deepseek-v4.1-flash",
    "deepseek",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "safe-mode",
]

ToolName = Literal[
    "inspect_operational_state",
    "check_material_feasibility",
    "generate_recovery_options",
    "stage_hitl_proposals",
    "commit_schedule_update",
    "generate_spk_pdf",
    "dispatch_external_webhook",
]


class RushOrderPayload(BaseModel):
    """Detail pesanan kilat; durasi boleh dikosongkan agar dihitung dari katalog produk."""

    model_config = ConfigDict(extra="forbid")

    order_code: str | None = None
    product_code: str
    qty: int = Field(gt=0)
    machine_code: IncidentMachine | None = None
    duration_minutes: int | None = Field(default=None, ge=1)
    sla_deadline_minute: int = Field(ge=0)
    value_idr: int = Field(default=0, ge=0)
    estimated_margin_idr: int = Field(default=0, ge=0)
    margin_floor_idr: int = Field(default=0, ge=0)


class PolicyConstraints(BaseModel):
    """Hasil ekstraksi instruksi bahasa alami admin menjadi batasan terprogram."""

    model_config = ConfigDict(extra="forbid")

    incident_type: IncidentType
    affected_machine: IncidentMachine | None = None
    downtime_minutes: int = Field(default=0, ge=0, le=720)
    rush_order: RushOrderPayload | None = None
    locked_orders: list[str] = Field(default_factory=list)
    unlock_orders: list[str] = Field(default_factory=list)
    forbid_subvendor: bool = False
    max_margin_loss_idr: int | None = Field(default=None, ge=0)
    subvendor_code: str | None = None
    raw_instruction: str = ""


class ProposedSlot(BaseModel):
    machine_code: str
    order_code: str
    start_minute: int
    end_minute: int
    sla_deadline_minute: int
    late: bool


class OutboxPlanItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: OutboxType
    order_code: str | None = None
    vendor_code: str | None = None
    template: str | None = None
    cost_idr: int | None = None
    voucher_idr: int | None = None
    forgone_margin_idr: int | None = None
    deadline_minute: int | None = None
    order_codes: list[str] | None = None


class RecoveryOption(BaseModel):
    """Satu kartu kompromi di konsol HITL; angka selalu berasal dari optimizer."""

    model_config = ConfigDict(extra="forbid")

    simulation_id: str = Field(default_factory=lambda: str(uuid4()))
    option_code: Literal["A", "B", "C", "D"]
    title: str
    strategy: Strategy
    affected_order_codes: list[str]
    late_orders_count: int = Field(ge=0)
    margin_delta_idr: int
    violates_margin_floor: bool
    proposed_schedule: list[ProposedSlot]
    outbox_plan: list[OutboxPlanItem]
    rationale: str
    meta: dict[str, Any] = Field(default_factory=dict)


class OptimizerResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["OK", "NO_FEASIBLE_PLAN"]
    options: list[RecoveryOption] = Field(default_factory=list)
    recommended_option_code: str | None = None
    recommended_reason: str | None = None
    conflicts: list[str] = Field(default_factory=list)
    baseline_schedule: list[dict[str, Any]] = Field(default_factory=list)


class ToolLogEntry(BaseModel):
    """Satu baris panel Live Agent Trace (polling 500 ms oleh frontend)."""

    model_config = ConfigDict(extra="forbid")

    step_number: int = Field(ge=1)
    phase: TracePhase
    thought_summary: str = Field(max_length=140)
    tool_name: ToolName
    args_json: dict[str, Any] = Field(default_factory=dict)
    result_summary: str = Field(max_length=200)
    result_json: dict[str, Any] = Field(default_factory=dict)
    status: Literal["OK", "ERROR", "FALLBACK"]
    latency_ms: int = Field(ge=0)
    created_at: str | None = None


class AgentRunState(BaseModel):
    """Ringkasan `agent_runs` yang dipolling frontend tiap 500 ms."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    session_id: str
    status: AgentRunStatus
    incident_type: IncidentType
    constraints: PolicyConstraints
    max_steps: int = Field(default=3, ge=1, le=6)
    parent_run_id: str | None = None
    selected_simulation_id: str | None = None
    engine: LLMEngine = "deepseek-v4.1-flash"
    model_id: str | None = None
    tool_logs: list[ToolLogEntry] = Field(default_factory=list)
    proposals: list[RecoveryOption] = Field(default_factory=list)
    recommendation: str | None = None
    relaxation_note: str | None = None


class ApprovalDecision(BaseModel):
    """Body endpoint post-HITL (hanya dipakai setelah admin menekan Setujui & Terapkan)."""

    model_config = ConfigDict(extra="forbid")

    simulation_id: str
    approved: bool
    new_constraints: PolicyConstraints | None = None
    edited_customer_message: str | None = None
    webhook_url: str | None = None


# --- normalisasi keluaran LLM ------------------------------------------------

FALSY_STRINGS = {"", "null", "none", "false", "tidak ada", "-"}


def _clean_rush_order(value: Any) -> dict | None:
    """LLM sering mengirim `false`/`null`/string untuk rush_order; normalkan."""
    if isinstance(value, dict) and value.get("product_code"):
        return value
    if isinstance(value, str) and value.strip().lower() not in FALSY_STRINGS:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) and parsed.get("product_code") else None
    return None


def _normalize_order_list(value: Any) -> list[str]:
    if isinstance(value, str) and value.strip():
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _normalize_machine(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if text in FALSY_STRINGS or text.lower() in FALSY_STRINGS:
        return None
    if text in {"A", "MCH-A", "MCH_A", "MESIN A", "MESIN-A", "MACHINE A"}:
        return "A"
    if text in {"B", "MCH-B", "MCH_B", "MESIN B", "MESIN-B", "MACHINE B"}:
        return "B"
    return text


def coerce_constraints(raw: dict[str, Any]) -> PolicyConstraints:
    """Bangun `PolicyConstraints` dari JSON LLM secara toleran namun tetap ketat di nilai.

    Toleransi yang diberikan hanya untuk bentuk yang wajar dari model:
    `true/false` pada `rush_order`, angka berbentuk string, alias
    `locked_order_codes` -> `locked_orders`, normalisasi `MCH-A`/`Mesin B` -> `A`/`B`,
    dan field asing (dibuang, bukan membuat seluruh payload gagal).
    Nilai enum tetap divalidasi.
    """
    data = dict(raw)

    data["rush_order"] = _clean_rush_order(data.get("rush_order"))

    if "affected_machine" in data:
        data["affected_machine"] = _normalize_machine(data.get("affected_machine"))

    if "subvendor_code" in data:
        sv_val = data.get("subvendor_code")
        if sv_val is None or str(sv_val).strip().lower() in FALSY_STRINGS:
            data["subvendor_code"] = None
        else:
            data["subvendor_code"] = str(sv_val).strip()

    for key in ("downtime_minutes", "max_margin_loss_idr"):
        value = data.get(key)
        if isinstance(value, str):
            digits = "".join(ch for ch in value if ch.isdigit())
            data[key] = int(digits) if digits else (None if key == "max_margin_loss_idr" else 0)
        elif isinstance(value, float):
            data[key] = int(round(value))

    # Alias kontrak `POST /api/runs/{run_id}/reject`: locked_order_codes[] -> locked_orders[]
    if "locked_orders" in data or "locked_order_codes" in data:
        merged_locked: list[str] = []
        seen_locked: set[str] = set()
        for item in (
            _normalize_order_list(data.get("locked_orders"))
            + _normalize_order_list(data.get("locked_order_codes"))
        ):
            if item not in seen_locked:
                seen_locked.add(item)
                merged_locked.append(item)
        data["locked_orders"] = merged_locked

    if "unlock_orders" in data:
        data["unlock_orders"] = _normalize_order_list(data.get("unlock_orders"))

    if isinstance(data.get("forbid_subvendor"), str):
        data["forbid_subvendor"] = data["forbid_subvendor"].strip().lower() in {"true", "ya", "yes", "1"}

    allowed = set(PolicyConstraints.model_fields)
    data = {key: value for key, value in data.items() if key in allowed}
    return PolicyConstraints(**data)


