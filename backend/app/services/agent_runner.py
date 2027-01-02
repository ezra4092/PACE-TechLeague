"""Interface async generator & runner Fase 1 PACE (kompatibel dengan `backend/app/agent/`).

Seluruh aritmetika jadwal, stok, keterlambatan SLA, dan selisih margin tetap
dijalankan oleh kode Python deterministik (`optimizer.py`), sementara ekstraktor
instruksi LLM opsional hanya menyusun `PolicyConstraints` yang dinormalkan
lewat `coerce_constraints()`.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Protocol, Union

from app.config import load_backend_env
from app.contracts import PolicyConstraints, coerce_constraints
from app.services.dashboard_service import build_dashboard_response
from app.services.llm_adapter import LLMAdapter
from app.services.optimizer import (
    NO_FEASIBLE_PLAN,
    STRATEGY_INTERNAL,
    STRATEGY_REJECT,
    STRATEGY_SUBVENDOR,
    STRATEGY_VOUCHER,
    check_material_feasibility,
    detect_schedule_overlaps,
    generate_options,
    relax_constraints,
)

MATERIAL_KEYWORDS = ("bahan", "kain", "tinta", "stok", "stock", "material", "plastik", "cotton", "dtf")


@dataclass(frozen=True)
class AgentStepEvent:
    """Satu langkah eksekusi tool Fase 1 yang siap disimpan dan di-stream."""

    step_number: int
    phase: str
    thought_summary: str
    tool_name: str
    tool_args: dict[str, Any]
    tool_result_summary: str
    tool_result_raw: dict[str, Any]
    status: str = "OK"
    latency_ms: int = 0
    engine: str = "safe-mode"
    model_id: str | None = None
    fallback_reason: str | None = None

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "step_number": self.step_number,
            "phase": self.phase,
            "thought_summary": self.thought_summary,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "tool_result_summary": self.tool_result_summary,
            "tool_result_raw": self.tool_result_raw,
            "status": self.status,
            "latency_ms": self.latency_ms,
            "engine": self.engine,
            "model_id": self.model_id,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class AgentProposalEvent:
    """Ringkasan keluaran simulasi Fase 1 sebelum disimpan ke `simulations` & `hitl_ready`."""

    optimizer_result: dict[str, Any]
    parsed_constraints: dict[str, Any]
    draft_messages: dict[str, str]
    is_relaxed: bool = False
    relaxation_note: str | None = None
    execution_mode: str = "SAFE_MODE_FALLBACK"
    engine: str = "safe-mode"
    model_id: str | None = None


AgentRunnerEvent = Union[AgentStepEvent, AgentProposalEvent]
ConstraintExtractor = Callable[[str, dict[str, Any], dict[str, Any] | None], dict[str, Any]]


class AgentRunner(Protocol):
    """Interface async generator untuk runner agen Fase 1."""

    def stream_phase1(
        self,
        *,
        run_id: str,
        session_id: str,
        state: dict[str, Any],
        trigger_type: str,
        trigger_payload: dict[str, Any],
        admin_constraints: dict[str, Any] | None = None,
        natural_language_prompt: str = "",
        max_steps: int = 6,
    ) -> AsyncIterator[AgentRunnerEvent]:
        """Alirkan `AgentStepEvent` per langkah dan akhiri dengan `AgentProposalEvent`."""


def _build_deterministic_constraints(
    *,
    trigger_type: str,
    trigger_payload: dict[str, Any],
    admin_constraints: dict[str, Any] | None,
    natural_language_prompt: str,
) -> PolicyConstraints:
    raw: dict[str, Any] = {"incident_type": trigger_type}
    payload = dict(trigger_payload or {})

    if trigger_type == "MACHINE_DOWN":
        if payload.get("affected_machine") is not None:
            raw["affected_machine"] = payload["affected_machine"]
        elif payload.get("machine_code") is not None:
            raw["affected_machine"] = payload["machine_code"]
        elif payload.get("is_preset"):
            raw["affected_machine"] = "A"
        if payload.get("downtime_minutes") is not None:
            raw["downtime_minutes"] = payload["downtime_minutes"]
        elif payload.get("is_preset"):
            raw["downtime_minutes"] = 240
    elif trigger_type == "RUSH_ORDER":
        if isinstance(payload.get("rush_order"), dict):
            raw["rush_order"] = dict(payload["rush_order"])
        elif payload.get("product_code"):
            raw["rush_order"] = {
                key: payload[key]
                for key in (
                    "order_code",
                    "product_code",
                    "qty",
                    "machine_code",
                    "duration_minutes",
                    "sla_deadline_minute",
                    "value_idr",
                    "estimated_margin_idr",
                    "margin_floor_idr",
                )
                if key in payload
            }
        elif payload.get("is_preset"):
            raw["rush_order"] = {
                "order_code": "ORD-RUSH-01",
                "product_code": "KAOS_SABLON",
                "qty": 10,
                "sla_deadline_minute": 240,
                "value_idr": 1200000,
                "estimated_margin_idr": 350000,
                "margin_floor_idr": 100000,
            }

    for key in (
        "locked_orders",
        "locked_order_codes",
        "unlock_orders",
        "forbid_subvendor",
        "max_margin_loss_idr",
        "subvendor_code",
    ):
        if key in payload and payload[key] is not None:
            raw[key] = payload[key]

    if admin_constraints:
        for key, value in admin_constraints.items():
            if value is not None:
                raw[key] = value
        raw["incident_type"] = trigger_type

    prompt_text = (
        natural_language_prompt
        or str(payload.get("raw_instruction") or payload.get("instruction") or "")
        or str((admin_constraints or {}).get("raw_instruction") or "")
    )
    raw["raw_instruction"] = prompt_text
    return coerce_constraints(raw)


def _merge_admin_constraints(
    extracted: PolicyConstraints,
    admin_constraints: dict[str, Any] | None,
) -> PolicyConstraints:
    """Kunci batasan admin secara deterministik di atas keluaran ekstraktor LLM."""
    if not admin_constraints:
        return extracted
    merged = extracted.model_dump()
    # Dukung alias `locked_order_codes` (kontrak POST /api/runs/{run_id}/reject) & `locked_orders`.
    locked_from_admin: list[str] = []
    for locked_key in ("locked_orders", "locked_order_codes"):
        value = admin_constraints.get(locked_key)
        if isinstance(value, str) and value.strip():
            locked_from_admin.extend(item.strip() for item in value.split(",") if item.strip())
        elif isinstance(value, (list, tuple, set)):
            locked_from_admin.extend(str(x).strip() for x in value if str(x).strip())
    if locked_from_admin:
        merged["locked_orders"] = sorted({*merged.get("locked_orders", []), *locked_from_admin})
    if admin_constraints.get("unlock_orders"):
        merged["unlock_orders"] = sorted(
            {*merged.get("unlock_orders", []), *[str(x) for x in admin_constraints["unlock_orders"]]}
        )
    if admin_constraints.get("forbid_subvendor") is True:
        merged["forbid_subvendor"] = True
    if admin_constraints.get("max_margin_loss_idr") is not None:
        limit = int(admin_constraints["max_margin_loss_idr"])
        current = merged.get("max_margin_loss_idr")
        merged["max_margin_loss_idr"] = limit if current is None else min(int(current), limit)
    if admin_constraints.get("subvendor_code"):
        merged["subvendor_code"] = admin_constraints["subvendor_code"]
    if admin_constraints.get("raw_instruction"):
        merged["raw_instruction"] = str(admin_constraints["raw_instruction"])
    return coerce_constraints(merged)


def _build_draft_messages(options: list[dict[str, Any]]) -> dict[str, str]:
    drafts: dict[str, str] = {}
    for option in options:
        code = option["option_code"]
        strategy = option["strategy"]
        affected = ", ".join(option.get("affected_order_codes") or []) or "antrean terkait"
        if strategy == STRATEGY_SUBVENDOR:
            drafts[code] = (
                f"Halo Kak, pesanan {affected} kami percepat melalui mitra produksi resmi kami "
                "agar tetap tiba tepat waktu sesuai batas kirim tanpa biaya tambahan untuk Kakak."
            )
        elif strategy == STRATEGY_VOUCHER:
            drafts[code] = (
                f"Halo Kak, mohon maaf atas penyesuaian jadwal produksi untuk {affected}. "
                "Sebagai kompensasi, kami siapkan voucher Rp15.000 untuk pesanan Kakak."
            )
        elif strategy == STRATEGY_REJECT:
            drafts[code] = (
                "Halo Kak, mohon maaf slot produksi kilat hari ini sudah penuh agar ketepatan "
                "pengiriman antrean berjalan tetap terjaga. Kami siap bantu jadwalkan untuk batch besok."
            )
        elif strategy == STRATEGY_INTERNAL:
            drafts[code] = (
                f"Halo Kak, pesanan {affected} sedang kami optimalkan antreannya di lini produksi internal "
                "agar selesai sesuai target kirim."
            )
    return drafts


class DeterministicAgentRunner:
    """Runner Fase 1 deterministik dengan dukungan adapter LLM 3 lapis & hook ekstraktor opsional."""

    def __init__(
        self,
        *,
        constraint_extractor: ConstraintExtractor | None = None,
        llm_adapter: LLMAdapter | None = None,
        engine: str = "safe-mode",
        execution_mode: str = "SAFE_MODE_FALLBACK",
        model_id: str | None = None,
    ) -> None:
        self._constraint_extractor = constraint_extractor
        self._llm_adapter = llm_adapter
        self._engine = engine
        self._execution_mode = execution_mode
        self._model_id = model_id

    async def stream_phase1(
        self,
        *,
        run_id: str,
        session_id: str,
        state: dict[str, Any],
        trigger_type: str,
        trigger_payload: dict[str, Any],
        admin_constraints: dict[str, Any] | None = None,
        natural_language_prompt: str = "",
        max_steps: int = 6,
    ) -> AsyncIterator[AgentRunnerEvent]:
        step = 0
        snapshot_state = copy.deepcopy(state)
        prompt_text = (
            natural_language_prompt
            or str((trigger_payload or {}).get("raw_instruction") or (trigger_payload or {}).get("instruction") or "")
            or str((admin_constraints or {}).get("raw_instruction") or "")
        )

        # Langkah 1: inspect_operational_state
        step += 1
        t0 = time.perf_counter()
        dashboard_preview = build_dashboard_response(
            snapshot_state,
            session_id=session_id,
            cooldown_seconds=12,
        )
        internal_machine_codes = {
            str(m.get("code") or "")
            for m in (snapshot_state.get("machines") or [])
            if m.get("code")
        }
        internal_orders = [
            o for o in (snapshot_state.get("orders") or [])
            if str(o.get("machine_code") or "") in internal_machine_codes
        ]
        overlaps = detect_schedule_overlaps(internal_orders)
        latency = max(1, int((time.perf_counter() - t0) * 1000))
        yield AgentStepEvent(
            step_number=step,
            phase="PRE_HITL",
            thought_summary=f"Inspeksi snapshot operasional {trigger_type} sebelum optimasi jadwal.",
            tool_name="inspect_operational_state",
            tool_args={"session_id": session_id, "trigger_type": trigger_type},
            tool_result_summary=(
                f"{dashboard_preview.kpi.total_orders} pesanan, "
                f"{len(dashboard_preview.machines)} mesin, "
                f"{dashboard_preview.kpi.at_risk_count} berisiko, "
                f"{dashboard_preview.kpi.late_count} telat"
            ),
            tool_result_raw={
                "orders": dashboard_preview.kpi.total_orders,
                "machines": len(dashboard_preview.machines),
                "materials": len(dashboard_preview.materials),
                "sub_vendors": len(dashboard_preview.sub_vendors),
                "overlaps": len(overlaps),
                "kpi": dashboard_preview.kpi.model_dump(),
            },
            status="OK",
            latency_ms=latency,
            engine=self._engine,
            model_id=self._model_id,
        )

        # Langkah 2 (kondisional): check_material_feasibility
        material_report = check_material_feasibility(snapshot_state)
        has_stock_warning = any(
            info.get("status") in {"LOW_STOCK", "SHORTAGE"}
            for info in material_report["materials"].values()
        )
        mentions_material = any(kw in prompt_text.lower() for kw in MATERIAL_KEYWORDS)
        if (has_stock_warning or mentions_material) and step < max_steps - 2:
            step += 1
            t1 = time.perf_counter()
            order_codes = [str(o.get("code")) for o in (snapshot_state.get("orders") or []) if o.get("code")]
            latency = max(1, int((time.perf_counter() - t1) * 1000))
            flagged = [
                f"{code} ({info['status']})"
                for code, info in sorted(material_report["materials"].items())
                if info.get("status") in {"LOW_STOCK", "SHORTAGE"}
            ]
            summary = (
                f"Bahan perlu perhatian: {', '.join(flagged)}"
                if flagged
                else "Seluruh stok bahan mencukupi untuk antrean saat ini."
            )
            yield AgentStepEvent(
                step_number=step,
                phase="PRE_HITL",
                thought_summary="Periksa kecukupan stok bahan terhadap seluruh antrean pesanan.",
                tool_name="check_material_feasibility",
                tool_args={"session_id": session_id, "order_codes": order_codes},
                tool_result_summary=summary,
                tool_result_raw=material_report,
                status="OK",
                latency_ms=latency,
                engine=self._engine,
                model_id=self._model_id,
            )

        # Langkah 3: generate_recovery_options (ekstraksi constraint + batch optimizer deterministik)
        step += 1
        t2 = time.perf_counter()
        used_engine = self._engine
        used_mode = self._execution_mode
        used_model = self._model_id
        fallback_reason: str | None = None
        step_status = "OK"

        if self._constraint_extractor is not None:
            try:
                raw_extracted = self._constraint_extractor(trigger_type, trigger_payload, admin_constraints)
                raw_extracted.setdefault("incident_type", trigger_type)
                constraints_obj = _merge_admin_constraints(coerce_constraints(raw_extracted), admin_constraints)
            except Exception as exc:
                fallback_reason = f"extractor_fallback:{type(exc).__name__}"
                used_engine = "safe-mode"
                used_mode = "SAFE_MODE_FALLBACK"
                used_model = None
                step_status = "FALLBACK"
                constraints_obj = _build_deterministic_constraints(
                    trigger_type=trigger_type,
                    trigger_payload=trigger_payload,
                    admin_constraints=admin_constraints,
                    natural_language_prompt=prompt_text,
                )
        elif self._llm_adapter is not None:
            is_pure_preset = (
                bool((trigger_payload or {}).get("is_preset"))
                or not prompt_text.strip()
            )
            if is_pure_preset:
                # Langkah 0 (PRD v2.1 §3.1): preset murni tanpa LLM (0 kuota, <50 ms).
                used_engine = "safe-mode"
                used_mode = "SAFE_MODE_FALLBACK"
                used_model = None
                fallback_reason = "preset_deterministic"
                step_status = "OK"
                constraints_obj = _build_deterministic_constraints(
                    trigger_type=trigger_type,
                    trigger_payload=trigger_payload,
                    admin_constraints=admin_constraints,
                    natural_language_prompt=prompt_text,
                )
            else:
                base_payload = dict(trigger_payload or {})
                extraction = self._llm_adapter.extract_constraints(
                    trigger_type,
                    prompt_text,
                    base_payload=base_payload or None,
                )
                constraints_obj = _merge_admin_constraints(extraction.constraints, admin_constraints)
                used_engine = extraction.engine
                used_mode = extraction.execution_mode
                used_model = extraction.model_id
                fallback_reason = extraction.fallback_reason
                step_status = "FALLBACK" if (extraction.fallback_reason and not extraction.from_cache) else "OK"
        else:
            constraints_obj = _build_deterministic_constraints(
                trigger_type=trigger_type,
                trigger_payload=trigger_payload,
                admin_constraints=admin_constraints,
                natural_language_prompt=prompt_text,
            )

        constraints_dict = constraints_obj.model_dump()
        optimizer_result = generate_options(snapshot_state, constraints_dict)
        latency = max(1, int((time.perf_counter() - t2) * 1000))
        opt_count = len(optimizer_result.get("options") or [])
        rec_code = optimizer_result.get("recommended_option_code")

        yield AgentStepEvent(
            step_number=step,
            phase="PRE_HITL",
            thought_summary="Jalankan batch optimizer deterministik untuk menghitung trade-off opsi.",
            tool_name="generate_recovery_options",
            tool_args={"session_id": session_id, "constraints": constraints_dict},
            tool_result_summary=(
                f"Status {optimizer_result['status']}: {opt_count} opsi, rekomendasi={rec_code}"
                if optimizer_result["status"] == "OK"
                else f"NO_FEASIBLE_PLAN ({', '.join(optimizer_result.get('conflicts') or [])})"
            ),
            tool_result_raw={
                "status": optimizer_result["status"],
                "option_codes": [o["option_code"] for o in (optimizer_result.get("options") or [])],
                "recommended_option_code": rec_code,
                "conflicts": optimizer_result.get("conflicts") or [],
            },
            status=step_status,
            latency_ms=latency,
            engine=used_engine,
            model_id=used_model,
            fallback_reason=fallback_reason,
        )

        # Langkah 4 (kondisional, maks. 1x): adaptive relaxation bila NO_FEASIBLE_PLAN
        is_relaxed = False
        relaxation_note: str | None = None
        if optimizer_result["status"] == NO_FEASIBLE_PLAN and step < max_steps - 1:
            step += 1
            t3 = time.perf_counter()
            relaxed_pack = relax_constraints(
                constraints_dict,
                optimizer_result.get("conflicts"),
                hard_constraints=admin_constraints,
            )
            constraints_dict = coerce_constraints(relaxed_pack["constraints"]).model_dump()
            optimizer_result = generate_options(snapshot_state, constraints_dict)
            is_relaxed = bool(relaxed_pack.get("relaxed"))
            relaxation_note = relaxed_pack.get("note")
            latency = max(1, int((time.perf_counter() - t3) * 1000))
            opt_count = len(optimizer_result.get("options") or [])
            rec_code = optimizer_result.get("recommended_option_code")

            yield AgentStepEvent(
                step_number=step,
                phase="PRE_HITL",
                thought_summary="Lakukan maks. 1x relaksasi kebijakan karena rencana awal buntu.",
                tool_name="generate_recovery_options",
                tool_args={"session_id": session_id, "constraints": constraints_dict, "relaxed": True},
                tool_result_summary=(
                    f"[Relaksasi] Status {optimizer_result['status']}: {opt_count} opsi, rekomendasi={rec_code}"
                ),
                tool_result_raw={
                    "status": optimizer_result["status"],
                    "relaxation_note": relaxation_note,
                    "option_codes": [o["option_code"] for o in (optimizer_result.get("options") or [])],
                    "conflicts": optimizer_result.get("conflicts") or [],
                },
                status="OK",
                latency_ms=latency,
                engine=used_engine,
                model_id=used_model,
            )

        # Langkah terakhir: stage_hitl_proposals
        step += 1
        t4 = time.perf_counter()
        options = list(optimizer_result.get("options") or [])
        draft_messages = _build_draft_messages(options)
        sim_ids = [opt["simulation_id"] for opt in options]
        latency = max(1, int((time.perf_counter() - t4) * 1000))

        yield AgentStepEvent(
            step_number=step,
            phase="PRE_HITL",
            thought_summary="Siapkan proposal kartu HITL dan draf pesan pembeli sebelum persetujuan.",
            tool_name="stage_hitl_proposals",
            tool_args={
                "session_id": session_id,
                "simulation_ids": sim_ids,
                "recommendation": optimizer_result.get("recommended_option_code"),
            },
            tool_result_summary=f"{len(options)} opsi siap ditinjau pada status AWAITING_APPROVAL.",
            tool_result_raw={
                "simulation_ids": sim_ids,
                "recommendation": optimizer_result.get("recommended_option_code"),
                "relaxation_note": relaxation_note,
            },
            status="OK",
            latency_ms=latency,
            engine=used_engine,
            model_id=used_model,
        )

        yield AgentProposalEvent(
            optimizer_result=optimizer_result,
            parsed_constraints=constraints_dict,
            draft_messages=draft_messages,
            is_relaxed=is_relaxed,
            relaxation_note=relaxation_note,
            execution_mode=used_mode,
            engine=used_engine,
            model_id=used_model,
        )


def create_agent_runner_from_env() -> DeterministicAgentRunner:
    """Bangun `DeterministicAgentRunner` yang terhubung ke `LLMAdapter` 3 lapis dari `.env`."""
    load_backend_env()
    return DeterministicAgentRunner(llm_adapter=LLMAdapter.from_env())
