r"""Smoke script E2E Fase 1 agen PACE (bukan bagian pytest).

Menjalankan 5 skenario inti memakai `DeterministicAgentRunner` + `LLMAdapter`:
  1. Mesin A rusak 4 jam (instruksi bebas -> jalur LLM)
  2. Rush Order (terima vs tolak / margin floor)
  3. Mitigasi risiko antrean (preset murni Langkah 0 -> 0 panggilan LLM)
  4. Simulasi Tolak + batasan HITL (`locked_order_codes`, `forbid_subvendor`, `max_margin_loss_idr`)
  5. Degradasi anggun (`FORCE_SAFE_MODE=true` -> bebas error 500)

Cara pakai (PowerShell):
  .\.venv\Scripts\python.exe scripts\smoke_agent.py
  .\.venv\Scripts\python.exe scripts\smoke_agent.py --safe-only
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import load_backend_env  # noqa: E402
from app.services.agent_runner import (  # noqa: E402
    AgentProposalEvent,
    AgentStepEvent,
    DeterministicAgentRunner,
)
from app.services.llm_adapter import LLMAdapter, LLMConfig  # noqa: E402

SEED_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "pace_seed.json"
SEED_STATE: dict[str, Any] = json.loads(SEED_PATH.read_text(encoding="utf-8"))


def _format_idr(value: int) -> str:
    return f"Rp{value:,}".replace(",", ".")


async def _run_scenario(
    runner: DeterministicAgentRunner,
    *,
    run_id: str,
    trigger_type: str,
    trigger_payload: dict[str, Any] | None = None,
    admin_constraints: dict[str, Any] | None = None,
    natural_language_prompt: str = "",
) -> tuple[list[AgentStepEvent], AgentProposalEvent, int, bool]:
    state_copy = copy.deepcopy(SEED_STATE)
    original_snapshot = copy.deepcopy(state_copy)

    started = time.perf_counter()
    steps: list[AgentStepEvent] = []
    proposal: AgentProposalEvent | None = None
    async for event in runner.stream_phase1(
        run_id=run_id,
        session_id="smoke-session-local",
        state=state_copy,
        trigger_type=trigger_type,
        trigger_payload=trigger_payload or {},
        admin_constraints=admin_constraints,
        natural_language_prompt=natural_language_prompt,
    ):
        if isinstance(event, AgentStepEvent):
            steps.append(event)
        elif isinstance(event, AgentProposalEvent):
            proposal = event
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    state_unmutated = state_copy == original_snapshot

    if proposal is None:
        raise RuntimeError(f"Skenario {run_id} selesai tanpa AgentProposalEvent.")
    return steps, proposal, elapsed_ms, state_unmutated


def _print_result(
    title: str,
    steps: list[AgentStepEvent],
    proposal: AgentProposalEvent,
    elapsed_ms: int,
    state_unmutated: bool,
) -> bool:
    gen_step = next((s for s in steps if s.tool_name == "generate_recovery_options"), None)
    fallback_reason = gen_step.fallback_reason if gen_step else None
    opt_result = proposal.optimizer_result

    print(f"\n=== {title} ===")
    print(f"elapsed_ms      : {elapsed_ms} ms")
    print(f"execution_mode  : {proposal.execution_mode}")
    print(f"engine / model  : {proposal.engine} / {proposal.model_id}")
    print(f"fallback_reason : {fallback_reason}")
    print(f"state_unmutated : {state_unmutated}")
    print("trace:")
    for step in steps:
        print(
            f"  #{step.step_number} {step.tool_name:<28} "
            f"status={step.status:<8} latency={step.latency_ms} ms"
        )
    print(f"optimizer       : {opt_result['status']} | recommended={opt_result.get('recommended_option_code')}")
    for opt in opt_result.get("options") or []:
        sim_short = str(opt.get("simulation_id", ""))[:8]
        print(
            f"  [{opt['option_code']}] {opt['strategy']:<20} sim={sim_short} "
            f"telat={opt['late_orders_count']} margin={_format_idr(opt['margin_delta_idr'])}"
        )
    if opt_result.get("conflicts"):
        print(f"conflicts       : {opt_result['conflicts']}")
    if proposal.is_relaxed:
        print(f"relaxation_note : {proposal.relaxation_note}")

    return state_unmutated and opt_result["status"] in {"OK", "NO_FEASIBLE_PLAN"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test E2E Fase 1 agen PACE.")
    parser.add_argument(
        "--safe-only",
        action="store_true",
        help="Jalankan seluruh skenario dengan FORCE_SAFE_MODE=true tanpa memanggil API LLM.",
    )
    args = parser.parse_args()

    load_backend_env()
    base_config = LLMConfig.from_env()
    live_config = replace(base_config, force_safe_mode=True) if args.safe_only else base_config
    safe_config = replace(base_config, force_safe_mode=True)

    live_runner = DeterministicAgentRunner(llm_adapter=LLMAdapter(config=live_config))
    safe_runner = DeterministicAgentRunner(llm_adapter=LLMAdapter(config=safe_config))

    print(
        f"Mode: {'SAFE-ONLY (tanpa API eksternal)' if args.safe_only else 'LIVE + FORCE_SAFE_MODE'} | "
        f"primer={live_config.gemini_model} | sekunder={live_config.llm_model}"
    )

    scenarios = [
        (
            "Skenario 1 — Mesin A rusak 4 jam (instruksi bebas)",
            live_runner,
            {
                "run_id": "smoke-1-machine-down",
                "trigger_type": "MACHINE_DOWN",
                "natural_language_prompt": "Mesin A mati 4 jam mulai jam 9 pagi, prioritaskan ORD-01",
            },
        ),
        (
            "Skenario 2 — Rush Order (terima vs tolak / margin floor)",
            live_runner,
            {
                "run_id": "smoke-2-rush-order",
                "trigger_type": "RUSH_ORDER",
                "trigger_payload": {
                    "rush_order": {
                        "order_code": "ORD-RUSH-01",
                        "product_code": "KAOS_SABLON",
                        "qty": 10,
                        "sla_deadline_minute": 240,
                        "value_idr": 1200000,
                        "estimated_margin_idr": 350000,
                        "margin_floor_idr": 100000,
                    }
                },
                "natural_language_prompt": "Ada rush order 10 kaos sablon deadline 4 jam, kunci ORD-02",
            },
        ),
        (
            "Skenario 3 — Mitigasi risiko antrean (Preset Langkah 0 tanpa LLM)",
            live_runner,
            {
                "run_id": "smoke-3-risk-preset",
                "trigger_type": "RISK_AUDIT",
                "trigger_payload": {"is_preset": True},
            },
        ),
        (
            "Skenario 4 — Simulasi Tolak + batasan HITL (locked_order_codes)",
            live_runner,
            {
                "run_id": "smoke-4-reject-rerun",
                "trigger_type": "MACHINE_DOWN",
                "admin_constraints": {
                    "locked_order_codes": ["ORD-02"],
                    "forbid_subvendor": True,
                    "max_margin_loss_idr": 40000,
                },
                "natural_language_prompt": "Mesin A mati 4 jam, jangan pakai sub-vendor",
            },
        ),
        (
            "Skenario 5 — Degradasi anggun (FORCE_SAFE_MODE=true)",
            safe_runner,
            {
                "run_id": "smoke-5-force-safe-mode",
                "trigger_type": "MACHINE_DOWN",
                "natural_language_prompt": "Mesin A rusak 4 jam, kunci ORD-01, tanpa sub-vendor",
            },
        ),
    ]

    all_ok = True
    for title, runner, kwargs in scenarios:
        try:
            steps, proposal, elapsed_ms, unmutated = asyncio.run(_run_scenario(runner, **kwargs))
            ok = _print_result(title, steps, proposal, elapsed_ms, unmutated)
            if kwargs["run_id"] == "smoke-3-risk-preset":
                gen_step = next((s for s in steps if s.tool_name == "generate_recovery_options"), None)
                if not gen_step or gen_step.fallback_reason != "preset_deterministic":
                    print("  [FAIL] Skenario 3 harus melewati Langkah 0 preset tanpa LLM.")
                    ok = False
            if kwargs["run_id"] == "smoke-4-reject-rerun":
                strategies = {o["strategy"] for o in (proposal.optimizer_result.get("options") or [])}
                if "SUBVENDOR_OFFLOAD" in strategies:
                    print("  [FAIL] Skenario 4 melanggar forbid_subvendor.")
                    ok = False
                if "ORD-02" not in (proposal.parsed_constraints.get("locked_orders") or []):
                    print("  [FAIL] Skenario 4 gagal mengunci ORD-02 dari locked_order_codes.")
                    ok = False
            if kwargs["run_id"] == "smoke-5-force-safe-mode":
                if proposal.execution_mode != "SAFE_MODE_FALLBACK":
                    print("  [FAIL] Skenario 5 harus berjalan pada SAFE_MODE_FALLBACK.")
                    ok = False
            all_ok = all_ok and ok
        except Exception as exc:  # noqa: BLE001 - diagnostik smoke test
            print(f"\n=== {title} ===\n  [FAIL] {type(exc).__name__}: {exc}")
            all_ok = False

    print("\n=== RINGKASAN SMOKE AGENT ===")
    print("HASIL:", "SEMUA SKENARIO LULUS" if all_ok else "ADA SKENARIO GAGAL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
