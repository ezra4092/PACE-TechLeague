"""Test kontrak: keluaran optimizer wajib lolos skema Pydantic (ezra & ahza pakai ini)."""

import pytest
from pydantic import ValidationError

from app.contracts import (
    AgentRunState,
    OptimizerResult,
    PolicyConstraints,
    RecoveryOption,
    ToolLogEntry,
)
from app.services.optimizer import generate_options

from conftest import load_seed


def _machine_down(hours: int = 4) -> dict:
    return {
        "incident_type": "MACHINE_DOWN",
        "affected_machine": "A",
        "downtime_minutes": hours * 60,
        "raw_instruction": "Mesin A mati 4 jam, jangan pakai sub-vendor kalau rugi > 40 ribu",
    }


def test_optimizer_output_matches_contract():
    result = OptimizerResult.model_validate(generate_options(load_seed(), _machine_down()))
    assert result.status == "OK"
    assert 1 <= len(result.options) <= 3
    assert result.recommended_option_code in {option.option_code for option in result.options}
    for option in result.options:
        assert isinstance(option, RecoveryOption)
        assert all(slot.end_minute > slot.start_minute for slot in option.proposed_schedule)


def test_no_feasible_plan_is_representable():
    constraints = dict(_machine_down(4), affected_machine="B")
    result = OptimizerResult.model_validate(generate_options(load_seed(), constraints))
    assert result.status == "NO_FEASIBLE_PLAN"
    assert result.options == []
    assert result.recommended_option_code is None
    assert any(conflict.startswith("LOCKED_ORDER_CONFLICT") for conflict in result.conflicts)


def test_policy_constraints_reject_invalid_values():
    with pytest.raises(ValidationError):
        PolicyConstraints(incident_type="MACHINE_DOWN", affected_machine="Z")
    with pytest.raises(ValidationError):
        PolicyConstraints(incident_type="MACHINE_DOWN", downtime_minutes=999)
    with pytest.raises(ValidationError):
        PolicyConstraints(incident_type="BENCANA")


def test_tool_log_and_run_state_are_serializable_for_polling():
    log = ToolLogEntry(
        step_number=1,
        phase="PRE_HITL",
        thought_summary="Baca snapshot operasional dulu",
        tool_name="inspect_operational_state",
        args_json={"session_id": "demo-1"},
        result_summary="6 pesanan, 2 mesin, 1 sub-vendor",
        result_json={"orders": 6},
        status="OK",
        latency_ms=42,
    )
    run = AgentRunState(
        run_id="run-1",
        session_id="demo-1",
        status="AWAITING_APPROVAL",
        incident_type="MACHINE_DOWN",
        constraints=PolicyConstraints(**{
            key: value for key, value in _machine_down().items() if key != "raw_instruction"
        }, raw_instruction=_machine_down()["raw_instruction"]),
        tool_logs=[log],
    )
    payload = run.model_dump(mode="json")
    assert payload["tool_logs"][0]["tool_name"] == "inspect_operational_state"
    assert payload["status"] == "AWAITING_APPROVAL"
