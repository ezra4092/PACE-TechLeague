"""Test kontrak: keluaran optimizer wajib lolos skema Pydantic (ezra & ahza pakai ini)."""

import uuid

import pytest
from pydantic import ValidationError

from app.contracts import (
    AgentRunState,
    OptimizerResult,
    PolicyConstraints,
    RecoveryOption,
    ToolLogEntry,
    coerce_constraints,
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


def test_all_incident_types_validate_against_optimizer_contract():
    seed = load_seed()
    scenarios = [
        {"incident_type": "RISK_AUDIT"},
        _machine_down(4),
        {
            "incident_type": "RUSH_ORDER",
            "rush_order": {
                "order_code": "ORD-RUSH-01",
                "product_code": "KAOS_SABLON",
                "qty": 10,
                "sla_deadline_minute": 240,
                "value_idr": 1200000,
                "estimated_margin_idr": 350000,
                "margin_floor_idr": 100000,
            },
        },
    ]
    for constraints in scenarios:
        result = OptimizerResult.model_validate(generate_options(seed, constraints))
        assert result.status == "OK"
        for option in result.options:
            parsed_uuid = uuid.UUID(option.simulation_id)
            assert str(parsed_uuid) == option.simulation_id


def test_coerce_constraints_normalizes_llm_payload_quirks():
    parsed = coerce_constraints(
        {
            "incident_type": "MACHINE_DOWN",
            "affected_machine": "A",
            "downtime_minutes": "240 menit",
            "rush_order": False,
            "locked_orders": "ORD-01, ORD-02",
            "forbid_subvendor": "ya",
            "max_margin_loss_idr": "Rp50.000",
            "unknown_extra_field": "ignored",
        }
    )
    assert parsed.downtime_minutes == 240
    assert parsed.rush_order is None
    assert parsed.locked_orders == ["ORD-01", "ORD-02"]
    assert parsed.forbid_subvendor is True
    assert parsed.max_margin_loss_idr == 50000


def test_coerce_constraints_supports_locked_order_codes_and_machine_aliases():
    parsed = coerce_constraints(
        {
            "incident_type": "MACHINE_DOWN",
            "affected_machine": "MCH-A",
            "downtime_minutes": 180,
            "locked_orders": ["ORD-01"],
            "locked_order_codes": ["ORD-01", "ORD-02"],
        }
    )
    assert parsed.affected_machine == "A"
    assert parsed.locked_orders == ["ORD-01", "ORD-02"]

    parsed_b = coerce_constraints(
        {
            "incident_type": "MACHINE_DOWN",
            "affected_machine": "Mesin B",
            "locked_order_codes": ["ORD-03"],
        }
    )
    assert parsed_b.affected_machine == "B"
    assert parsed_b.locked_orders == ["ORD-03"]
