"""Golden tests untuk batch optimizer deterministik (PRD v2 bagian 3.1).

Setiap test mewakili satu skenario demo yang akan diuji juri.
"""

import copy
import json

import pytest

from app.services.optimizer import (
    HORIZON_DEFAULT_MINUTES,
    NO_FEASIBLE_PLAN,
    RELAXATION_TAG,
    STRATEGY_INTERNAL,
    STRATEGY_REJECT,
    STRATEGY_SUBVENDOR,
    STRATEGY_VOUCHER,
    generate_options,
    relax_constraints,
)

from conftest import find_order, load_seed


def _machine_down(hours: int, machine: str = "A", **extra) -> dict:
    constraints = {
        "incident_type": "MACHINE_DOWN",
        "affected_machine": machine,
        "downtime_minutes": hours * 60,
    }
    constraints.update(extra)
    return constraints


def _option(result: dict, strategy: str) -> dict:
    return next(option for option in result["options"] if option["strategy"] == strategy)


# 1. Skenario utama: Mesin A mati 4 jam --------------------------------------


def test_machine_down_offers_three_trade_off_options():
    state = load_seed()
    result = generate_options(state, _machine_down(4))

    assert result["status"] == "OK"
    strategies = [option["strategy"] for option in result["options"]]
    assert strategies == [STRATEGY_INTERNAL, STRATEGY_SUBVENDOR, STRATEGY_VOUCHER]

    internal = _option(result, STRATEGY_INTERNAL)
    subvendor = _option(result, STRATEGY_SUBVENDOR)
    voucher = _option(result, STRATEGY_VOUCHER)

    assert internal["late_orders_count"] == 3
    assert internal["margin_delta_idr"] == 0

    assert subvendor["late_orders_count"] == 0
    assert subvendor["margin_delta_idr"] == -135_000
    assert sorted(subvendor["meta"]["late_order_codes"]) == []

    assert voucher["late_orders_count"] == 3
    assert voucher["margin_delta_idr"] == -45_000

    # Late lebih mahal daripada biaya sub-vendor -> agen merekomendasikan sub-vendor.
    assert result["recommended_option_code"] == subvendor["option_code"]


def test_internal_option_has_no_llm_arithmetic_drift():
    """Semua angka wajib bulat dan konsisten dengan input state."""
    state = load_seed()
    result = generate_options(state, _machine_down(4))

    for option in result["options"]:
        assert isinstance(option["margin_delta_idr"], int)
        assert isinstance(option["late_orders_count"], int)
        for slot in option["proposed_schedule"]:
            assert isinstance(slot["start_minute"], int)
            assert isinstance(slot["end_minute"], int)
            assert slot["end_minute"] - slot["start_minute"] > 0

    internal = _option(result, STRATEGY_INTERNAL)
    by_code = {slot["order_code"]: slot for slot in internal["proposed_schedule"]}
    for order in state["orders"]:
        slot = by_code[order["code"]]
        assert slot["end_minute"] - slot["start_minute"] == order["duration_minutes"]
        assert slot["late"] is (slot["end_minute"] > order["sla_deadline_minute"])


# 2. Batasan keras: tanpa sub-vendor -----------------------------------------


def test_forbid_subvendor_removes_offload_option():
    state = load_seed()
    result = generate_options(state, _machine_down(4, forbid_subvendor=True))

    strategies = [option["strategy"] for option in result["options"]]
    assert STRATEGY_SUBVENDOR not in strategies
    assert strategies == [STRATEGY_INTERNAL, STRATEGY_VOUCHER]
    # Tanpa biaya sub-vendor, opsi tanpa kerugian margin yang menang.
    assert result["recommended_option_code"] == _option(result, STRATEGY_INTERNAL)["option_code"]


# 3. Pesanan terkunci tidak boleh bergeser -----------------------------------


def test_locked_order_never_moves():
    state = load_seed()
    locked = find_order(state, "ORD-04")
    baseline = (locked["machine_code"], locked["scheduled_start"], locked["scheduled_end"])

    for constraints in (_machine_down(4), _machine_down(2, locked_orders=["ORD-02"])):
        result = generate_options(state, constraints)
        assert result["status"] == "OK"
        for option in result["options"]:
            slots = {slot["order_code"]: slot for slot in option["proposed_schedule"]}
            slot = slots["ORD-04"]
            assert (slot["machine_code"], slot["start_minute"], slot["end_minute"]) == baseline


def test_locked_order_conflicting_with_downtime_blocks_plan():
    """Lock yang menabrak downtime adalah konflik keras -> minta admin melepas kunci."""
    state = load_seed()
    result = generate_options(state, _machine_down(4, locked_orders=["ORD-02"]))
    assert result["status"] == NO_FEASIBLE_PLAN
    assert "LOCKED_ORDER_CONFLICT:ORD-02" in result["conflicts"]


def test_constraint_locked_order_is_pinned():
    state = load_seed()
    baseline = find_order(state, "ORD-02")
    expected = (baseline["machine_code"], baseline["scheduled_start"], baseline["scheduled_end"])

    result = generate_options(state, _machine_down(2, locked_orders=["ORD-02"]))
    assert result["status"] == "OK"
    for option in result["options"]:
        slots = {slot["order_code"]: slot for slot in option["proposed_schedule"]}
        assert (slots["ORD-02"]["machine_code"], slots["ORD-02"]["start_minute"], slots["ORD-02"]["end_minute"]) == expected


# 4. Invarian jadwal ----------------------------------------------------------


def test_schedule_has_no_overlap_and_stays_in_horizon():
    state = load_seed()
    result = generate_options(state, _machine_down(4, downtime_minutes=300))

    machine_codes = {machine["code"] for machine in state["machines"]}
    for option in result["options"]:
        per_machine: dict[str, list[tuple[int, int]]] = {}
        seen: list[str] = []
        for slot in option["proposed_schedule"]:
            seen.append(slot["order_code"])
            assert 0 <= slot["start_minute"] < slot["end_minute"] <= HORIZON_DEFAULT_MINUTES
            per_machine.setdefault(slot["machine_code"], []).append((slot["start_minute"], slot["end_minute"]))
        for machine, intervals in per_machine.items():
            if machine not in machine_codes:  # baris sub-vendor, tidak menempati mesin internal
                continue
            ordered = sorted(intervals)
            for index in range(len(ordered) - 1):
                assert ordered[index][1] <= ordered[index + 1][0]
        assert len(seen) == len(set(seen)) == len(state["orders"])


# 5. Determinisme -------------------------------------------------------------


def test_result_is_bit_for_bit_deterministic():
    state = load_seed()
    first = generate_options(copy.deepcopy(state), _machine_down(4))
    second = generate_options(copy.deepcopy(state), _machine_down(4))
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


# 6. Relaksasi kebijakan (maksimal 1x) ---------------------------------------


def test_infeasible_plan_then_single_relaxation():
    state = load_seed()
    # ORD-04 terkunci di Mesin B pukul 08.20-10.38, sementara Mesin B mati 4 jam.
    constraints = _machine_down(4, machine="B")

    first = generate_options(state, constraints)
    assert first["status"] == NO_FEASIBLE_PLAN
    assert "LOCKED_ORDER_CONFLICT:ORD-04" in first["conflicts"]

    relaxed = relax_constraints(constraints, first["conflicts"])
    assert relaxed["relaxed"] is True
    assert relaxed["note"].startswith(RELAXATION_TAG)
    assert relaxed["constraints"]["unlock_orders"] == ["ORD-04"]

    second = generate_options(state, relaxed["constraints"])
    assert second["status"] == "OK"
    assert second["options"], "relaksasi harus menghasilkan minimal satu opsi terukur"


# 7. Kecukupan bahan ---------------------------------------------------------


def test_material_shortage_blocks_internal_strategies():
    state = load_seed()
    state["materials"][0]["stock_qty"] = 20  # butuh 33 kg bila semua internal
    result = generate_options(state, _machine_down(4))

    assert result["status"] == "OK"
    assert [option["strategy"] for option in result["options"]] == [STRATEGY_SUBVENDOR]
    assert "MATERIAL_SHORTAGE:KAIN_COTTON" in result["conflicts"]
    assert result["recommended_option_code"] == result["options"][0]["option_code"]


# 8. Rush order --------------------------------------------------------------


def test_rush_order_can_be_accepted_or_rejected_with_cost_visibility():
    state = load_seed()
    constraints = {
        "incident_type": "RUSH_ORDER",
        "rush_order": {
            "order_code": "ORD-RUSH-01",
            "product_code": "KAOS_SABLON",
            "qty": 10,
            "sla_deadline_minute": 240,
            "value_idr": 1200000,
            "estimated_margin_idr": 350000,
            "margin_floor_idr": 0,
        },
    }
    result = generate_options(state, constraints)

    assert result["status"] == "OK"
    reject = _option(result, STRATEGY_REJECT)
    assert reject["late_orders_count"] == 0
    # Menolak rush = kehilangan potensi margin, wajib terlihat di kartu HITL.
    assert reject["margin_delta_idr"] == -350000
    assert any(item["type"] == "CUSTOMER_MESSAGE" and item["order_code"] == "ORD-RUSH-01" for item in reject["outbox_plan"])

    assert any(item["type"] == "MOCK_WEBHOOK" for item in reject["outbox_plan"])
    assert all("ORD-RUSH-01" not in slot["order_code"] for slot in reject["proposed_schedule"])


def test_rush_order_respects_margin_budget():
    state = load_seed()
    constraints = {
        "incident_type": "RUSH_ORDER",
        "max_margin_loss_idr": 200000,
        "rush_order": {
            "order_code": "ORD-RUSH-02",
            "product_code": "KAOS_SABLON",
            "qty": 40,
            "sla_deadline_minute": 200,
            "value_idr": 4800000,
            "estimated_margin_idr": 900000,
            "margin_floor_idr": 0,
        },
    }
    result = generate_options(state, constraints)
    for option in result["options"]:
        assert abs(min(option["margin_delta_idr"], 0)) <= 200000
