"""Golden tests untuk batch optimizer deterministik (PRD v2 bagian 3.1).

Setiap test mewakili satu skenario demo yang akan diuji juri.
"""

import copy
import json
import uuid
from typing import Any

import pytest

from app.contracts import OptimizerResult
from app.services.optimizer import (
    BASELINE_CLOCK,
    HORIZON_DEFAULT_MINUTES,
    MAX_OPTIONS,
    NO_FEASIBLE_PLAN,
    RELAXATION_TAG,
    STRATEGY_INTERNAL,
    STRATEGY_REJECT,
    STRATEGY_SUBVENDOR,
    STRATEGY_VOUCHER,
    VOUCHER_PER_LATE_ORDER_IDR,
    check_material_feasibility,
    detect_schedule_overlaps,
    generate_options,
    relax_constraints,
)
from app.services.simulation_store import (
    InMemorySimulationStore,
    PostgresSimulationStore,
    persist_simulations,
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

    def _strip_sim_ids(payload: dict) -> tuple[dict, list[str]]:
        cloned = copy.deepcopy(payload)
        ids = [opt.pop("simulation_id") for opt in cloned["options"]]
        return cloned, ids

    clean_first, ids_first = _strip_sim_ids(first)
    clean_second, ids_second = _strip_sim_ids(second)
    assert json.dumps(clean_first, sort_keys=True) == json.dumps(clean_second, sort_keys=True)
    for sim_id in ids_first + ids_second:
        assert str(uuid.UUID(sim_id)) == sim_id
    assert len(set(ids_first)) == len(ids_first)
    assert set(ids_first).isdisjoint(set(ids_second))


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


# 9. Kasus tambahan & edge case PRD v2.1 --------------------------------------


def test_normal_schedule_without_conflicts_risk_audit():
    assert BASELINE_CLOCK == "08:00"
    assert HORIZON_DEFAULT_MINUTES == 720
    assert VOUCHER_PER_LATE_ORDER_IDR == 15_000

    state = load_seed()
    result = generate_options(state, {"incident_type": "RISK_AUDIT"})
    validated = OptimizerResult.model_validate(result)

    assert validated.status == "OK"
    assert [opt.strategy for opt in validated.options] == [STRATEGY_INTERNAL]
    opt = validated.options[0]
    assert opt.late_orders_count == 0
    assert opt.margin_delta_idr == 0
    assert opt.violates_margin_floor is False
    assert validated.recommended_option_code == "A"
    assert detect_schedule_overlaps(state["orders"]) == []


def test_baseline_overlap_detected_and_resolved_for_unlocked_orders():
    state = load_seed()
    # Buat ORD-02 bentrok dengan ORD-01 di Mesin A (0..154 vs 100..182)
    find_order(state, "ORD-02")["scheduled_start"] = 100
    find_order(state, "ORD-02")["scheduled_end"] = 182

    overlaps = detect_schedule_overlaps(state["orders"])
    assert len(overlaps) == 1
    assert overlaps[0]["machine_code"] == "A"
    assert overlaps[0]["order_codes"] == ["ORD-01", "ORD-02"]
    assert overlaps[0]["overlap_minutes"] == 54

    result = generate_options(state, {"incident_type": "RISK_AUDIT"})
    assert result["status"] == "OK"
    slots = [s for s in result["options"][0]["proposed_schedule"] if s["machine_code"] == "A"]
    ordered = sorted((s["start_minute"], s["end_minute"]) for s in slots)
    for idx in range(len(ordered) - 1):
        assert ordered[idx][1] <= ordered[idx + 1][0]


def test_overlapping_locked_orders_produce_no_feasible_plan():
    state = load_seed()
    find_order(state, "ORD-02")["scheduled_start"] = 100
    find_order(state, "ORD-02")["scheduled_end"] = 182

    result = generate_options(
        state,
        {"incident_type": "RISK_AUDIT", "locked_orders": ["ORD-01", "ORD-02"]},
    )
    assert result["status"] == NO_FEASIBLE_PLAN
    assert result["options"] == []
    assert any(c.startswith("LOCKED_ORDER_CONFLICT:") for c in result["conflicts"])


def test_machine_down_status_in_state_triggers_domino_lateness():
    state = load_seed()
    state["machines"][0]["status"] = "DOWN"
    state["machines"][0]["down_from"] = 0
    state["machines"][0]["down_until"] = 240

    result = generate_options(state, {"incident_type": "RISK_AUDIT"})
    assert result["status"] == "OK"
    internal = _option(result, STRATEGY_INTERNAL)
    assert internal["late_orders_count"] == 3
    assert [opt["strategy"] for opt in result["options"]] == [
        STRATEGY_INTERNAL,
        STRATEGY_SUBVENDOR,
        STRATEGY_VOUCHER,
    ]


def test_sla_boundary_exact_deadline_is_not_late():
    state = load_seed()
    # ORD-01 pada baseline normal selesai di menit 154.
    find_order(state, "ORD-01")["sla_deadline_minute"] = 154
    on_time_res = generate_options(state, {"incident_type": "RISK_AUDIT"})
    slots_on_time = {s["order_code"]: s for s in on_time_res["options"][0]["proposed_schedule"]}
    assert slots_on_time["ORD-01"]["end_minute"] == 154
    assert slots_on_time["ORD-01"]["late"] is False

    find_order(state, "ORD-01")["sla_deadline_minute"] = 153
    late_res = generate_options(state, {"incident_type": "RISK_AUDIT"})
    internal = _option(late_res, STRATEGY_INTERNAL)
    slots_late = {s["order_code"]: s for s in internal["proposed_schedule"]}
    assert slots_late["ORD-01"]["late"] is True
    assert internal["late_orders_count"] >= 1


def test_margin_floor_violation_filters_options_and_can_exhaust_plan():
    state = load_seed()
    # ORD-01 margin 840.000: jika floor 830.000, sub-vendor (-45.000) & voucher (-15.000) melanggar floor.
    find_order(state, "ORD-01")["margin_floor_idr"] = 830_000
    result = generate_options(state, _machine_down(4))
    assert result["status"] == "OK"
    assert [opt["strategy"] for opt in result["options"]] == [STRATEGY_INTERNAL]
    assert "MARGIN_FLOOR_BREACH:B" in result["conflicts"]
    assert "MARGIN_FLOOR_BREACH:C" in result["conflicts"]

    # Jika estimated_margin_idr bahkan sudah di bawah margin_floor_idr, semua opsi melanggar.
    find_order(state, "ORD-01")["margin_floor_idr"] = 900_000
    blocked = generate_options(state, _machine_down(4))
    assert blocked["status"] == NO_FEASIBLE_PLAN
    assert "MARGIN_FLOOR_BREACH:A" in blocked["conflicts"]


def test_subvendor_rescues_unplaced_orders_and_enforces_capacity():
    state = load_seed()
    # Mesin A mati 10 jam (600 menit) + Mesin B mati 8 jam (480 menit) setelah ORD-04 -> ada order unplaced internal.
    state["machines"][1]["status"] = "DOWN"
    state["machines"][1]["down_from"] = 150
    state["machines"][1]["down_until"] = 630

    # Besarkan kapasitas sub-vendor agar bisa menampung rescue, verifikasi order unplaced tetap masuk schedule.
    state["sub_vendors"][0]["daily_capacity_minutes"] = 900
    res_ok = generate_options(state, _machine_down(10, machine="A"))
    assert res_ok["status"] == "OK"
    subvendor = _option(res_ok, STRATEGY_SUBVENDOR)
    scheduled_codes = {s["order_code"] for s in subvendor["proposed_schedule"]}
    assert scheduled_codes == {o["code"] for o in state["orders"]}
    assert any(item["type"] == "SPK_SUBVENDOR" for item in subvendor["outbox_plan"])

    # Jika kapasitas sub-vendor kecil dan internal overflow, hasil harus NO_FEASIBLE_PLAN.
    state["sub_vendors"][0]["daily_capacity_minutes"] = 60
    res_fail = generate_options(state, _machine_down(10, machine="A"))
    assert res_fail["status"] == NO_FEASIBLE_PLAN
    assert "SUBVENDOR_CAPACITY:insufficient" in res_fail["conflicts"]


def test_rush_order_accepted_cleanly_and_max_options_capped_at_three():
    state = load_seed()
    # Deadline longgar agar masuk internal tanpa telat -> Opsi A (accepted) + Opsi D (rejected)
    constraints_ok = {
        "incident_type": "RUSH_ORDER",
        "rush_order": {
            "order_code": "ORD-RUSH-FIT",
            "product_code": "UNKNOWN_PRODUCT",
            "qty": 5,
            "sla_deadline_minute": 720,
            "value_idr": 600000,
            "estimated_margin_idr": 200000,
            "margin_floor_idr": 0,
        },
    }
    res_fit = generate_options(state, constraints_ok)
    assert res_fit["status"] == "OK"
    internal = _option(res_fit, STRATEGY_INTERNAL)
    assert internal["late_orders_count"] == 0
    assert internal["margin_delta_idr"] == 0
    rush_slot = next(s for s in internal["proposed_schedule"] if s["order_code"] == "ORD-RUSH-FIT")
    assert rush_slot["end_minute"] - rush_slot["start_minute"] == 60  # fallback duration saat produk tak dikenal

    # Deadline sangat ketat sehingga memicu A (telat), B (sub-vendor), C (voucher), D (tolak) -> max 3 opsi.
    constraints_tight = {
        "incident_type": "RUSH_ORDER",
        "rush_order": {
            "order_code": "ORD-RUSH-TIGHT",
            "product_code": "KAOS_SABLON",
            "qty": 10,
            "sla_deadline_minute": 30,
            "value_idr": 1200000,
            "estimated_margin_idr": 350000,
            "margin_floor_idr": 0,
        },
    }
    res_tight = generate_options(state, constraints_tight)
    assert res_tight["status"] == "OK"
    assert len(res_tight["options"]) <= MAX_OPTIONS
    assert [opt["option_code"] for opt in res_tight["options"]] == ["A", "B", "D"]


def test_rush_order_without_explicit_margin_computes_default_opportunity_cost():
    state = load_seed()
    constraints = {
        "incident_type": "RUSH_ORDER",
        "rush_order": {
            "order_code": "ORD-RUSH",
            "product_code": "KAOS_SABLON",
            "qty": 10,
            "sla_deadline_minute": 240,
        },
    }
    res = generate_options(state, constraints)
    assert res["status"] == "OK"
    reject_opt = _option(res, STRATEGY_REJECT)
    assert reject_opt["margin_delta_idr"] == -350_000


def test_material_feasibility_check_and_full_shortage_no_feasible_plan():
    state = load_seed()
    # Total qty seed = 24+12+36+18+30+12 = 132 pcs -> butuh 33.0 kg KAIN_COTTON (stock 40 -> sisa 7 <= min 10 -> LOW_STOCK)
    report = check_material_feasibility(state)
    assert report["feasible"] is True
    assert report["materials"]["KAIN_COTTON"]["needed"] == 33.0
    assert report["materials"]["KAIN_COTTON"]["status"] == "LOW_STOCK"

    # Jika stok hanya 5 kg, bahkan Opsi B (offload 3 order) masih butuh 15 kg -> NO_FEASIBLE_PLAN
    state["materials"][0]["stock_qty"] = 5
    report_short = check_material_feasibility(state)
    assert report_short["feasible"] is False
    assert "MATERIAL_SHORTAGE:KAIN_COTTON" in report_short["shortages"]

    blocked = generate_options(state, _machine_down(4))
    assert blocked["status"] == NO_FEASIBLE_PLAN
    assert "MATERIAL_SHORTAGE:KAIN_COTTON" in blocked["conflicts"]


def test_relax_constraints_escalation_branches():
    step1 = relax_constraints(
        {"forbid_subvendor": True, "max_margin_loss_idr": 40000, "downtime_minutes": 240},
        ["LOCKED_ORDER_CONFLICT:ORD-04"],
    )
    assert step1["constraints"]["unlock_orders"] == ["ORD-04"]

    step2 = relax_constraints({"forbid_subvendor": True, "max_margin_loss_idr": 40000, "downtime_minutes": 240}, [])
    assert step2["constraints"]["forbid_subvendor"] is False

    step3 = relax_constraints({"forbid_subvendor": False, "max_margin_loss_idr": 40000, "downtime_minutes": 240}, [])
    assert step3["constraints"]["max_margin_loss_idr"] == 50000

    step4 = relax_constraints({"forbid_subvendor": False, "downtime_minutes": 240}, [])
    assert step4["constraints"]["downtime_minutes"] == 120
    assert step4["note"].startswith(RELAXATION_TAG)


def test_relax_constraints_preserves_explicit_admin_hard_constraints():
    hard = {
        "locked_order_codes": ["ORD-02"],
        "forbid_subvendor": True,
        "max_margin_loss_idr": 40000,
    }
    base = {
        "locked_orders": ["ORD-02"],
        "forbid_subvendor": True,
        "max_margin_loss_idr": 40000,
        "downtime_minutes": 240,
    }
    # Konflik pada lock admin + forbid_subvendor + max_margin_loss tidak boleh dilonggarkan;
    # hanya asumsi soft `downtime_minutes` yang boleh dipotong 50%.
    res = relax_constraints(base, ["LOCKED_ORDER_CONFLICT:ORD-02"], hard_constraints=hard)
    assert res["relaxed"] is True
    assert res["constraints"].get("unlock_orders", []) == []
    assert res["constraints"]["forbid_subvendor"] is True
    assert res["constraints"]["max_margin_loss_idr"] == 40000
    assert res["constraints"]["downtime_minutes"] == 120

    # Bila downtime sudah 0 dan semua tersisa adalah hard constraint -> relaxed=False.
    locked_only = relax_constraints(
        {**base, "downtime_minutes": 0},
        ["LOCKED_ORDER_CONFLICT:ORD-02"],
        hard_constraints=hard,
    )
    assert locked_only["relaxed"] is False
    assert locked_only["constraints"]["forbid_subvendor"] is True
    assert locked_only["constraints"]["max_margin_loss_idr"] == 40000
    assert locked_only["note"].startswith(RELAXATION_TAG)


def test_simulation_id_and_separate_simulation_store_adapter():
    state = load_seed()
    result = generate_options(state, _machine_down(4))
    store = InMemorySimulationStore()

    saved = persist_simulations(
        store,
        result,
        run_id="run-123",
        state=state,
        draft_messages={"B": "Halo Kak, pesanan dialihkan ke mitra agar tepat waktu."},
    )
    assert len(saved) == len(result["options"]) == 3
    by_run = store.list_by_run("run-123")
    assert len(by_run) == 3

    for option, row in zip(result["options"], saved):
        sim_id = option["simulation_id"]
        assert str(uuid.UUID(sim_id)) == sim_id
        assert row["simulation_id"] == sim_id
        assert row["id"] == sim_id
        assert row["approval_status"] == "PENDING"
        fetched = store.get_by_id(sim_id)
        assert fetched is not None
        assert fetched["margin_delta_idr"] == option["margin_delta_idr"]
        assert len(fetched["proposed_state_json"]["orders"]) == len(state["orders"])

    subvendor_row = next(row for row in saved if row["option_code"] == "B")
    assert subvendor_row["requires_spk"] is True
    assert len(subvendor_row["spk_payload"]) == 3
    assert subvendor_row["draft_customer_message"] == "Halo Kak, pesanan dialihkan ke mitra agar tepat waktu."

    # NO_FEASIBLE_PLAN tidak menulis baris ke store.
    empty_res = generate_options(state, _machine_down(4, machine="B"))
    assert persist_simulations(store, empty_res, run_id="run-empty", state=state) == []

    # Verifikasi PostgresSimulationStore dapat dipanggil dengan mock connection tanpa network/Supabase.
    executed_queries: list[tuple[str, Any]] = []

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params):
            executed_queries.append((sql, params))

    class _FakeConn:
        def __init__(self):
            self.committed = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return _FakeCursor()

        def commit(self):
            self.committed = True

    fake_conn = _FakeConn()
    pg_store = PostgresSimulationStore(lambda: fake_conn)
    pg_saved = persist_simulations(pg_store, result, run_id="run-pg", state=state)
    assert len(pg_saved) == 3
    assert fake_conn.committed is True
    assert len(executed_queries) == 3
