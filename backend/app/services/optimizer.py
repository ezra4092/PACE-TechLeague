"""Deterministic batch optimizer PACE (PRD v2, 3.1 Langkah 2).

Fungsi murni: tanpa network, tanpa DB, tanpa LLM. Seluruh aritmetika jadwal,
keterlambatan SLA, kecukupan bahan, dan selisih margin (Rp) dihitung di sini
supaya tidak ada halusinasi aritmetika dari LLM (PRD v2 bagian 2).

Kontrak keluaran: lihat docs/agent-contract.md
"""

from __future__ import annotations

import uuid
from typing import Any, Iterable

# --- konstanta kontrak -------------------------------------------------------

BASELINE_CLOCK = "08:00"
HORIZON_DEFAULT_MINUTES = 720  # 08.00 - 20.00 WIB
NO_FEASIBLE_PLAN = "NO_FEASIBLE_PLAN"
MAX_OPTIONS = 3
VOUCHER_PER_LATE_ORDER_IDR = 15_000
# Asumsi konservatif biaya penalti/kehilangan visibilitas marketplace per pesanan telat.
# Kalibrasi angka ini dari wawancara UMKM sebelum proposal dikunci.
LATE_ORDER_PENALTY_IDR = 200_000

STRATEGY_INTERNAL = "INTERNAL_RESEQUENCE"
STRATEGY_SUBVENDOR = "SUBVENDOR_OFFLOAD"
STRATEGY_VOUCHER = "RESCHEDULE_VOUCHER"
STRATEGY_REJECT = "REJECT_RUSH"

OUTBOX_SPK = "SPK_SUBVENDOR"
OUTBOX_MESSAGE = "CUSTOMER_MESSAGE"
OUTBOX_WEBHOOK = "MOCK_WEBHOOK"

RELAXATION_TAG = "[Relaksasi Kebijakan]"


# --- util --------------------------------------------------------------------


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _by_code(rows: Any) -> dict[str, dict]:
    """Normalisasi list/dict entitas menjadi dict ber-key `code`."""
    if isinstance(rows, dict):
        return {str(k): dict(v) for k, v in rows.items()}
    return {str(row["code"]): dict(row) for row in (rows or []) if isinstance(row, dict) and "code" in row}


def _horizon(state: dict) -> int:
    return _as_int(state.get("horizon_minutes"), HORIZON_DEFAULT_MINUTES)


def _free_windows(down: tuple[int, int] | None, horizon: int) -> list[tuple[int, int]]:
    """Rentang kerja mesin setelah dipotong downtime (menit relatif 08.00)."""
    if down is None:
        return [(0, horizon)]
    down_from, down_until = down
    windows: list[tuple[int, int]] = []
    if down_from > 0:
        windows.append((0, min(down_from, horizon)))
    if down_until < horizon:
        windows.append((max(down_until, 0), horizon))
    return [(start, end) for start, end in windows if end > start]


def _earliest_fit(occupied: Iterable[tuple[int, int]], windows: list[tuple[int, int]], duration: int) -> int | None:
    """Awal paling awal yang tidak bentrok di dalam daftar jendela kerja."""
    slots = sorted(occupied)
    for window_start, window_end in windows:
        start = window_start
        for occ_start, occ_end in slots:
            if occ_end <= start:
                continue
            if start + duration <= occ_start:
                return start
            start = max(start, occ_end)
        if start + duration <= window_end:
            return start
    return None


# --- penjadwalan -------------------------------------------------------------


def _place_orders(
    orders: list[dict],
    machines: dict[str, dict],
    downtime: dict[str, tuple[int, int]],
    horizon: int,
    fixed_slots: dict[str, tuple[str, int, int]] | None = None,
) -> tuple[dict[str, tuple[str, int, int]], list[str]]:
    """Greedy EDF (earliest deadline first) - deterministik, tanpa random.

    Return: (placement code -> (machine, start, end), daftar code yang tidak kebagian).
    """
    fixed = dict(fixed_slots or {})
    occupied: dict[str, list[tuple[int, int]]] = {code: [] for code in machines}
    windows = {code: _free_windows(downtime.get(code), horizon) for code in machines}

    placement: dict[str, tuple[str, int, int]] = {}
    for code, (machine, start, end) in fixed.items():
        placement[code] = (machine, start, end)
        occupied.setdefault(machine, []).append((start, end))

    unplaced: list[str] = []
    for order in sorted(orders, key=lambda row: (_as_int(row.get("sla_deadline_minute"), horizon), str(row["code"]))):
        code = str(order["code"])
        if code in placement:
            continue
        duration = _as_int(order.get("duration_minutes"))
        preferred = order.get("machine_code")
        candidates = ([preferred] if preferred in machines else []) + sorted(m for m in machines if m != preferred)
        for machine in candidates:
            start = _earliest_fit(occupied[machine], windows[machine], duration)
            if start is None:
                continue
            placement[code] = (machine, start, start + duration)
            occupied[machine].append((start, start + duration))
            break
        else:
            unplaced.append(code)
    return placement, unplaced


def _baseline_slots(orders: list[dict]) -> dict[str, tuple[str, int, int]]:
    """Posisi jadwal resmi saat ini (dipakai untuk pratinjau before vs after)."""
    slots: dict[str, tuple[str, int, int]] = {}
    for order in orders:
        start, end = order.get("scheduled_start"), order.get("scheduled_end")
        if start is None or end is None:
            continue
        slots[str(order["code"])] = (str(order.get("machine_code")), _as_int(start), _as_int(end))
    return slots


def detect_schedule_overlaps(orders: Iterable[dict]) -> list[dict]:
    """Deteksi bentrok jadwal (overlap) antar pesanan pada mesin yang sama."""
    by_machine: dict[str, list[tuple[int, int, str]]] = {}
    for order in orders:
        start, end = order.get("scheduled_start"), order.get("scheduled_end")
        machine = order.get("machine_code")
        if start is None or end is None or not machine:
            continue
        by_machine.setdefault(str(machine), []).append((_as_int(start), _as_int(end), str(order["code"])))

    overlaps: list[dict] = []
    for machine, intervals in sorted(by_machine.items()):
        intervals.sort(key=lambda item: (item[0], item[1], item[2]))
        for idx in range(len(intervals) - 1):
            s1, e1, c1 = intervals[idx]
            s2, e2, c2 = intervals[idx + 1]
            if e1 > s2:
                overlaps.append(
                    {
                        "machine_code": machine,
                        "order_codes": [c1, c2],
                        "overlap_minutes": min(e1, e2) - s2,
                    }
                )
    return overlaps


# --- kecukupan bahan ---------------------------------------------------------


def _material_requirement(orders: Iterable[dict], products: dict[str, dict]) -> dict[str, float]:
    requirement: dict[str, float] = {}
    for order in orders:
        product = products.get(str(order.get("product_code")))
        if not product:
            continue
        material = product.get("primary_material_code")
        if not material:
            continue
        usage = float(product.get("material_per_unit", 0) or 0) * _as_int(order.get("qty"))
        requirement[material] = round(requirement.get(material, 0.0) + usage, 3)
    return requirement


def check_material_feasibility(state: dict, order_codes: Iterable[str] | None = None) -> dict:
    """Evaluasi kecukupan stok bahan terhadap kebutuhan pesanan secara deterministik."""
    orders = list(state.get("orders") or [])
    if order_codes is not None:
        wanted = {str(code) for code in order_codes}
        orders = [row for row in orders if str(row.get("code")) in wanted]

    products = _by_code(state.get("products"))
    materials = _by_code(state.get("materials"))
    requirement = _material_requirement(orders, products)

    details: dict[str, dict] = {}
    shortages: list[str] = []
    for code, mat in sorted(materials.items()):
        stock = float(mat.get("stock_qty", 0) or 0)
        threshold = float(mat.get("min_stock_threshold", 0) or 0)
        needed = requirement.get(code, 0.0)
        remaining = round(stock - needed, 3)
        if needed > stock:
            status = "SHORTAGE"
            shortages.append(f"MATERIAL_SHORTAGE:{code}")
        elif remaining <= threshold:
            status = "LOW_STOCK"
        else:
            status = "AVAILABLE"
        details[code] = {
            "needed": needed,
            "stock_qty": stock,
            "remaining": remaining,
            "min_stock_threshold": threshold,
            "status": status,
        }

    for material_code, needed in sorted(requirement.items()):
        if material_code not in details and needed > 0:
            shortages.append(f"MATERIAL_SHORTAGE:{material_code}")
            details[material_code] = {
                "needed": needed,
                "stock_qty": 0.0,
                "remaining": round(-needed, 3),
                "min_stock_threshold": 0.0,
                "status": "SHORTAGE",
            }

    return {"feasible": not shortages, "shortages": shortages, "materials": details}


def _material_shortages(orders: Iterable[dict], state: dict) -> list[str]:
    products = _by_code(state.get("products"))
    materials = _by_code(state.get("materials"))
    requirement = _material_requirement(orders, products)
    conflicts: list[str] = []
    for material_code, needed in sorted(requirement.items()):
        stock = float(materials.get(material_code, {}).get("stock_qty", 0) or 0)
        if needed > stock:
            conflicts.append(f"MATERIAL_SHORTAGE:{material_code}")
    return conflicts


# --- perakitan opsi ----------------------------------------------------------


def _build_option(
    *,
    option_code: str,
    title: str,
    strategy: str,
    orders: list[dict],
    placement: dict[str, tuple[str, int, int]],
    baseline: dict[str, tuple[str, int, int]],
    vendor: dict | None,
    vendor_codes: frozenset[str] = frozenset(),
    voucher_codes: frozenset[str] = frozenset(),
    rejected_codes: frozenset[str] = frozenset(),
) -> dict:
    vendor_code = vendor.get("code") if vendor else None
    vendor_cost_per_order = _as_int(vendor.get("extra_cost_per_order_idr")) if vendor else 0
    vendor_cost_per_hour = _as_int(vendor.get("extra_cost_per_hour_idr")) if vendor else 0
    lead_time = _as_int(vendor.get("lead_time_minutes")) if vendor else 0
    voucher_cost = VOUCHER_PER_LATE_ORDER_IDR

    order_index = {str(o["code"]): o for o in orders}
    schedule: list[dict] = []
    outbox: list[dict] = []
    affected: list[str] = []
    late_codes: list[str] = []
    floor_breaches: list[str] = []
    total_cost = 0

    for code in sorted(order_index):
        order = order_index[code]
        if code in rejected_codes:
            continue
        to_vendor = code in vendor_codes
        if to_vendor:
            machine, start, end = str(vendor_code), 0, lead_time
        else:
            machine, start, end = placement[code]

        cost = 0
        order_vendor_cost = 0
        if to_vendor:
            order_vendor_cost = vendor_cost_per_order
            if vendor_cost_per_hour > 0:
                order_vendor_cost += round(vendor_cost_per_hour * _as_int(order.get("duration_minutes")) / 60)
            cost += order_vendor_cost
        if code in voucher_codes:
            cost += voucher_cost
        total_cost += cost

        sla_deadline = _as_int(order.get("sla_deadline_minute"), HORIZON_DEFAULT_MINUTES)
        is_late = end > sla_deadline
        if is_late:
            late_codes.append(code)
        if _as_int(order.get("estimated_margin_idr")) - cost < _as_int(order.get("margin_floor_idr")):
            floor_breaches.append(code)

        previous = baseline.get(code)
        if previous is None or previous != (machine, start, end):
            affected.append(code)

        schedule.append(
            {
                "machine_code": machine,
                "order_code": code,
                "start_minute": _as_int(start),
                "end_minute": _as_int(end),
                "sla_deadline_minute": sla_deadline,
                "late": is_late,
            }
        )

        if to_vendor:
            outbox.append(
                {
                    "type": OUTBOX_SPK,
                    "order_code": code,
                    "vendor_code": vendor_code,
                    "cost_idr": order_vendor_cost,
                    "deadline_minute": lead_time,
                }
            )
        if code in voucher_codes:
            outbox.append(
                {
                    "type": OUTBOX_MESSAGE,
                    "order_code": code,
                    "template": "RESCHEDULE_VOUCHER",
                    "voucher_idr": voucher_cost,
                }
            )

    for code in sorted(rejected_codes):
        outbox.append(
            {
                "type": OUTBOX_MESSAGE,
                "order_code": code,
                "template": "REJECT_RUSH_ORDER",
                "forgone_margin_idr": _as_int(order_index[code].get("estimated_margin_idr")),
            }
        )

    # Rush order yang ditolak = opportunity cost, wajib ikut dihitung agar adil dibanding opsi lain.
    forgone_margin = sum(_as_int(order_index[code].get("estimated_margin_idr")) for code in rejected_codes)

    if outbox:
        outbox.append(
            {"type": OUTBOX_WEBHOOK, "order_codes": sorted({item["order_code"] for item in outbox})}
        )

    margin_delta = -(total_cost + forgone_margin)
    return {
        "simulation_id": str(uuid.uuid4()),
        "option_code": option_code,
        "title": title,
        "strategy": strategy,
        "affected_order_codes": affected,
        "late_orders_count": len(late_codes),
        "margin_delta_idr": margin_delta,
        "violates_margin_floor": bool(floor_breaches),
        "proposed_schedule": schedule,
        "outbox_plan": outbox,
        "rationale": _rationale(
            strategy=strategy,
            late_codes=late_codes,
            vendor_codes=sorted(vendor_codes),
            voucher_codes=sorted(voucher_codes),
            rejected_codes=sorted(rejected_codes),
            margin_delta=margin_delta,
            floor_breaches=sorted(floor_breaches),
        ),
        "meta": {
            "vendor_cost_idr": vendor_cost_per_order,
            "voucher_cost_idr": voucher_cost,
            "late_order_codes": sorted(late_codes),
            "margin_floor_breach_codes": sorted(floor_breaches),
        },
    }

def _rationale(
    *,
    strategy: str,
    late_codes: list[str],
    vendor_codes: list[str],
    voucher_codes: list[str],
    rejected_codes: list[str],
    margin_delta: int,
    floor_breaches: list[str],
) -> str:
    if strategy == STRATEGY_INTERNAL:
        head = "Semua pesanan tetap di mesin internal dan diurutkan ulang menurut deadline SLA"
    elif strategy == STRATEGY_SUBVENDOR:
        head = f"{len(vendor_codes)} pesanan dialihdayakan ke sub-vendor ({', '.join(vendor_codes)})"
    elif strategy == STRATEGY_VOUCHER:
        head = "Jadwal internal diterima apa adanya; pembeli ditawari reschedule + voucher"
    elif strategy == STRATEGY_REJECT:
        head = f"Rush order ditolak ({', '.join(rejected_codes)}) agar antrean berjalan tetap aman"
    else:
        head = strategy

    if late_codes:
        body = f"{len(late_codes)} pesanan tetap melewati SLA ({', '.join(late_codes)})"
    else:
        body = "tidak ada pesanan yang melewati SLA"
    if voucher_codes:
        body += f"; voucher Rp{VOUCHER_PER_LATE_ORDER_IDR:,} untuk {', '.join(voucher_codes)}"
    tail = f"selisih margin Rp{margin_delta:,}".replace(",", ".")
    if floor_breaches:
        tail += f" (melanggar margin floor: {', '.join(floor_breaches)})"
    return f"{head}: {body}; {tail}.".replace("; ;", ";")


def _with_rush(state: dict, constraints: dict) -> tuple[list[dict], str | None]:
    """Sisipkan rush order ke daftar pesanan jika insidennya RUSH_ORDER."""
    orders = [dict(row) for row in (state.get("orders") or [])]
    rush = constraints.get("rush_order") or {}
    if constraints.get("incident_type") != "RUSH_ORDER" or not rush:
        return orders, None

    products = _by_code(state.get("products"))
    product = products.get(str(rush.get("product_code")), {})
    qty = _as_int(rush.get("qty"), 1)
    duration = rush.get("duration_minutes")
    if duration is None:
        computed = _as_int(product.get("setup_minutes")) + _as_int(product.get("minutes_per_unit")) * qty
        duration = computed if computed > 0 else 60
    raw_value = _as_int(rush.get("value_idr"))
    raw_margin = _as_int(rush.get("estimated_margin_idr"))
    value_idr = raw_value if raw_value > 0 else qty * 120_000
    estimated_margin_idr = raw_margin if raw_margin > 0 else qty * 35_000
    if rush.get("margin_floor_idr") is not None:
        margin_floor_idr = _as_int(rush.get("margin_floor_idr"))
    elif raw_margin > 0:
        margin_floor_idr = 0
    else:
        margin_floor_idr = min(100_000, int(estimated_margin_idr * 0.5))

    order = {
        "code": str(rush.get("order_code") or "ORD-RUSH"),
        "product_code": rush.get("product_code"),
        "qty": qty,
        "machine_code": rush.get("machine_code"),
        "duration_minutes": max(1, _as_int(duration, 60)),
        "sla_deadline_minute": _as_int(rush.get("sla_deadline_minute"), HORIZON_DEFAULT_MINUTES),
        "value_idr": value_idr,
        "estimated_margin_idr": estimated_margin_idr,
        "margin_floor_idr": margin_floor_idr,
        "scheduled_start": None,
        "scheduled_end": None,
        "is_locked": bool(rush.get("is_locked", False)),
        "is_rush": True,
        "status": "ON_TRACK",
    }
    orders.append(order)
    return orders, order["code"]


def _downtime_map(machines: dict[str, dict], constraints: dict, horizon: int) -> dict[str, tuple[int, int]]:
    """Gabungan downtime dari parameter insiden dan status mesin di state."""
    downtime: dict[str, tuple[int, int]] = {}
    machine_code = constraints.get("affected_machine")
    minutes = _as_int(constraints.get("downtime_minutes"), 0)
    if machine_code and minutes > 0:
        downtime[str(machine_code)] = (0, min(minutes, horizon))

    for code, machine in machines.items():
        if str(machine.get("status", "ACTIVE")).upper() != "DOWN":
            continue
        start = _as_int(machine.get("down_from"), 0)
        until = _as_int(machine.get("down_until"), horizon)
        previous = downtime.get(code)
        if previous:
            start, until = min(start, previous[0]), max(until, previous[1])
        downtime[code] = (start, min(until, horizon))
    return downtime


# --- orkestrasi --------------------------------------------------------------


def _empty_result(conflicts: list[str], baseline: dict[str, tuple[str, int, int]]) -> dict:
    return {
        "status": NO_FEASIBLE_PLAN,
        "options": [],
        "recommended_option_code": None,
        "conflicts": sorted(set(conflicts)),
        "baseline_schedule": _schedule_rows(baseline),
    }


def _schedule_rows(slots: dict[str, tuple[str, int, int]]) -> list[dict]:
    return [
        {"machine_code": machine, "order_code": code, "start_minute": start, "end_minute": end}
        for code, (machine, start, end) in sorted(slots.items())
    ]


def generate_options(state: dict, constraints: dict | None = None) -> dict:
    """Hasilkan maksimal 3 opsi pemulihan yang valid secara deterministik.

    `state` = salinan `session_workspaces.state_json`.
    `constraints` = hasil ekstraksi `PolicyConstraints` (bahasa alami -> skema).
    """
    constraints = dict(constraints or {})
    horizon = _horizon(state)
    machines = _by_code(state.get("machines"))
    vendors = _by_code(state.get("sub_vendors"))
    orders, _rush_code = _with_rush(state, constraints)
    baseline = _baseline_slots([row for row in (state.get("orders") or [])])
    conflicts: list[str] = []

    vendor_code = constraints.get("subvendor_code") or (sorted(vendors)[0] if vendors else None)
    vendor = vendors.get(vendor_code) if vendor_code else None
    downtime = _downtime_map(machines, constraints, horizon)
    sla_by_code = {str(o["code"]): _as_int(o.get("sla_deadline_minute"), horizon) for o in orders}
    duration_by_code = {str(o["code"]): _as_int(o.get("duration_minutes")) for o in orders}

    unlocked = {str(code) for code in (constraints.get("unlock_orders") or [])}
    locked = {str(code) for code in (constraints.get("locked_orders") or [])}
    locked |= {str(o["code"]) for o in orders if o.get("is_locked")}
    locked -= unlocked

    fixed: dict[str, tuple[str, int, int]] = {}
    for code in sorted(locked):
        slot = baseline.get(code)
        if slot is None:
            continue
        machine, start, end = slot
        if machine not in machines or not any(
            ws <= start and end <= we for ws, we in _free_windows(downtime.get(machine), horizon)
        ):
            conflicts.append(f"LOCKED_ORDER_CONFLICT:{code}")
            continue
        overlaps_fixed = any(
            prev_machine == machine and start < prev_end and prev_start < end
            for prev_machine, prev_start, prev_end in fixed.values()
        )
        if overlaps_fixed:
            conflicts.append(f"LOCKED_ORDER_CONFLICT:{code}")
            continue
        fixed[code] = slot
    if conflicts:
        return _empty_result(conflicts, baseline)

    place_all, unplaced = _place_orders(orders, machines, downtime, horizon, fixed)
    if unplaced:
        conflicts.append("HORIZON_OVERFLOW:" + ",".join(sorted(unplaced)))

    candidates: list[dict] = []

    # Opsi A - semua pesanan tetap internal, urut ulang menurut SLA.
    if not unplaced:
        shortages = _material_shortages(orders, state)
        if shortages:
            conflicts.extend(shortages)
        else:
            candidates.append(
                _build_option(
                    option_code="A",
                    title="Internal Resequence",
                    strategy=STRATEGY_INTERNAL,
                    orders=orders,
                    placement=place_all,
                    baseline=baseline,
                    vendor=vendor,
                )
            )

    # Opsi B - alih daya pesanan yang telat / tidak kebagian slot ke sub-vendor.
    if vendor and not constraints.get("forbid_subvendor"):
        rescue = sorted(
            (set(unplaced) | {code for code, (_m, _s, end) in place_all.items() if end > sla_by_code[code]})
            - set(fixed)
        )
        rescue_minutes = sum(duration_by_code[code] for code in rescue)
        capacity = _as_int(vendor.get("daily_capacity_minutes"), horizon)
        if rescue:
            if rescue_minutes > capacity:
                conflicts.append("SUBVENDOR_CAPACITY:insufficient")
            else:
                kept_internal = [o for o in orders if str(o["code"]) not in rescue]
                place_internal, unplaced_internal = _place_orders(kept_internal, machines, downtime, horizon, fixed)
                if unplaced_internal:
                    conflicts.append("HORIZON_OVERFLOW:" + ",".join(sorted(unplaced_internal)))
                else:
                    shortages = _material_shortages(kept_internal, state)
                    if shortages:
                        conflicts.extend(shortages)
                    else:
                        candidates.append(
                            _build_option(
                                option_code="B",
                                title="Sub-Vendor Offload",
                                strategy=STRATEGY_SUBVENDOR,
                                orders=orders,
                                placement=place_internal,
                                baseline=baseline,
                                vendor=vendor,
                                vendor_codes=frozenset(rescue),
                            )
                        )

    # Opsi C - terima keterlambatan, kirim reschedule + voucher ke pembeli.
    if not unplaced:
        late_now = {code for code, (_m, _s, end) in place_all.items() if end > sla_by_code[code]}
        if late_now:
            shortages = _material_shortages(orders, state)
            if not shortages:
                candidates.append(
                    _build_option(
                        option_code="C",
                        title="Reschedule + Voucher",
                        strategy=STRATEGY_VOUCHER,
                        orders=orders,
                        placement=place_all,
                        baseline=baseline,
                        vendor=vendor,
                        voucher_codes=frozenset(late_now),
                    )
                )

    # Opsi D - tolak rush order, jadwal berjalan tidak diusik.
    rush_codes = frozenset(str(o["code"]) for o in orders if o.get("is_rush"))
    if rush_codes:
        running_orders = [o for o in orders if str(o["code"]) not in rush_codes]
        place_running, unplaced_running = _place_orders(running_orders, machines, downtime, horizon, fixed)
        if unplaced_running:
            conflicts.append("HORIZON_OVERFLOW:" + ",".join(sorted(unplaced_running)))
        else:
            shortages = _material_shortages(running_orders, state)
            if shortages:
                conflicts.extend(shortages)
            else:
                candidates.append(
                    _build_option(
                        option_code="D",
                        title="Tolak Rush Order",
                        strategy=STRATEGY_REJECT,
                        orders=orders,
                        placement=place_running,
                        baseline=baseline,
                        vendor=vendor,
                        rejected_codes=rush_codes,
                    )
                )

    # Filter batasan keras: margin floor dan anggaran kerugian margin.
    max_loss = constraints.get("max_margin_loss_idr")
    valid: list[dict] = []
    for option in candidates:
        if option["violates_margin_floor"]:
            conflicts.append(f"MARGIN_FLOOR_BREACH:{option['option_code']}")
            continue
        if max_loss is not None and abs(min(option["margin_delta_idr"], 0)) > _as_int(max_loss):
            conflicts.append(f"MARGIN_BUDGET_EXCEEDED:{option['option_code']}")
            continue
        valid.append(option)

    # Prioritaskan opsi yang relevan dengan jenis insiden, lalu batasi 3 kartu HITL.
    priority = {"A": 0, "B": 1, "C": 2, "D": 3}
    if constraints.get("incident_type") == "RUSH_ORDER":
        priority = {"A": 0, "B": 1, "D": 2, "C": 3}
    valid.sort(key=lambda row: priority.get(row["option_code"], 9))

    valid = valid[:MAX_OPTIONS]
    if not valid:
        return _empty_result(conflicts or ["NO_VALID_STRATEGY"], baseline)

    best = min(
        valid,
        key=lambda row: (
            row["late_orders_count"] * LATE_ORDER_PENALTY_IDR + abs(row["margin_delta_idr"]),
            row["option_code"],
        ),
    )
    return {
        "status": "OK",
        "options": valid,
        "recommended_option_code": best["option_code"],
        "recommended_reason": best["rationale"],
        "conflicts": sorted(set(conflicts)),
        "baseline_schedule": _schedule_rows(baseline),
    }


def relax_constraints(
    constraints: dict | None,
    conflicts: list[str] | None = None,
    *,
    hard_constraints: dict | None = None,
) -> dict:
    """Satu langkah relaksasi kebijakan (PRD v2 3.1 Langkah 2b, maksimal 1x).

    Bila `hard_constraints` diberikan (mis. batasan eksplisit admin dari tombol
    Tolak HITL), batasan tersebut dilindungi dan tidak boleh dilonggarkan oleh
    relaksasi adaptif.
    """
    relaxed = dict(constraints or {})
    conflicts = conflicts or []
    hard = dict(hard_constraints or {})

    hard_locked: set[str] = set()
    for locked_key in ("locked_orders", "locked_order_codes"):
        value = hard.get(locked_key)
        if isinstance(value, str) and value.strip():
            hard_locked.update(item.strip() for item in value.split(",") if item.strip())
        elif isinstance(value, (list, tuple, set)):
            hard_locked.update(str(item).strip() for item in value if str(item).strip())
    hard_forbid_subvendor = hard.get("forbid_subvendor") is True
    hard_max_loss = hard.get("max_margin_loss_idr") is not None

    conflicting_locks = sorted(
        item.split(":", 1)[1] for item in conflicts if item.startswith("LOCKED_ORDER_CONFLICT:")
    )
    relaxable_locks = [code for code in conflicting_locks if code not in hard_locked]

    if relaxable_locks:
        unlocked = sorted({*(relaxed.get("unlock_orders") or []), *relaxable_locks})
        relaxed["unlock_orders"] = unlocked
        note = f"{RELAXATION_TAG} Melepas kunci {', '.join(relaxable_locks)} agar jadwal bisa diselamatkan."
    elif relaxed.get("forbid_subvendor") and not hard_forbid_subvendor:
        relaxed["forbid_subvendor"] = False
        note = f"{RELAXATION_TAG} Sub-vendor diizinkan kembali sebagai opsi terakhir."
    elif relaxed.get("max_margin_loss_idr") is not None and not hard_max_loss:
        raised = int(round(_as_int(relaxed["max_margin_loss_idr"]) * 1.25))
        relaxed["max_margin_loss_idr"] = raised
        note = f"{RELAXATION_TAG} Batas kerugian margin dinaikkan 25% menjadi Rp{raised}."
    elif _as_int(relaxed.get("downtime_minutes")) > 0:
        halved = _as_int(relaxed.get("downtime_minutes")) // 2
        relaxed["downtime_minutes"] = halved
        note = f"{RELAXATION_TAG} Asumsi downtime dipotong menjadi {halved} menit."
    else:
        return {
            "constraints": relaxed,
            "note": f"{RELAXATION_TAG} Batasan eksplisit admin (hard constraints) dipertahankan tanpa pelonggaran.",
            "relaxed": False,
        }
    return {"constraints": relaxed, "note": note, "relaxed": True}


