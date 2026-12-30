"""Kalkulasi status dashboard deterministik (ON_TRACK / AT_RISK / LATE & stok bahan)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.schemas import DashboardKpi, DashboardResponse
from app.services.optimizer import (
    BASELINE_CLOCK,
    HORIZON_DEFAULT_MINUTES,
    check_material_feasibility,
    detect_schedule_overlaps,
)

AT_RISK_BUFFER_MINUTES = 30


def _as_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _format_baseline_clock(raw: dict[str, Any]) -> str:
    clock = raw.get("baseline_clock")
    if isinstance(clock, str) and clock.strip():
        return clock.strip()
    clock_min = raw.get("baseline_clock_min")
    if clock_min is not None:
        minutes = max(0, _as_int(clock_min, 480))
        return f"{minutes // 60:02d}:{minutes % 60:02d}"
    return BASELINE_CLOCK


def _format_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    return str(value)


def _normalize_machine(row: dict[str, Any]) -> dict[str, Any]:
    item = dict(row)
    item["code"] = str(row.get("code") or row.get("machine_code") or "")
    item["status"] = str(row.get("status") or "ACTIVE").upper()
    return item


def _normalize_subvendor(row: dict[str, Any]) -> dict[str, Any]:
    item = dict(row)
    item["code"] = str(row.get("code") or row.get("vendor_code") or "")
    item["extra_cost_per_order_idr"] = _as_int(row.get("extra_cost_per_order_idr"), 0)
    item["extra_cost_per_hour_idr"] = _as_int(row.get("extra_cost_per_hour_idr"), 0)
    item["daily_capacity_minutes"] = _as_int(row.get("daily_capacity_minutes"), 480)
    item["lead_time_minutes"] = _as_int(row.get("lead_time_minutes"), 120)
    return item


def _normalize_order(row: dict[str, Any], horizon_minutes: int) -> dict[str, Any]:
    item = dict(row)
    code = str(row.get("code") or row.get("order_code") or "")
    start = row.get("scheduled_start")
    end = row.get("scheduled_end")
    duration = _as_int(row.get("duration_minutes"), 0)
    if end is None and start is not None and duration > 0:
        end = _as_int(start) + duration

    item["code"] = code
    item["qty"] = max(1, _as_int(row.get("qty"), 1))
    item["duration_minutes"] = duration
    item["sla_deadline_minute"] = _as_int(row.get("sla_deadline_minute"), horizon_minutes)
    item["value_idr"] = _as_int(row.get("value_idr"), 0)
    item["estimated_margin_idr"] = _as_int(row.get("estimated_margin_idr"), 0)
    item["margin_floor_idr"] = _as_int(row.get("margin_floor_idr"), 0)
    item["scheduled_start"] = _as_int(start) if start is not None else None
    item["scheduled_end"] = _as_int(end) if end is not None else None
    item["is_rush"] = bool(row.get("is_rush", False))
    item["is_locked"] = bool(row.get("is_locked", False))
    return item


def _machine_down_windows(machines: list[dict[str, Any]], horizon_minutes: int) -> dict[str, tuple[int, int]]:
    windows: dict[str, tuple[int, int]] = {}
    for machine in machines:
        if str(machine.get("status", "ACTIVE")).upper() != "DOWN":
            continue
        down_from = max(0, _as_int(machine.get("down_from"), 0))
        down_until = min(horizon_minutes, _as_int(machine.get("down_until"), horizon_minutes))
        if down_until > down_from:
            windows[str(machine["code"])] = (down_from, down_until)
    return windows


def build_dashboard_response(
    raw_state: dict[str, Any],
    *,
    session_id: str,
    cooldown_seconds: int,
    retry_after_seconds: int = 0,
    seeded: bool = False,
) -> DashboardResponse:
    """Bangun payload `GET /dashboard` dan hitung status deterministik setiap order."""
    baseline_clock = _format_baseline_clock(raw_state)
    horizon_minutes = _as_int(raw_state.get("horizon_minutes"), HORIZON_DEFAULT_MINUTES)

    machines = [_normalize_machine(row) for row in (raw_state.get("machines") or [])]
    sub_vendors = [_normalize_subvendor(row) for row in (raw_state.get("sub_vendors") or [])]
    products = [dict(row) for row in (raw_state.get("products") or [])]
    orders = [_normalize_order(row, horizon_minutes) for row in (raw_state.get("orders") or [])]

    raw_materials = [dict(row) for row in (raw_state.get("materials") or [])]
    material_report = check_material_feasibility(
        {"orders": orders, "products": products, "materials": raw_materials}
    )
    material_details = material_report["materials"]
    shortage_materials = {
        code for code, info in material_details.items() if info.get("status") == "SHORTAGE"
    }
    product_primary_material = {
        str(p.get("code")): p.get("primary_material_code")
        for p in products
        if p.get("code") and p.get("primary_material_code")
    }

    enriched_materials: list[dict[str, Any]] = []
    low_stock_count = 0
    for mat in raw_materials:
        code = str(mat.get("code") or mat.get("material_code") or "")
        info = material_details.get(code, {})
        mat_status = info.get("status") or str(mat.get("status") or "AVAILABLE").upper()
        if mat_status in {"LOW_STOCK", "SHORTAGE"}:
            low_stock_count += 1
        enriched = dict(mat)
        enriched["code"] = code
        enriched["stock_qty"] = _as_float(mat.get("stock_qty"), 0.0)
        enriched["min_stock_threshold"] = _as_float(mat.get("min_stock_threshold"), 0.0)
        enriched["cost_per_unit_idr"] = _as_int(mat.get("cost_per_unit_idr"), 0)
        enriched["status"] = mat_status
        enriched["needed_qty"] = _as_float(info.get("needed"), 0.0)
        enriched["remaining_qty"] = _as_float(info.get("remaining"), enriched["stock_qty"])
        enriched_materials.append(enriched)

    internal_machine_codes = {str(m["code"]) for m in machines if m.get("code")}
    internal_orders = [o for o in orders if str(o.get("machine_code") or "") in internal_machine_codes]
    overlaps = detect_schedule_overlaps(internal_orders)
    overlapping_codes = {
        code for conflict in overlaps for code in conflict.get("order_codes", [])
    }
    down_windows = _machine_down_windows(machines, horizon_minutes)

    on_track_count = 0
    at_risk_count = 0
    late_count = 0
    total_margin_idr = 0
    evaluated_orders: list[dict[str, Any]] = []

    for order in orders:
        code = order["code"]
        start = order["scheduled_start"]
        end = order["scheduled_end"]
        duration = order["duration_minutes"]
        sla_deadline = order["sla_deadline_minute"]
        machine_code = str(order.get("machine_code") or "")

        slack_minutes = (sla_deadline - end) if end is not None else (sla_deadline - duration)
        risk_reasons: list[str] = []

        if end is not None and end > sla_deadline:
            risk_reasons.append("SLA_EXCEEDED")
        if end is not None and end > horizon_minutes:
            risk_reasons.append("HORIZON_OVERFLOW")
        if start is None or end is None:
            risk_reasons.append("UNSCHEDULED")
        if code in overlapping_codes:
            risk_reasons.append("SCHEDULE_OVERLAP")
        if machine_code in down_windows:
            down_from, down_until = down_windows[machine_code]
            if start is None or end is None or (start < down_until and down_from < end):
                risk_reasons.append(f"MACHINE_DOWN:{machine_code}")
        if end is not None and 0 <= slack_minutes <= AT_RISK_BUFFER_MINUTES:
            risk_reasons.append("TIGHT_SLA_BUFFER")
        primary_mat = product_primary_material.get(str(order.get("product_code") or ""))
        if primary_mat and primary_mat in shortage_materials:
            risk_reasons.append(f"MATERIAL_SHORTAGE:{primary_mat}")

        if "SLA_EXCEEDED" in risk_reasons or "HORIZON_OVERFLOW" in risk_reasons:
            status = "LATE"
            late_count += 1
        elif risk_reasons:
            status = "AT_RISK"
            at_risk_count += 1
        else:
            status = "ON_TRACK"
            on_track_count += 1

        total_margin_idr += order["estimated_margin_idr"]
        evaluated = dict(order)
        evaluated["status"] = status
        evaluated["slack_minutes"] = slack_minutes
        evaluated["risk_reasons"] = risk_reasons
        evaluated_orders.append(evaluated)

    return DashboardResponse(
        session_id=session_id,
        baseline_clock=baseline_clock,
        horizon_minutes=horizon_minutes,
        machines=machines,
        orders=evaluated_orders,
        materials=enriched_materials,
        sub_vendors=sub_vendors,
        products=products,
        kpi=DashboardKpi(
            total_orders=len(evaluated_orders),
            on_track_count=on_track_count,
            at_risk_count=at_risk_count,
            late_count=late_count,
            total_estimated_margin_idr=total_margin_idr,
            low_stock_materials_count=low_stock_count,
        ),
        seeded=seeded,
        last_agent_run_at=_format_timestamp(raw_state.get("last_agent_run_at")),
        cooldown_seconds=cooldown_seconds,
        retry_after_seconds=retry_after_seconds,
    )
