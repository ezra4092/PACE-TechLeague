"""Smoke script: cetak hasil optimizer untuk 3 preset demo (bukan bagian pytest)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.optimizer import generate_options  # noqa: E402

SEED = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "pace_seed.json"
STATE = json.loads(SEED.read_text(encoding="utf-8"))


def show(title: str, constraints: dict) -> None:
    result = generate_options(STATE, constraints)
    print(f"\n=== {title} ===")
    print("status      :", result["status"])
    print("recommended :", result.get("recommended_option_code"))
    for option in result["options"]:
        print(
            f"  [{option['option_code']}] {option['strategy']:<20} "
            f"telat={option['late_orders_count']} margin={option['margin_delta_idr']:>9,}".replace(",", ".")
        )
    if result["conflicts"]:
        print("conflicts   :", result["conflicts"])


show("Mesin A mati 4 jam", {"incident_type": "MACHINE_DOWN", "affected_machine": "A", "downtime_minutes": 240})
show(
    "Mesin A mati 4 jam + tanpa sub-vendor",
    {"incident_type": "MACHINE_DOWN", "affected_machine": "A", "downtime_minutes": 240, "forbid_subvendor": True},
)
show(
    "Input order kilat",
    {
        "incident_type": "RUSH_ORDER",
        "rush_order": {
            "order_code": "ORD-RUSH-01",
            "product_code": "KAOS_SABLON",
            "qty": 10,
            "sla_deadline_minute": 240,
            "value_idr": 1200000,
            "estimated_margin_idr": 350000,
        },
    },
)
show("Mesin B mati 4 jam (ORD-04 terkunci ikut bentrok)", {"incident_type": "MACHINE_DOWN", "affected_machine": "B", "downtime_minutes": 240})
