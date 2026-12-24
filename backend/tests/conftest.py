"""Konfigurasi pytest untuk modul AI & Agent (scope: feat/ai-agent).

Menambahkan root `backend/` ke sys.path supaya `app.services.optimizer`
bisa diimpor tanpa perlu memasang paket secara editable.
"""

import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def load_seed() -> dict:
    """Salinan state_json demo (aman dimodifikasi per test)."""
    with (FIXTURES / "pace_seed.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def find_order(state: dict, code: str) -> dict:
    return next(order for order in state["orders"] if order["code"] == code)
