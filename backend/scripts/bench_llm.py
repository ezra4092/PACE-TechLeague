"""Harness pengukuran kandidat LLM untuk PACE (bukan bagian pytest).

Tujuan: memilih provider LLM berdasarkan DATA, bukan asumsi. Skrip ini memakai
endpoint OpenAI-compatible sehingga beberapa provider bisa diuji dengan kode sama:

  - ModelUXAI : base_url https://api.modeluxai.com/v1   (model deepseek-v4.1-flash)
  - Gemini    : base_url https://generativelanguage.googleapis.com/v1beta/openai/
                (api_key = GEMINI_API_KEY)  <-- verifikasi dulu di dokumentasi resmi

Cara pakai (PowerShell):

  $env:LLM_BASE_URL="https://api.modeluxai.com/v1"
  $env:LLM_API_KEY="<kunci-modeluxai>"
  $env:LLM_MODEL="deepseek-v4.1-flash"
  python scripts/bench_llm.py --runs 5 --json-mode

Metrik: validitas skema PolicyConstraints, ketepatan field batasan,
latensi p50/p95, dan token pemakaian.

Kunci dibaca otomatis dari `backend/.env` (git-ignored). Dua mode:

  # OpenAI-compatible (ModelUXAI / DeepSeek)
  python scripts/bench_llm.py --runs 3 --json-mode

  # Gemini native (structured output via responseSchema)
  python scripts/bench_llm.py --runs 3 --provider gemini

Variabel opsional: --timeout (default 45), --model (override).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.contracts import coerce_constraints  # noqa: E402

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


def load_env(path: Path = ENV_PATH) -> None:
    """Muat backend/.env tanpa menimpa variabel yang sudah diset di shell."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


PROMPT = """Kamu adalah extractor batasan operasional untuk PACE.
Ubah instruksi admin menjadi JSON valid dengan field:
incident_type, affected_machine, downtime_minutes, rush_order, locked_orders,
forbid_subvendor, max_margin_loss_idr, subvendor_code, raw_instruction

Aturan:
- incident_type: RISK_AUDIT | MACHINE_DOWN | RUSH_ORDER
- affected_machine hanya "A" atau "B"
- downtime_minutes bilangan bulat menit (0 bila tidak disebut)
- rush_order objek atau null (JANGAN true/false)
- locked_orders array string, contoh ["ORD-02"]
- forbid_subvendor true bila admin menolak sub-vendor
- max_margin_loss_idr bilangan bulat rupiah tanpa titik (null bila tidak disebut)
- Keluarkan HANYA objek JSON, tanpa penjelasan."""

CASES = [
    {
        "instruction": "Mesin A mati 4 jam, jangan pakai sub-vendor kalau rugi lebih dari Rp40.000",
        "expect": {
            "incident_type": "MACHINE_DOWN",
            "affected_machine": "A",
            "downtime_minutes": 240,
            "forbid_subvendor": True,
            "max_margin_loss_idr": 40000,
        },
    },
    {
        "instruction": "Ada order kilat 10 kaos deadline jam 12 siang, kunci ORD-02",
        "expect": {"incident_type": "RUSH_ORDER", "locked_orders": ["ORD-02"]},
    },
    {
        "instruction": "Cek risiko antrean hari ini, tanpa batasan khusus",
        "expect": {"incident_type": "RISK_AUDIT"},
    },
]


def _post(client: httpx.Client, base_url: str, api_key: str, model: str, instruction: str, json_mode: bool):
    payload: dict = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": instruction},
        ],
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    started = time.perf_counter()
    response = client.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)
    response.raise_for_status()
    body = response.json()
    content = body["choices"][0]["message"]["content"]
    return {"content": content, "usage": body.get("usage") or {}}, latency_ms


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

GEMINI_SCHEMA = {
    "type": "object",
    "properties": {
        "incident_type": {"type": "string", "enum": ["RISK_AUDIT", "MACHINE_DOWN", "RUSH_ORDER"]},
        "affected_machine": {"type": "string", "enum": ["A", "B"]},
        "downtime_minutes": {"type": "integer"},
        "locked_orders": {"type": "array", "items": {"type": "string"}},
        "forbid_subvendor": {"type": "boolean"},
        "max_margin_loss_idr": {"type": "integer"},
        "raw_instruction": {"type": "string"},
    },
    "required": ["incident_type", "downtime_minutes", "forbid_subvendor", "locked_orders"],
}


def _post_gemini(client: httpx.Client, api_key: str, model: str, instruction: str):
    """Gemini native dengan structured output (responseSchema)."""
    payload = {
        "systemInstruction": {"parts": [{"text": PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": instruction}]}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 400,
            "responseMimeType": "application/json",
            "responseSchema": GEMINI_SCHEMA,
        },
    }
    started = time.perf_counter()
    response = client.post(GEMINI_URL.format(model=model), params={"key": api_key}, json=payload)
    latency_ms = int((time.perf_counter() - started) * 1000)
    response.raise_for_status()
    body = response.json()
    content = body["candidates"][0]["content"]["parts"][0]["text"]
    usage = body.get("usageMetadata") or {}
    return {
        "content": content,
        "usage": {
            "prompt_tokens": usage.get("promptTokenCount"),
            "completion_tokens": usage.get("candidatesTokenCount"),
        },
    }, latency_ms


def _score(content: str, expected: dict) -> tuple[bool, int, str | None]:
    """(skema valid, jumlah field batasan yang benar, catatan error)."""
    cleaned = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return False, 0, f"JSONDecodeError: {exc.msg}"

    try:
        validated = coerce_constraints(parsed)
    except Exception as exc:  # noqa: BLE001 - diagnostik harness
        return False, 0, f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"

    data = validated.model_dump()
    correct = 0
    for key, wanted in expected.items():
        got = data.get(key)
        if isinstance(wanted, list):
            correct += int(sorted(got or []) == sorted(wanted))
        else:
            correct += int(got == wanted)
    return True, correct, None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--json-mode", action="store_true")
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--provider", choices=["openai", "gemini"], default="openai")
    parser.add_argument("--model", default="")
    args = parser.parse_args()

    load_env()

    if args.provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "")
        model = args.model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        label = "gemini-native (responseSchema)"
    else:
        base_url = os.getenv("LLM_BASE_URL", "")
        api_key = os.getenv("LLM_API_KEY", "")
        model = args.model or os.getenv("LLM_MODEL", "")
        label = base_url or "(base_url kosong)"

    if not api_key or not model:
        print(f"SKIP: key/model {args.provider} belum tersedia di backend/.env")
        return 2

    print(f"provider : {label}")
    print(f"model    : {model}")
    print(f"runs     : {args.runs} x {len(CASES)} skenario\n")

    latencies: list[int] = []
    tokens_in = tokens_out = 0
    valid = total_correct = attempts = 0

    def _call(client: httpx.Client, instruction: str):
        if args.provider == "gemini":
            return _post_gemini(client, api_key, model, instruction)
        return _post(client, base_url, api_key, model, instruction, args.json_mode)

    with httpx.Client(timeout=args.timeout) as client:
        for index, case in enumerate(CASES, start=1):
            for run in range(1, args.runs + 1):
                try:
                    result, latency = _call(client, case["instruction"])
                except Exception as exc:  # noqa: BLE001 - diagnostik harness
                    print(f"  skenario {index} run {run}: ERROR {type(exc).__name__}: {exc}")
                    attempts += 1
                    continue

                ok, correct, note = _score(result["content"], case["expect"])
                latencies.append(latency)
                tokens_in += int(result["usage"].get("prompt_tokens", 0))
                tokens_out += int(result["usage"].get("completion_tokens", 0))
                valid += int(ok)
                total_correct += correct
                attempts += 1
                print(
                    f"  skenario {index} run {run}: valid={ok} "
                    f"field_benar={correct}/{len(case['expect'])} {latency} ms"
                    + (f" | {note}" if note else "")
                )

    if not attempts or not latencies:
        print("\nTidak ada hasil. Periksa base_url / api_key / model.")
        return 1

    ordered = sorted(latencies)
    p50 = ordered[len(ordered) // 2]
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
    max_fields = sum(len(case["expect"]) for case in CASES) * args.runs
    print("\n=== RINGKASAN ===")
    print(f"request          : {attempts}")
    print(f"skema valid      : {valid}/{attempts} ({valid / attempts:.0%})")
    print(f"field batasan    : {total_correct}/{max_fields}")
    print(f"latensi p50/p95  : {p50} ms / {p95} ms")
    print(f"token in/out     : {tokens_in} / {tokens_out}")
    print(f"rata token/run   : {(tokens_in + tokens_out) / len(latencies):.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
