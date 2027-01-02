"""Adapter LLM provider-agnostic 3 lapis untuk PACE (PRD v2.1 §3.2, §3.3, §5.4, §5.5).

Rantai eksekusi:
  1. Lapis 1 (Primer)   : Gemini native `responseSchema` (default `gemini-3.5-flash-lite`, timeout 5 dtk)
  2. Lapis 2 (Sekunder) : OpenAI-compatible (default `deepseek-v4.1-flash`, timeout 12 dtk)
  3. Lapis 3 (Tersier)  : Safe-Mode deterministik berbasis aturan (`rule_based_extract_constraints`)

Seluruh request memakai `httpx` (tanpa SDK vendor). Keluaran LLM wajib melewati
`coerce_constraints()` sebelum divalidasi Pydantic dan tidak pernah menghitung
jadwal, stok, maupun margin (dilarang secara arsitektural).
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import httpx

from app.contracts import ExecutionMode, PolicyConstraints, coerce_constraints

GEMINI_ENDPOINT_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_RETRY_AFTER_SECONDS = 2.0

CONSTRAINT_EXTRACTOR_SYSTEM_PROMPT = """Kamu adalah extractor batasan operasional terstruktur untuk sistem PACE.
Tugasmu HANYA mengubah instruksi bahasa alami admin menjadi objek JSON `PolicyConstraints`.

DILARANG KERAS:
- Menghitung ulang jam mulai/selesai jadwal mesin.
- Menghitung stok bahan, keterlambatan SLA, atau selisih margin (Rp).
- Mengarang opsi rekomendasi atau memutuskan eksekusi/pengiriman Outbox.
Semua perhitungan angka dijalankan kode Python deterministik di backend (`simulation_id`).

Field JSON yang diizinkan:
- incident_type: "RISK_AUDIT" | "MACHINE_DOWN" | "RUSH_ORDER"
- affected_machine: "A" | "B" | null
- downtime_minutes: bilangan bulat 0..720 (0 bila tidak disebut)
- rush_order: objek {order_code?, product_code, qty, sla_deadline_minute, value_idr?, estimated_margin_idr?, margin_floor_idr?} atau null (JANGAN true/false). Untuk kaos/sablon gunakan product_code "KAOS_SABLON"; sla_deadline_minute dihitung dari 08.00 WIB (mis. jam 12.00 = 240, 4 jam = 240). Bila value_idr/estimated_margin_idr tidak disebut, gunakan default wajar (120000*qty dan 35000*qty).
- locked_orders: array kode order, contoh ["ORD-02"]
- forbid_subvendor: boolean (true bila admin menolak sub-vendor)
- max_margin_loss_idr: bilangan bulat rupiah tanpa titik atau null bila tidak disebut
- subvendor_code: string atau null
- raw_instruction: salinan instruksi asli admin

Keluarkan HANYA objek JSON valid tanpa markdown atau penjelasan tambahan."""

GEMINI_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "incident_type": {"type": "string", "enum": ["RISK_AUDIT", "MACHINE_DOWN", "RUSH_ORDER"]},
        "affected_machine": {"type": "string", "enum": ["A", "B"], "nullable": True},
        "downtime_minutes": {"type": "integer"},
        "rush_order": {
            "type": "object",
            "nullable": True,
            "properties": {
                "order_code": {"type": "string"},
                "product_code": {"type": "string"},
                "qty": {"type": "integer"},
                "machine_code": {"type": "string", "enum": ["A", "B"]},
                "duration_minutes": {"type": "integer"},
                "sla_deadline_minute": {"type": "integer"},
                "value_idr": {"type": "integer"},
                "estimated_margin_idr": {"type": "integer"},
                "margin_floor_idr": {"type": "integer"},
            },
            "required": ["product_code", "qty", "sla_deadline_minute"],
        },
        "locked_orders": {"type": "array", "items": {"type": "string"}},
        "forbid_subvendor": {"type": "boolean"},
        "max_margin_loss_idr": {"type": "integer", "nullable": True},
        "subvendor_code": {"type": "string", "nullable": True},
        "raw_instruction": {"type": "string"},
    },
    "required": ["incident_type", "downtime_minutes", "forbid_subvendor", "locked_orders"],
}

_FORBID_SUBVENDOR_PATTERNS = (
    r"tanpa\s+sub[\s-]?vendor",
    r"jangan\s+(?:pakai|gunakan|lempar\s+ke)\s+sub[\s-]?vendor",
    r"no\s+sub[\s-]?vendor",
    r"tidak\s+(?:boleh|mau|pakai)\s+sub[\s-]?vendor",
    r"hindari\s+sub[\s-]?vendor",
)
_ORDER_CODE_RE = re.compile(r"\b(ORD-[A-Z0-9-]+)\b", re.IGNORECASE)
_MACHINE_RE = re.compile(r"\b(?:mesin|machine|mch)[\s-]*([AB])\b", re.IGNORECASE)
_HOURS_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:jam|hours?|hrs?)\b", re.IGNORECASE)
_MINUTES_RE = re.compile(r"(\d+)\s*(?:menit|minutes?|mins?)\b", re.IGNORECASE)
_RUSH_QTY_RE = re.compile(r"(\d+)\s*(?:pcs|kaos|baju|unit|buah)\b", re.IGNORECASE)
_CLOCK_RE = re.compile(r"\b(?:jam|pukul)\s*(\d{1,2})(?:[.:](\d{2}))?\b", re.IGNORECASE)
_MARGIN_LOSS_RE = re.compile(
    r"(?:rugi|loss|potongan|maks(?:imal)?\.?\s*(?:rugi|loss|biaya)?|margin\s*loss)[^\d]{0,20}"
    r"(?:rp\.?\s*)?(\d{1,3}(?:[.,]\d{3})+|\d+)\s*(rb|ribu|k|jt|juta)?",
    re.IGNORECASE,
)


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "ya", "on"}


def _parse_float_env(name: str, default: float, *, minimum: float = 0.5) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


def _is_placeholder(value: str) -> bool:
    cleaned = value.strip().lower()
    return (
        not cleaned
        or cleaned.startswith("<isi-")
        or cleaned in {"your_gemini_key", "your_llm_key", "changeme"}
    )


@dataclass(frozen=True)
class LLMConfig:
    """Konfigurasi runtime adapter LLM dari environment variables (PRD v2.1 §5.5)."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_timeout_seconds: float = 5.0
    llm_base_url: str = "https://api.modeluxai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-v4.1-flash"
    llm_timeout_seconds: float = 12.0
    force_safe_mode: bool = False

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
            gemini_timeout_seconds=_parse_float_env("GEMINI_TIMEOUT_SECONDS", 5.0),
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.modeluxai.com/v1").strip().rstrip("/"),
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            llm_model=os.getenv("LLM_MODEL", "deepseek-v4.1-flash").strip() or "deepseek-v4.1-flash",
            llm_timeout_seconds=_parse_float_env("LLM_TIMEOUT_SECONDS", 12.0),
            force_safe_mode=_parse_bool_env("FORCE_SAFE_MODE", False),
        )


def resolve_llm_status(config: LLMConfig | None = None) -> dict[str, Any]:
    """Ringkas mode LLM aktif tanpa membocorkan API key atau URL rahasia."""
    cfg = config or LLMConfig.from_env()
    if cfg.force_safe_mode:
        return {
            "llm_mode": "SAFE_MODE_FALLBACK",
            "force_safe_mode": True,
            "active_model": None,
        }
    if not _is_placeholder(cfg.gemini_api_key):
        return {
            "llm_mode": "GEMINI",
            "force_safe_mode": False,
            "active_model": cfg.gemini_model,
        }
    if not _is_placeholder(cfg.llm_api_key) and cfg.llm_base_url:
        return {
            "llm_mode": "DEEPSEEK",
            "force_safe_mode": False,
            "active_model": cfg.llm_model,
        }
    return {
        "llm_mode": "SAFE_MODE_FALLBACK",
        "force_safe_mode": False,
        "active_model": None,
    }


@dataclass(frozen=True)
class ConstraintExtractionResult:
    """Keluaran terstandar adapter LLM beserta metadata transparansi untuk trace."""

    constraints: PolicyConstraints
    engine: str
    execution_mode: ExecutionMode
    model_id: str | None
    latency_ms: int
    fallback_reason: str | None = None
    from_cache: bool = False


def _strip_code_fences(content: str) -> str:
    cleaned = content.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[len("```json"):].strip()
    elif cleaned.startswith("```"):
        cleaned = cleaned[len("```"):].strip()
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1].strip()
    return cleaned


def _parse_retry_after(header_value: str | None) -> float:
    if not header_value:
        return 0.5
    try:
        parsed = float(header_value.strip())
    except ValueError:
        return 0.5
    return max(0.0, min(MAX_RETRY_AFTER_SECONDS, parsed))


def _parse_idr_amount(num_text: str, suffix: str | None) -> int:
    suffix_lower = (suffix or "").strip().lower()
    if suffix_lower in {"rb", "ribu", "k"}:
        return int(round(float(num_text.replace(",", ".")) * 1000))
    if suffix_lower in {"jt", "juta"}:
        return int(round(float(num_text.replace(",", ".")) * 1_000_000))
    digits = "".join(ch for ch in num_text if ch.isdigit())
    return int(digits) if digits else 0


def _freeze_key_value(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze_key_value(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_key_value(item) for item in value)
    return value


def rule_based_extract_constraints(
    trigger_type: str,
    natural_language_prompt: str,
    base_payload: dict[str, Any] | None = None,
) -> PolicyConstraints:
    """Ekstraktor deterministik berbasis aturan (Lapis 3 Safe-Mode, tanpa LLM)."""
    raw: dict[str, Any] = dict(base_payload or {})
    raw["incident_type"] = trigger_type
    text = (natural_language_prompt or "").strip()
    lower = text.lower()

    if text:
        raw["raw_instruction"] = text

    if text:
        machine_match = _MACHINE_RE.search(text)
        if machine_match and not raw.get("affected_machine"):
            raw["affected_machine"] = machine_match.group(1).upper()

        if trigger_type == "MACHINE_DOWN" or machine_match:
            if not raw.get("downtime_minutes"):
                hours_match = _HOURS_RE.search(text)
                minutes_match = _MINUTES_RE.search(text)
                if hours_match:
                    raw["downtime_minutes"] = int(round(float(hours_match.group(1).replace(",", ".")) * 60))
                elif minutes_match:
                    raw["downtime_minutes"] = int(minutes_match.group(1))

        # Ekstrak order terkunci bila disebutkan dalam konteks kunci/jangan geser/amankan
        if any(kw in lower for kw in ("kunci", "lock", "jangan geser", "amankan", "pin", "prioritas")):
            found_codes = [code.upper() for code in _ORDER_CODE_RE.findall(text)]
            existing_codes = list(raw.get("locked_orders") or []) + list(raw.get("locked_order_codes") or [])
            raw["locked_orders"] = list(dict.fromkeys([*existing_codes, *found_codes]))

        if any(re.search(pattern, lower) for pattern in _FORBID_SUBVENDOR_PATTERNS):
            raw["forbid_subvendor"] = True

        margin_match = _MARGIN_LOSS_RE.search(text)
        if margin_match and raw.get("max_margin_loss_idr") is None:
            parsed_limit = _parse_idr_amount(margin_match.group(1), margin_match.group(2))
            if parsed_limit > 0:
                raw["max_margin_loss_idr"] = parsed_limit

    if trigger_type == "MACHINE_DOWN":
        if not raw.get("affected_machine"):
            raw["affected_machine"] = "A"
        if not raw.get("downtime_minutes"):
            raw["downtime_minutes"] = 240

    if trigger_type == "RUSH_ORDER" and not raw.get("rush_order"):
        qty_match = _RUSH_QTY_RE.search(text) if text else None
        qty = int(qty_match.group(1)) if qty_match and int(qty_match.group(1)) > 0 else 10
        deadline_min = 240
        if text:
            clock_match = _CLOCK_RE.search(text)
            hours_match = _HOURS_RE.search(text)
            if clock_match:
                hour = int(clock_match.group(1))
                minute = int(clock_match.group(2) or 0)
                deadline_min = (hour - 8) * 60 + minute
            elif hours_match:
                deadline_min = int(round(float(hours_match.group(1).replace(",", ".")) * 60))
        deadline_min = min(720, max(60, deadline_min))
        raw["rush_order"] = {
            "order_code": "ORD-RUSH-01",
            "product_code": "KAOS_SABLON",
            "qty": qty,
            "sla_deadline_minute": deadline_min,
            "value_idr": qty * 120000,
            "estimated_margin_idr": qty * 35000,
            "margin_floor_idr": 100000,
        }

    raw["downtime_minutes"] = min(720, max(0, int(raw.get("downtime_minutes") or 0)))
    return coerce_constraints(raw)


def _merge_base_with_extracted(
    extracted: dict[str, Any],
    trigger_type: str,
    natural_language_prompt: str,
    base_payload: dict[str, Any] | None,
) -> PolicyConstraints:
    if "incident_type" not in extracted or extracted.get("incident_type") is None:
        raise ValueError("LLM JSON missing required field 'incident_type'")
    merged: dict[str, Any] = dict(base_payload or {})
    for key, value in extracted.items():
        if value is not None:
            merged[key] = value
    merged["incident_type"] = extracted["incident_type"]
    if natural_language_prompt:
        merged["raw_instruction"] = natural_language_prompt
    # Cegah LLM mengisi max_margin_loss_idr=0 saat user tidak menyebut batas rugi apa pun.
    if (
        merged.get("max_margin_loss_idr") in {0, "0"}
        and not (base_payload and base_payload.get("max_margin_loss_idr") == 0)
    ):
        lower_prompt = (natural_language_prompt or "").lower()
        if not any(kw in lower_prompt for kw in ("rugi", "loss", "rp", "budget", "maks", "biaya", "margin")):
            merged["max_margin_loss_idr"] = None
    if base_payload:
        if base_payload.get("forbid_subvendor") is True:
            merged["forbid_subvendor"] = True
        if base_payload.get("locked_orders") or base_payload.get("locked_order_codes"):
            merged["locked_orders"] = [
                *(merged.get("locked_orders") or []),
                *(base_payload.get("locked_orders") or []),
                *(base_payload.get("locked_order_codes") or []),
            ]
    return coerce_constraints(merged)


class _LayerFailure(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class LLMAdapter:
    """Adapter 3 lapis: Gemini native -> OpenAI-compatible DeepSeek -> Safe-Mode deterministik."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        cache_max_size: int = 128,
    ) -> None:
        self._config = config or LLMConfig.from_env()
        self._transport = transport
        self._sleep_fn = sleep_fn
        self._cache_max_size = max(0, cache_max_size)
        self._cache: OrderedDict[tuple[Any, ...], ConstraintExtractionResult] = OrderedDict()

    @classmethod
    def from_env(cls) -> "LLMAdapter":
        return cls(config=LLMConfig.from_env())

    def _make_cache_key(
        self,
        trigger_type: str,
        natural_language_prompt: str,
        base_payload: dict[str, Any] | None,
    ) -> tuple[Any, ...]:
        normalized_prompt = " ".join((natural_language_prompt or "").strip().lower().split())
        frozen_base = _freeze_key_value(base_payload or {})
        return (trigger_type, normalized_prompt, frozen_base)

    def _cache_get(self, key: tuple[Any, ...]) -> ConstraintExtractionResult | None:
        if self._cache_max_size <= 0 or key not in self._cache:
            return None
        self._cache.move_to_end(key)
        cached = self._cache[key]
        return ConstraintExtractionResult(
            constraints=cached.constraints.model_copy(deep=True),
            engine=cached.engine,
            execution_mode=cached.execution_mode,
            model_id=cached.model_id,
            latency_ms=0,
            fallback_reason=cached.fallback_reason,
            from_cache=True,
        )

    def _cache_set(self, key: tuple[Any, ...], result: ConstraintExtractionResult) -> None:
        if self._cache_max_size <= 0:
            return
        self._cache[key] = result
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_max_size:
            self._cache.popitem(last=False)

    def _build_user_message(
        self,
        trigger_type: str,
        natural_language_prompt: str,
        base_payload: dict[str, Any] | None,
    ) -> str:
        parts = [f"trigger_type: {trigger_type}"]
        if base_payload:
            parts.append(f"konteks_parameter: {json.dumps(base_payload, ensure_ascii=False)}")
        parts.append(f"instruksi_admin: {natural_language_prompt}")
        parts.append(
            "Balas HANYA dengan 1 objek JSON valid (diawali { dan diakhiri }) "
            "sesuai skema PolicyConstraints, tanpa teks penjelasan atau markdown."
        )
        return "\n".join(parts)

    def _call_with_retry(
        self,
        *,
        timeout_seconds: float,
        request_fn: Callable[[httpx.Client], httpx.Response],
        extract_text_fn: Callable[[dict[str, Any]], str],
        trigger_type: str,
        natural_language_prompt: str,
        base_payload: dict[str, Any] | None,
    ) -> PolicyConstraints:
        max_attempts = 2  # 1 percobaan utama + 1 retry
        last_reason = "unknown_error"

        with httpx.Client(timeout=timeout_seconds, transport=self._transport) as client:
            for attempt in range(max_attempts):
                try:
                    response = request_fn(client)
                except httpx.TimeoutException as exc:
                    # Timeout tidak di-retry di lapis yang sama; langsung lanjut ke lapis berikutnya.
                    raise _LayerFailure(f"timeout_{int(round(timeout_seconds))}s") from exc
                except httpx.TransportError as exc:
                    last_reason = "connection_error"
                    if attempt == 0:
                        continue
                    raise _LayerFailure(last_reason) from exc

                status = response.status_code
                if status == 429:
                    last_reason = "http_429_rate_limit"
                    if attempt == 0:
                        wait_s = _parse_retry_after(response.headers.get("Retry-After"))
                        if wait_s > 0:
                            self._sleep_fn(wait_s)
                        continue
                    raise _LayerFailure(last_reason)

                if status in {502, 503}:
                    last_reason = f"http_{status}"
                    if attempt == 0:
                        continue
                    raise _LayerFailure(last_reason)

                if status >= 400:
                    raise _LayerFailure(f"http_{status}")

                try:
                    body = response.json()
                    raw_text = extract_text_fn(body)
                    parsed = json.loads(_strip_code_fences(raw_text))
                    if not isinstance(parsed, dict):
                        raise ValueError("JSON root must be object")
                    return _merge_base_with_extracted(
                        parsed,
                        trigger_type,
                        natural_language_prompt,
                        base_payload,
                    )
                except Exception as exc:
                    last_reason = "invalid_schema_after_retry"
                    if attempt == 0:
                        continue
                    raise _LayerFailure(last_reason) from exc

        raise _LayerFailure(last_reason)

    def _call_gemini(
        self,
        trigger_type: str,
        natural_language_prompt: str,
        base_payload: dict[str, Any] | None,
    ) -> PolicyConstraints:
        cfg = self._config
        url = GEMINI_ENDPOINT_TEMPLATE.format(model=cfg.gemini_model)
        user_text = self._build_user_message(trigger_type, natural_language_prompt, base_payload)
        payload = {
            "systemInstruction": {"parts": [{"text": CONSTRAINT_EXTRACTOR_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 512,
                "responseMimeType": "application/json",
                "responseSchema": GEMINI_RESPONSE_SCHEMA,
            },
        }
        return self._call_with_retry(
            timeout_seconds=cfg.gemini_timeout_seconds,
            request_fn=lambda client: client.post(url, params={"key": cfg.gemini_api_key}, json=payload),
            extract_text_fn=lambda body: body["candidates"][0]["content"]["parts"][0]["text"],
            trigger_type=trigger_type,
            natural_language_prompt=natural_language_prompt,
            base_payload=base_payload,
        )

    def _call_openai_compatible(
        self,
        trigger_type: str,
        natural_language_prompt: str,
        base_payload: dict[str, Any] | None,
    ) -> PolicyConstraints:
        cfg = self._config
        url = f"{cfg.llm_base_url.rstrip('/')}/chat/completions"
        user_text = self._build_user_message(trigger_type, natural_language_prompt, base_payload)
        payload = {
            "model": cfg.llm_model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": CONSTRAINT_EXTRACTOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
        }
        headers = {
            "Authorization": f"Bearer {cfg.llm_api_key}",
            "Content-Type": "application/json",
        }
        return self._call_with_retry(
            timeout_seconds=cfg.llm_timeout_seconds,
            request_fn=lambda client: client.post(url, headers=headers, json=payload),
            extract_text_fn=lambda body: body["choices"][0]["message"]["content"],
            trigger_type=trigger_type,
            natural_language_prompt=natural_language_prompt,
            base_payload=base_payload,
        )

    def extract_constraints(
        self,
        trigger_type: str,
        natural_language_prompt: str,
        base_payload: dict[str, Any] | None = None,
    ) -> ConstraintExtractionResult:
        """Ekstrak `PolicyConstraints` melalui rantai 3 lapis dengan cache & fallback aman."""
        started = time.perf_counter()
        cache_key = self._make_cache_key(trigger_type, natural_language_prompt, base_payload)
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached

        cfg = self._config
        if cfg.force_safe_mode:
            constraints = rule_based_extract_constraints(trigger_type, natural_language_prompt, base_payload)
            return ConstraintExtractionResult(
                constraints=constraints,
                engine="safe-mode",
                execution_mode="SAFE_MODE_FALLBACK",
                model_id=None,
                latency_ms=max(0, int((time.perf_counter() - started) * 1000)),
                fallback_reason="force_safe_mode",
            )

        reasons: list[str] = []

        # Lapis 1: Gemini native (responseSchema)
        if not _is_placeholder(cfg.gemini_api_key):
            try:
                constraints = self._call_gemini(trigger_type, natural_language_prompt, base_payload)
                result = ConstraintExtractionResult(
                    constraints=constraints,
                    engine=cfg.gemini_model,
                    execution_mode="GEMINI",
                    model_id=cfg.gemini_model,
                    latency_ms=max(0, int((time.perf_counter() - started) * 1000)),
                )
                self._cache_set(cache_key, result)
                return result
            except _LayerFailure as exc:
                reasons.append(f"gemini:{exc.reason}")
        else:
            reasons.append("gemini:missing_api_key")

        # Lapis 2: OpenAI-compatible (DeepSeek)
        if not _is_placeholder(cfg.llm_api_key) and cfg.llm_base_url:
            try:
                constraints = self._call_openai_compatible(trigger_type, natural_language_prompt, base_payload)
                result = ConstraintExtractionResult(
                    constraints=constraints,
                    engine=cfg.llm_model,
                    execution_mode="DEEPSEEK",
                    model_id=cfg.llm_model,
                    latency_ms=max(0, int((time.perf_counter() - started) * 1000)),
                    fallback_reason=";".join(reasons) if reasons else None,
                )
                self._cache_set(cache_key, result)
                return result
            except _LayerFailure as exc:
                reasons.append(f"deepseek:{exc.reason}")
        else:
            reasons.append("deepseek:missing_api_key")

        # Lapis 3: Safe-Mode deterministik (tidak pernah throw 500)
        constraints = rule_based_extract_constraints(trigger_type, natural_language_prompt, base_payload)
        return ConstraintExtractionResult(
            constraints=constraints,
            engine="safe-mode",
            execution_mode="SAFE_MODE_FALLBACK",
            model_id=None,
            latency_ms=max(0, int((time.perf_counter() - started) * 1000)),
            fallback_reason=";".join(reasons) if reasons else "safe_mode_fallback",
        )
