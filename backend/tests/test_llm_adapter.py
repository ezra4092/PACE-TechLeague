"""Unit test failover 3 lapis `LLMAdapter` dan integrasinya dengan `DeterministicAgentRunner`."""

from __future__ import annotations

import asyncio
import json

import httpx

from app.services.agent_runner import AgentProposalEvent, AgentStepEvent, DeterministicAgentRunner
from app.services.llm_adapter import GEMINI_RESPONSE_SCHEMA, LLMAdapter, LLMConfig

from conftest import load_seed


def _gemini_ok_response(payload: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {"content": {"parts": [{"text": json.dumps(payload)}]}}
            ]
        },
    )


def _deepseek_ok_response(payload: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"content": json.dumps(payload)}}
            ]
        },
    )


def _test_config(*, force_safe_mode: bool = False) -> LLMConfig:
    return LLMConfig(
        gemini_api_key="fake-gemini-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_timeout_seconds=5.0,
        llm_base_url="https://api.modeluxai.com/v1",
        llm_api_key="fake-llm-key",
        llm_model="deepseek-v4.1-flash",
        llm_timeout_seconds=12.0,
        force_safe_mode=force_safe_mode,
    )


def test_force_safe_mode_skips_http_and_extracts_rules():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        raise AssertionError("HTTP tidak boleh dipanggil saat FORCE_SAFE_MODE=true")

    adapter = LLMAdapter(
        config=_test_config(force_safe_mode=True),
        transport=httpx.MockTransport(handler),
    )
    result = adapter.extract_constraints(
        "MACHINE_DOWN",
        "Mesin A mati 4 jam, kunci ORD-02, tanpa sub-vendor, maks rugi Rp40rb",
    )
    assert calls == []
    assert result.execution_mode == "SAFE_MODE_FALLBACK"
    assert result.engine == "safe-mode"
    assert result.model_id is None
    assert result.fallback_reason == "force_safe_mode"
    assert result.constraints.affected_machine == "A"
    assert result.constraints.downtime_minutes == 240
    assert result.constraints.locked_orders == ["ORD-02"]
    assert result.constraints.forbid_subvendor is True
    assert result.constraints.max_margin_loss_idr == 40000


def test_gemini_primary_happy_path():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "generativelanguage.googleapis.com" in str(request.url)
        return _gemini_ok_response(
            {
                "incident_type": "MACHINE_DOWN",
                "affected_machine": "A",
                "downtime_minutes": 240,
                "locked_orders": ["ORD-01"],
                "forbid_subvendor": False,
            }
        )

    adapter = LLMAdapter(config=_test_config(), transport=httpx.MockTransport(handler))
    result = adapter.extract_constraints("MACHINE_DOWN", "Mesin A rusak 4 jam, amankan ORD-01")
    assert result.execution_mode == "GEMINI"
    assert result.engine == "gemini-3.5-flash-lite"
    assert result.model_id == "gemini-3.5-flash-lite"
    assert result.fallback_reason is None
    assert result.constraints.locked_orders == ["ORD-01"]


def test_gemini_429_clamps_retry_after_and_succeeds_on_retry():
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "5"})
        return _gemini_ok_response(
            {
                "incident_type": "MACHINE_DOWN",
                "affected_machine": "A",
                "downtime_minutes": 180,
                "locked_orders": [],
                "forbid_subvendor": True,
            }
        )

    adapter = LLMAdapter(
        config=_test_config(),
        transport=httpx.MockTransport(handler),
        sleep_fn=sleeps.append,
    )
    result = adapter.extract_constraints("MACHINE_DOWN", "Mesin A mati 3 jam tanpa sub-vendor")
    assert attempts == 2
    assert sleeps == [2.0]
    assert result.execution_mode == "GEMINI"
    assert result.constraints.downtime_minutes == 180
    assert result.constraints.forbid_subvendor is True


def test_gemini_429_twice_falls_back_to_deepseek_and_coerces_rush_order_false():
    calls: list[str] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if "generativelanguage.googleapis.com" in url:
            return httpx.Response(429, headers={"Retry-After": "1"})
        return _deepseek_ok_response(
            {
                "incident_type": "MACHINE_DOWN",
                "affected_machine": "MCH-A",
                "downtime_minutes": 240,
                "rush_order": False,
                "locked_orders": ["ORD-02"],
                "forbid_subvendor": True,
                "max_margin_loss_idr": "Rp40.000",
            }
        )

    adapter = LLMAdapter(
        config=_test_config(),
        transport=httpx.MockTransport(handler),
        sleep_fn=sleeps.append,
    )
    result = adapter.extract_constraints("MACHINE_DOWN", "Mesin A mati 4 jam, kunci ORD-02")
    assert sum("generativelanguage.googleapis.com" in u for u in calls) == 2
    assert sum("api.modeluxai.com" in u for u in calls) == 1
    assert sleeps == [1.0]
    assert result.execution_mode == "DEEPSEEK"
    assert result.model_id == "deepseek-v4.1-flash"
    assert result.fallback_reason == "gemini:http_429_rate_limit"
    assert result.constraints.rush_order is None
    assert result.constraints.affected_machine == "A"
    assert result.constraints.max_margin_loss_idr == 40000


def test_gemini_timeout_falls_through_immediately_without_retry():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if "generativelanguage.googleapis.com" in url:
            raise httpx.ReadTimeout("timed out", request=request)
        return _deepseek_ok_response(
            {
                "incident_type": "RISK_AUDIT",
                "downtime_minutes": 0,
                "locked_orders": [],
                "forbid_subvendor": False,
            }
        )

    adapter = LLMAdapter(config=_test_config(), transport=httpx.MockTransport(handler))
    result = adapter.extract_constraints("RISK_AUDIT", "Cek risiko antrean hari ini")
    assert sum("generativelanguage.googleapis.com" in u for u in calls) == 1
    assert sum("api.modeluxai.com" in u for u in calls) == 1
    assert result.execution_mode == "DEEPSEEK"
    assert result.fallback_reason == "gemini:timeout_5s"


def test_all_providers_fail_returns_safe_mode_without_raising():
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "generativelanguage.googleapis.com" in url:
            return httpx.Response(503)
        return _deepseek_ok_response({"bukan_skema": "valid"})  # invalid schema

    adapter = LLMAdapter(config=_test_config(), transport=httpx.MockTransport(handler))
    result = adapter.extract_constraints(
        "MACHINE_DOWN",
        "Mesin A rusak 2 jam jangan pakai sub-vendor",
    )
    assert result.execution_mode == "SAFE_MODE_FALLBACK"
    assert result.engine == "safe-mode"
    assert result.model_id is None
    assert "gemini:http_503" in (result.fallback_reason or "")
    assert "deepseek:invalid_schema_after_retry" in (result.fallback_reason or "")
    assert result.constraints.affected_machine == "A"
    assert result.constraints.downtime_minutes == 120
    assert result.constraints.forbid_subvendor is True


def test_cache_serves_identical_prompt_without_second_http_call():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _gemini_ok_response(
            {
                "incident_type": "RISK_AUDIT",
                "downtime_minutes": 0,
                "locked_orders": [],
                "forbid_subvendor": False,
            }
        )

    adapter = LLMAdapter(config=_test_config(), transport=httpx.MockTransport(handler))
    first = adapter.extract_constraints("RISK_AUDIT", "Cek risiko antrean hari ini")
    second = adapter.extract_constraints("RISK_AUDIT", "  cek   risiko antrean hari ini  ")
    assert calls == 1
    assert first.from_cache is False
    assert second.from_cache is True
    assert second.execution_mode == "GEMINI"


def _collect_run(runner: DeterministicAgentRunner, **kwargs):
    async def _run():
        events = []
        async for ev in runner.stream_phase1(**kwargs):
            events.append(ev)
        return events

    return asyncio.run(_run())


def test_agent_runner_preset_uses_step_zero_without_llm():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise AssertionError("Preset murni tidak boleh memanggil LLM")

    adapter = LLMAdapter(config=_test_config(), transport=httpx.MockTransport(handler))
    runner = DeterministicAgentRunner(llm_adapter=adapter)
    events = _collect_run(
        runner,
        run_id="run-preset",
        session_id="sess-1",
        state=load_seed(),
        trigger_type="MACHINE_DOWN",
        trigger_payload={"affected_machine": "A", "downtime_minutes": 240, "is_preset": True},
        natural_language_prompt="Mesin A mati 4 jam",
    )
    assert calls == 0
    proposal = next(e for e in events if isinstance(e, AgentProposalEvent))
    gen_step = next(e for e in events if isinstance(e, AgentStepEvent) and e.tool_name == "generate_recovery_options")
    assert proposal.execution_mode == "SAFE_MODE_FALLBACK"
    assert gen_step.fallback_reason == "preset_deterministic"
    assert gen_step.status == "OK"


def test_agent_runner_propagates_llm_fallback_metadata_and_reject_constraints():
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "generativelanguage.googleapis.com" in url:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return _deepseek_ok_response(
            {
                "incident_type": "MACHINE_DOWN",
                "affected_machine": "A",
                "downtime_minutes": 240,
                "locked_orders": [],
                "forbid_subvendor": False,
            }
        )

    adapter = LLMAdapter(
        config=_test_config(),
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _s: None,
    )
    runner = DeterministicAgentRunner(llm_adapter=adapter)
    events = _collect_run(
        runner,
        run_id="run-reject",
        session_id="sess-1",
        state=load_seed(),
        trigger_type="MACHINE_DOWN",
        trigger_payload={},
        admin_constraints={
            "locked_order_codes": ["ORD-02"],
            "forbid_subvendor": True,
            "max_margin_loss_idr": 40000,
        },
        natural_language_prompt="Mesin A mati 4 jam, optimalkan ulang jadwal",
    )
    proposal = next(e for e in events if isinstance(e, AgentProposalEvent))
    gen_step = next(e for e in events if isinstance(e, AgentStepEvent) and e.tool_name == "generate_recovery_options")
    assert proposal.execution_mode == "DEEPSEEK"
    assert proposal.engine == "deepseek-v4.1-flash"
    assert proposal.model_id == "deepseek-v4.1-flash"
    assert gen_step.engine == "deepseek-v4.1-flash"
    assert gen_step.model_id == "deepseek-v4.1-flash"
    assert gen_step.fallback_reason == "gemini:http_429_rate_limit"
    assert gen_step.status == "FALLBACK"
    assert "ORD-02" in proposal.parsed_constraints["locked_orders"]
    assert proposal.parsed_constraints["forbid_subvendor"] is True
    assert proposal.parsed_constraints["max_margin_loss_idr"] == 40000
    strategies = {opt["strategy"] for opt in proposal.optimizer_result["options"]}
    assert "SUBVENDOR_OFFLOAD" not in strategies


def test_gemini_schema_includes_rush_order_for_free_text():
    rush_schema = GEMINI_RESPONSE_SCHEMA["properties"]["rush_order"]
    assert rush_schema["type"] == "object"
    assert rush_schema["nullable"] is True
    assert set(rush_schema["required"]) == {"product_code", "qty", "sla_deadline_minute"}

    def handler(request: httpx.Request) -> httpx.Response:
        return _gemini_ok_response(
            {
                "incident_type": "RUSH_ORDER",
                "downtime_minutes": 0,
                "rush_order": {
                    "order_code": "ORD-RUSH-01",
                    "product_code": "KAOS_SABLON",
                    "qty": 10,
                    "sla_deadline_minute": 240,
                    "value_idr": 1200000,
                    "estimated_margin_idr": 350000,
                },
                "locked_orders": [],
                "forbid_subvendor": False,
            }
        )

    adapter = LLMAdapter(config=_test_config(), transport=httpx.MockTransport(handler))
    result = adapter.extract_constraints("RUSH_ORDER", "Ada order kilat 10 kaos deadline jam 12")
    assert result.execution_mode == "GEMINI"
    assert result.constraints.rush_order is not None
    assert result.constraints.rush_order.product_code == "KAOS_SABLON"
    assert result.constraints.rush_order.qty == 10
    assert result.constraints.rush_order.sla_deadline_minute == 240


def test_safe_mode_extracts_rush_order_from_free_text():
    adapter = LLMAdapter(config=_test_config(force_safe_mode=True))
    result = adapter.extract_constraints("RUSH_ORDER", "Ada order kilat 10 kaos deadline jam 12")
    assert result.execution_mode == "SAFE_MODE_FALLBACK"
    assert result.constraints.rush_order is not None
    assert result.constraints.rush_order.qty == 10
    assert result.constraints.rush_order.sla_deadline_minute == 240
    assert result.constraints.rush_order.product_code == "KAOS_SABLON"


def test_agent_runner_relaxation_protects_explicit_admin_hard_constraints():
    def handler(request: httpx.Request) -> httpx.Response:
        return _gemini_ok_response(
            {
                "incident_type": "MACHINE_DOWN",
                "affected_machine": "A",
                "downtime_minutes": 240,
                "locked_orders": [],
                "forbid_subvendor": False,
            }
        )

    adapter = LLMAdapter(config=_test_config(), transport=httpx.MockTransport(handler))
    runner = DeterministicAgentRunner(llm_adapter=adapter)
    events = _collect_run(
        runner,
        run_id="run-hard-reject",
        session_id="sess-1",
        state=load_seed(),
        trigger_type="MACHINE_DOWN",
        trigger_payload={},
        admin_constraints={
            "locked_order_codes": ["ORD-02"],
            "forbid_subvendor": True,
            "max_margin_loss_idr": 40000,
        },
        natural_language_prompt="Mesin A mati 4 jam, optimalkan ulang jadwal",
    )
    proposal = next(e for e in events if isinstance(e, AgentProposalEvent))
    # Hard constraints admin TIDAK boleh dilonggarkan oleh adaptive relaxation
    assert "ORD-02" in proposal.parsed_constraints["locked_orders"]
    assert "ORD-02" not in proposal.parsed_constraints["unlock_orders"]
    assert proposal.parsed_constraints["forbid_subvendor"] is True
    assert proposal.parsed_constraints["max_margin_loss_idr"] == 40000
    assert proposal.parsed_constraints["downtime_minutes"] == 120
    assert proposal.is_relaxed is True
    assert "downtime" in (proposal.relaxation_note or "").lower()
    # Pastikan ORD-02 tetap terpaku di slot asalnya (Mesin A, 160..242) pada seluruh opsi hasil
    for opt in proposal.optimizer_result["options"]:
        ord02 = next(slot for slot in opt["proposed_schedule"] if slot["order_code"] == "ORD-02")
        assert (ord02["machine_code"], ord02["start_minute"], ord02["end_minute"]) == ("A", 160, 242)


def test_gemini_zero_margin_loss_and_empty_subvendor_normalized_when_no_budget_mentioned():
    def handler(request: httpx.Request) -> httpx.Response:
        return _gemini_ok_response(
            {
                "incident_type": "MACHINE_DOWN",
                "affected_machine": "A",
                "downtime_minutes": 240,
                "locked_orders": [],
                "forbid_subvendor": False,
                "max_margin_loss_idr": 0,
                "subvendor_code": "",
            }
        )

    adapter = LLMAdapter(config=_test_config(), transport=httpx.MockTransport(handler))
    runner = DeterministicAgentRunner(llm_adapter=adapter)
    events = _collect_run(
        runner,
        run_id="run-zero-budget",
        session_id="sess-1",
        state=load_seed(),
        trigger_type="MACHINE_DOWN",
        trigger_payload={},
        natural_language_prompt="Mesin A mati 4 jam mulai jam 08.00, amankan pesanan prioritas.",
    )
    proposal = next(e for e in events if isinstance(e, AgentProposalEvent))
    assert proposal.parsed_constraints["max_margin_loss_idr"] is None
    assert proposal.parsed_constraints["subvendor_code"] is None
    assert [opt["option_code"] for opt in proposal.optimizer_result["options"]] == ["A", "B", "C"]
