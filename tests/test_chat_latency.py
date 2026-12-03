import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openai import OpenAI

from app.agent.chat import EcomAgent
from app.agent.context_budget import ContextBudgetManager
from app.agent.memory.manager import MemoryManager
from app.agent.memory.session_service import MemorySessionService
from app.chat_progress import measure_turn, publish_stage, record_model_send, stage_listener
from app.config.llm_transport import GuardedModelClient
from app.config.settings import settings
from app.multi_agent.order_read import parse_order_read
from app.schemas.response import CustomerServiceResponse, IntentType, QualityReview
from app.server import pool


@pytest.mark.parametrize("mcp_enabled", [False, True])
def test_runtime_preload_does_not_start_a_customer_session(monkeypatch, mcp_enabled):
    agent_class = Mock()
    resolve = Mock(return_value=agent_class)
    load_module = Mock()
    monkeypatch.setattr(pool, "_configured_agent_class", resolve)
    monkeypatch.setattr(pool, "import_module", load_module)
    monkeypatch.setattr(settings, "mcp_enabled", mcp_enabled)
    pool.preload_chat_runtime()
    resolve.assert_called_once()
    agent_class.assert_not_called()
    assert load_module.call_count == int(mcp_enabled)


@pytest.mark.parametrize(("provider_fails", "global_limit"), [(False, 20), (True, 2)])
def test_metadata_uses_small_schema_one_budget_and_original_reply(monkeypatch, provider_fails, global_limit):
    monkeypatch.setattr(settings, "llm_timeout_seconds", global_limit)
    monkeypatch.setattr(settings, "response_metadata_timeout_seconds", 6)
    attempts = []
    original = "已记录您的问题，请补充商品型号。"

    def provider(request):
        attempts.append(request)
        if provider_fails:
            raise httpx.ReadTimeout("fixture timeout", request=request)
        fields = {"intent": "product_consult", "confidence": 0.9, "requires_human": False,
                  "follow_up_question": "商品型号是什么？", "reply": "改写的正文",
                  "workflow_id": "untrusted", "refund_action": {"order_id": "X", "workflow_id": "Y"}}
        return httpx.Response(200, json={"id": "sample", "object": "chat.completion", "created": 1,
            "model": "fixture", "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": json.dumps(fields)}}]})

    agent = EcomAgent.__new__(EcomAgent)
    agent.model = "fixture"
    with OpenAI(api_key="fixture", max_retries=0, http_client=httpx.Client(
        transport=httpx.MockTransport(provider)
    )) as agent.client:
        result = agent._extract_structured_response("我要投诉" if provider_fails else "咨询商品", original)
    assert len(attempts) == 1
    assert attempts[0].extensions["timeout"]["read"] == min(6, global_limit)
    schema = json.loads(attempts[0].content)["response_format"]["json_schema"]["schema"]
    assert set(schema["properties"]) == {"intent", "confidence", "requires_human", "follow_up_question"}
    assert result.reply == original and result.workflow_id is None and result.refund_action is None
    if provider_fails:
        assert result.intent == IntentType.COMPLAINT and result.requires_human
    else:
        assert result.intent == IntentType.PRODUCT_CONSULT and result.follow_up_question == "商品型号是什么？"


def test_progress_counts_actual_sends_per_request_and_handles_listener_failure(caplog):
    gate = Mock()
    gate.enter.side_effect = [True, False]
    listener = Mock(side_effect=RuntimeError("disconnected"))
    token = stage_listener.set(listener)
    caplog.set_level("INFO", logger="uvicorn.error.chat_latency")
    try:
        with measure_turn() as timing, GuardedModelClient(gate=gate, transport=httpx.MockTransport(
            lambda _: httpx.Response(200)
        )) as client:
            publish_stage("business")
            publish_stage("metadata")
            with ThreadPoolExecutor(1) as pool:
                assert pool.submit(copy_context().run, client.get, "http://model.invalid").result().status_code == 200
            assert client.get("http://model.invalid").status_code == 429
            publish_stage("save")
        record_model_send()
        with pytest.raises(ValueError), measure_turn() as later:
            raise ValueError("private-content")
    finally:
        stage_listener.reset(token)
    assert timing.model_calls == 1 and later.model_calls == 0
    assert set(timing.elapsed_ms) == {"prepare", "business", "metadata", "save"}
    assert [item.args[0] for item in listener.call_args_list] == ["business", "save"]
    assert "outcome=success" in caplog.text and "outcome=error" in caplog.text
    assert "private-content" not in caplog.text


def test_pure_reads_defer_compaction_but_keep_recent_order_evidence():
    order_id = "ORD-20240115-001"
    result = CustomerServiceResponse(intent=IntentType.ORDER_QUERY, confidence=1, reply=order_id,
        quality_review=QualityReview(status="skipped", mode="enforce", reason_code="DETERMINISTIC_ORDER_READ"))
    memory = Mock()
    memory.stm_to_dict.return_value = {}
    memory.memory_enabled = True
    memory.update_short_term = MemoryManager.update_short_term.__get__(memory)
    summary = Mock(return_value="此前有订单查询")
    owner = SimpleNamespace(raw_messages=[], summary=None, history_threshold=4, history_keep_recent=2,
        memory_manager=memory, context_budget=ContextBudgetManager(10000, 400, 2), session_path="fixture",
        client=None, model="fixture", _memory_summarizer=lambda: summary)

    def business(_):
        owner.raw_messages.extend([
            {"role": "assistant", "tool_calls": [{"id": "call", "type": "function",
             "function": {"name": "query_order", "arguments": json.dumps({"order_id": order_id})}}]},
            {"role": "tool", "tool_call_id": "call", "content": json.dumps(
                {"success": True, "order": {"order_id": order_id}})},
        ])
        return result

    owner._execute_mode_turn = business
    service = MemorySessionService(owner)
    service.save = Mock()
    for repeat in range(3):
        service.execute_turn("查询订单 " + order_id)
        assert summary.call_count == (1 if repeat == 2 else 0)
    assert len(owner.raw_messages) == 4
    assert parse_order_read("刚刚的订单号是什么", owner.raw_messages).order_id == order_id
    assert memory.last_short_term_stats["reason"] == "deterministic_order_read"
    memory.stm.update.assert_not_called()
    assert service.save.call_count == memory.commit_long_term_checkpoint.call_count == 3
