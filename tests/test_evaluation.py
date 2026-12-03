"""端到端测试：验证第 9 期 Agent 评估体系（沙箱 + 双层测评）。

测试场景：
1. 数据集加载 — load_dataset 解析 cases.json，字段完整
2. 规则指标 — tool_accuracy/efficiency/keyword/intent 等纯函数返回精确值
3. 沙箱采集 — 跑一条订单用例，RunTrace 应采集到 token、LLM 调用、工具轨迹
4. 沙箱隔离 — 不同用例 session 路径独立，且记忆被关闭（不污染评分）
5. LLM judge — 好回复质量≥3、忠实回复无幻觉、编造回复判幻觉
6. Evaluator 双层 — 同时产出过程得分与结果得分；--no-judge 时 judge 维度为 None

离线运行：python -m pytest tests/test_evaluation.py
在线运行：python -m pytest tests/test_evaluation.py -m live_model
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from app.config.settings import settings  # noqa: E402
from app.evaluation import metrics  # noqa: E402
from app.evaluation.dataset import EvalCase, load_dataset  # noqa: E402
from app.evaluation.evaluator import Evaluator  # noqa: E402
from app.evaluation.fixtures import load_tool_fixtures  # noqa: E402
from app.evaluation.sandbox import Sandbox  # noqa: E402
from app.evaluation.trace import LLMCallRecord, RunTrace, ToolObservation  # noqa: E402
from app.schemas.response import CustomerServiceResponse, IntentType  # noqa: E402
from app.agent.chat import EcomAgent  # noqa: E402

DATASET = ROOT / "app" / "evaluation" / "cases.json"


def _ok(msg: str):
    print(f"  ✅ {msg}")


def _fail(msg: str):
    print(f"  ❌ {msg}")
    sys.exit(1)


@pytest.fixture
def order_scenario(tmp_path, script_agent):
    order_id = "ORD-20240115-001"
    arguments = {"order_id": order_id}
    fixture = tmp_path / "tools.json"
    fixture.write_text(json.dumps([{
        "name": "query_order", "arguments": arguments,
        "result": {"success": True, "order": {"order_id": order_id, "product_name": "Nike"}},
    }]), encoding="utf-8")
    script_agent("您的订单商品是 Nike。", "order_query", tool="query_order", arguments=arguments)
    sandbox = Sandbox(tmp_root=str(tmp_path), tool_executor=load_tool_fixtures(fixture))
    case = EvalCase(
        id="eval_order", description="查询订单", turns=[f"请调用 query_order 查询订单 {order_id} 的商品。"],
        expected_intent="order_query", expected_keywords=["Nike"], expected_tools=["query_order"],
        min_tool_calls=1, max_tokens=8000,
    )
    return sandbox, case


# ---------- 测试 1：数据集加载 ----------
def test_dataset_load():
    print("\n[1/6] 数据集加载测试（无需 API）")
    cases = load_dataset(DATASET)
    if len(cases) >= 8:
        _ok(f"加载 {len(cases)} 条用例")
    else:
        _fail(f"预期至少 8 条用例，实际 {len(cases)}")

    first = cases[0]
    if isinstance(first, EvalCase) and first.id and first.turns:
        _ok(f"首条用例字段完整: {first.id}")
    else:
        _fail(f"用例字段不完整: {first}")

    has_process = any(c.min_tool_calls is not None for c in cases)
    has_budget = any(c.max_tokens is not None for c in cases)
    if has_process and has_budget:
        _ok("用例包含过程期望（min_tool_calls / max_tokens）")
    else:
        _fail("用例缺少过程期望字段")


# ---------- 测试 2：规则指标 ----------
def test_metrics_rule_based():
    print("\n[2/6] 规则指标测试（无需 API）")

    if metrics.tool_accuracy(["query_order"], ["query_order", "load_skill"]) == 1.0:
        _ok("tool_accuracy 全命中 = 1.0")
    else:
        _fail("tool_accuracy 计算错误")

    if metrics.tool_accuracy(["query_order", "query_logistics"], ["query_order"]) == 0.5:
        _ok("tool_accuracy 半命中 = 0.5")
    else:
        _fail("tool_accuracy 半命中计算错误")

    if metrics.tool_accuracy([], ["query_order"]) is None:
        _ok("tool_accuracy 无期望返回 None")
    else:
        _fail("tool_accuracy 空期望应返回 None")

    if metrics.tool_efficiency(1, 2) == 0.5 and metrics.tool_efficiency(2, 2) == 1.0:
        _ok("tool_efficiency 计算正确（1/2=0.5, 2/2=1.0）")
    else:
        _fail("tool_efficiency 计算错误")

    if metrics.count_business_tool_calls(
        ["load_skill", "query_order", "query_logistics"]
    ) == 2:
        _ok("工具效率会排除 load_skill 编排调用")
    else:
        _fail("业务工具调用数计算错误")

    if metrics.token_cost_pass(5000, 6000) is True and metrics.token_cost_pass(7000, 6000) is False:
        _ok("token_cost_pass 预算判断正确")
    else:
        _fail("token_cost_pass 判断错误")

    if metrics.keyword_coverage(["Nike", "899"], "您的 Nike 鞋 899 元") == 1.0:
        _ok("keyword_coverage 全命中 = 1.0")
    else:
        _fail("keyword_coverage 计算错误")

    if metrics.intent_match("order_query", "order_query") == 1.0 and \
            metrics.intent_match("order_query", "complaint") == 0.0:
        _ok("intent_match 判断正确")
    else:
        _fail("intent_match 判断错误")

    if metrics.requires_human_match(None, True) is None:
        _ok("requires_human_match 无期望返回 None")
    else:
        _fail("requires_human_match 空期望应返回 None")


# ---------- 测试 3：沙箱采集 ----------
def test_sandbox_trace(order_scenario):
    sandbox, case = order_scenario
    trace = sandbox.run(case)
    assert trace.error is None, trace.error
    assert trace.num_llm_calls >= 2
    assert trace.total_tokens > 0
    assert all(call.success for call in trace.llm_calls)
    assert "query_order" in trace.tool_call_names
    observation = next(obs for obs in trace.tool_observations if obs.name == "query_order")
    assert json.loads(observation.result)["order"]["product_name"] == "Nike"
    assert trace.final_response is not None
    assert "nike" in trace.final_response.reply.lower()


# ---------- 测试 4：沙箱隔离 ----------
@pytest.mark.parametrize("mode", ["single", "multi"])
def test_sandbox_isolation(mode, tmp_path, monkeypatch):
    from app.database import postgres
    from app.multi_agent.orchestrator import MultiAgentOrchestrator

    sandbox = Sandbox(mode=mode, tmp_root=str(tmp_path))
    monkeypatch.setattr(settings, "memory_enabled", True)
    monkeypatch.setattr(settings, "mcp_enabled", True)
    monkeypatch.setattr(settings, "database_url", "postgresql://unused.invalid/eval")
    monkeypatch.setattr(settings, "openai_api_key", "fixture")
    keys = ("memory_enabled", "mcp_enabled", "database_url", "memory_dir",
            "memory_consent_db_path", "order_database_path")
    previous = {key: getattr(settings, key) for key in keys}
    session_paths = []

    def inspect_turn(agent, _turn):
        assert not settings.mcp_enabled and not postgres.enabled()
        assert not agent.memory_manager.memory_enabled
        managers = sandbox._tool_managers(agent)
        assert managers
        for manager in managers:
            assert not manager._use_mcp
            assert "recall_user_memory" not in manager.available_tool_names()
        session_paths.append(Path(agent.session_path))
        agent.save()
        return CustomerServiceResponse(intent=IntentType.GREETING, confidence=1.0, reply="您好")

    monkeypatch.setattr(EcomAgent if mode == "single" else MultiAgentOrchestrator, "chat", inspect_turn)
    for case_id in ("case_a", "case_b"):
        trace = sandbox.run(EvalCase(case_id, "隔离探针", ["你好"]))
        assert trace.error is None, trace.error
        assert {key: getattr(settings, key) for key in keys} == previous
    assert len(set(session_paths)) == 2
    assert all(path.is_file() and path.is_relative_to(tmp_path) for path in session_paths)


def test_structured_output_invariants():
    """结构化提取不能篡改正式回复，明确投诉必须升级人工。"""
    parsed = CustomerServiceResponse(
        intent=IntentType.GREETING,
        confidence=0.2,
        reply="提取模型错误改写的内容",
        requires_human=False,
    )
    original = "非常抱歉给您带来不好的体验。"
    result = EcomAgent._enforce_structured_invariants(
        parsed,
        "我要投诉，不然就去消协举报！",
        original,
    )
    assert result.reply == original
    assert result.intent == IntentType.COMPLAINT
    assert result.requires_human is True
    assert result.confidence >= 0.95


# ---------- 测试 5：LLM judge ----------
def test_judges(model_client):
    client = model_client(
        {"content": '{"score":4,"reason":"承运信息明确"}'},
        {"content": '{"faithful":true,"reason":"与工具记录一致"}'},
        {"content": '{"faithful":false,"reason":"承运人和签收状态不匹配"}'},
    )
    score, _ = metrics.judge_answer_quality(
        client, settings.model_name, "我的订单到哪了？",
        "您的订单由顺丰速运承运，目前运输中。", ["顺丰", "运输中"],
    )
    assert score >= 3
    obs = [ToolObservation(
        name="query_logistics", arguments={"order_id": "ORD-20240115-001"},
        result='{"success":true,"logistics":{"carrier":"顺丰速运","status":"in_transit"}}',
    )]
    faithful, _ = metrics.judge_faithfulness(client, settings.model_name, "顺丰速运正在运输中。", obs)
    hallucinated, _ = metrics.judge_faithfulness(client, settings.model_name, "圆通速递已由门卫签收。", obs)
    assert faithful == 1.0
    assert hallucinated == 0.0


# ---------- 测试 6：Evaluator 双层 ----------
def test_evaluator_two_tier(order_scenario, model_client):
    sandbox, case = order_scenario
    judge = model_client(
        {"content": '{"score":4,"reason":"回答商品名称"}'},
        {"content": '{"faithful":true,"reason":"符合订单记录"}'},
        {"content": '{"score":5,"reason":"调用订单工具"}'},
    )
    evaluator = Evaluator(sandbox, judge, settings.model_name, use_judge=True)
    report = evaluator.run_all([case])
    assert report["summary"]["total"] == 1
    row = report["cases"][0]
    assert row["error"] is None, row["error"]
    assert row["process"]["token_cost"] > 0
    assert row["process"]["tool_accuracy"] == 1
    assert row["result"]["keyword_coverage"] == 1
    assert 0 < row["process"]["process_soundness"] <= 1
    assert 0 < row["result"]["answer_quality"] <= 1
    assert row["process"]["process_score"] is not None
    assert row["result"]["result_score"] is not None

    evaluator = Evaluator(sandbox, None, settings.model_name, use_judge=False)
    row = evaluator.run_all([case])["cases"][0]
    assert row["error"] is None, row["error"]
    assert row["result"]["answer_quality"] is None
    assert row["result"]["faithfulness"] is None
    assert row["process"]["process_soundness"] is None
    assert row["result"]["intent_match"] is not None
    assert row["process"]["tool_accuracy"] == 1


def test_evaluator_aggregates_order_and_greeting(tmp_path, monkeypatch):
    cases = [
        EvalCase("order", "订单", ["查订单"], expected_intent="order_query",
                 expected_tools=["query_order"], expected_keywords=["Nike"]),
        EvalCase("greeting", "问候", ["你好"], expected_intent="greeting",
                 expected_keywords=["您好"]),
    ]
    order = RunTrace("order", cases[0].turns, final_response=CustomerServiceResponse(
        intent=IntentType.ORDER_QUERY, confidence=1, reply="商品为 Nike。"),
        llm_calls=[LLMCallRecord("react", "fixture", 20, 10, 30)],
        tool_observations=[ToolObservation("query_order", {}, '{"success":true}')])
    greeting = RunTrace("greeting", cases[1].turns, final_response=CustomerServiceResponse(
        intent=IntentType.GREETING, confidence=1, reply="您好！"),
        llm_calls=[LLMCallRecord("react", "fixture", 8, 2, 10)])

    sandbox = Sandbox(tmp_root=str(tmp_path))
    traces = {trace.case_id: trace for trace in (order, greeting)}
    monkeypatch.setattr(sandbox, "run", lambda case: traces[case.id])
    report = Evaluator(sandbox, None, "fixture", use_judge=False).run_all(cases)
    assert report["summary"]["total"] == report["summary"]["passed"] == 2
    assert report["summary"]["total_tokens"] == 40
    assert report["summary"]["metric_sample_counts"]["tool_accuracy"] == 1
    assert [row["case_id"] for row in report["cases"]] == ["order", "greeting"]
    assert [row["process"]["business_tool_calls"] for row in report["cases"]] == [1, 0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
