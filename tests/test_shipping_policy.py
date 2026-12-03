"""Exercise the web chat's shipping-policy branch with local, versioned sources."""

import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.agent.rag.chunker import chunk_markdown_dir
from app.config.settings import settings
from app.multi_agent.graph import build_multi_agent_graph
from app.multi_agent.planner import TaskPlan
from app.multi_agent.router import RouteDecision, Router
from app.schemas.response import CustomerServiceResponse, IntentType


WEB_QUESTION = "订单满多少钱包邮？不满要收多少运费？"
STANDARD_ORDER = "请查询配送政策。普通非会员在非偏远地区买普通小件，满多少元包邮，不满要收多少元？请引用政策。"


def test_knowledge_service_can_import_wiki_before_chat_graph():
    # The test process already imported the graph, while MCP starts with wiki_runtime.
    subprocess.run([sys.executable, "-c", "from app.agent.wiki_runtime import current_sources"],
                   check=True, timeout=30)


@pytest.fixture
def policy_store(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "kb_dir", str(tmp_path))
    monkeypatch.setattr(settings, "rag_allow_demo_policies", True)

    def publish(*, threshold=99, fee=8, status="demo", version="v1", end=""):
        (tmp_path / "配送说明.md").write_text(
            "# 配送说明\n\n## 一、发货方式\n\n快递配送。\n\n"
            "## 二、运费规则\n\n"
            f"- **包邮门槛**：单笔订单满 {threshold} 元包邮，不满则收取 {fee} 元基础运费。\n"
            "- **大件商品**：按体积重计费，详情页明示。\n", encoding="utf-8")
        (tmp_path / "policies.json").write_text(json.dumps({"配送说明": {
            "policy_id": "shipping", "owner": "operations", "version": version,
            "status": status, "source_url": "https://shop.example/shipping",
            "effective_from": "2020-01-01", "effective_to": end,
        }}, ensure_ascii=False), encoding="utf-8")
        return [chunk.to_dict() for chunk in chunk_markdown_dir(tmp_path)]

    return publish


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.setattr(settings, "multi_agent_rules_enabled", True)
    monkeypatch.setattr(settings, "multi_agent_review_mode", "enforce")
    manager = Mock()
    manager.available_tool_names.return_value = {"search_knowledge"}
    router = Router(Mock(), "unused")
    fallback = CustomerServiceResponse(intent=IntentType.OTHER, confidence=1, reply="专家按原流程处理")
    owner = SimpleNamespace(
        router=router, raw_messages=[], agents={"presale": SimpleNamespace(tool_manager=manager)},
        _plan_tasks=Mock(return_value=TaskPlan((), False)), _execute_plan=Mock(return_value=fallback),
        _review_result=Mock(side_effect=lambda question, result, previous: result),
    )
    graph = build_multi_agent_graph(owner)

    def ask(question):
        return graph.invoke({"user_input": question, "previous_message_ids": set(),
                             "review_enabled": True})["result"]

    return owner, manager, ask


@pytest.mark.parametrize("question,provider", [(WEB_QUESTION, "wiki"), (STANDARD_ORDER, "rag")])
def test_shipping_chat_quotes_only_the_relevant_demo_section(chat, policy_store, question, provider):
    owner, manager, ask = chat
    hits = policy_store()
    manager.execute_tool.return_value = json.dumps({"success": True, "provider": provider, "results": hits})
    result = ask(question)
    assert result.intent == IntentType.POLICY_CONSULT and not result.requires_human
    assert "演示" in result.reply and "满 99 元包邮" in result.reply and "8 元基础运费" in result.reply
    assert "按体积重计费" in result.reply and "快递配送" not in result.reply
    assert result.knowledge_status == "VERIFIED_DEMO" and result.knowledge_providers == [provider]
    cited = [source.chunk_id for source in result.sources]
    assert cited == [hit["chunk_id"] for hit in hits if hit["section"] == "二、运费规则"]
    assert [hit["chunk_id"] for hit in json.loads(owner.raw_messages[-1]["content"])["results"]] == cited
    assert result.quality_review.facts_only and result.quality_review.evidence_count == 1
    assert manager.execute_tool.call_count == 1
    owner.router.client.chat.completions.create.assert_not_called()
    owner._plan_tasks.assert_not_called()
    owner._review_result.assert_not_called()


def test_published_price_changes_are_used_on_the_next_question(chat, policy_store):
    _, manager, ask = chat
    for threshold, fee, version in [(99, 8, "v1"), (120, 12, "v2")]:
        hits = policy_store(threshold=threshold, fee=fee, status="published", version=version)
        manager.execute_tool.return_value = json.dumps({"success": True, "provider": "rag", "results": hits})
        result = ask(WEB_QUESTION)
        assert f"满 {threshold} 元包邮" in result.reply and f"{fee} 元基础运费" in result.reply
        assert "演示" not in result.reply and result.knowledge_status == "VERIFIED"
        assert len(result.sources) == 1 and result.sources[0].version == version
        assert result.sources[0].is_demo is False


@pytest.mark.parametrize("failure", ["tool_error", "missing_section", "wrong_text", "stale_version",
                                     "expired", "demo_disabled"])
def test_missing_or_mismatched_evidence_uses_specialist_and_review(chat, policy_store, monkeypatch, failure):
    owner, manager, ask = chat
    hits = (policy_store(status="published", end="2021-01-01") if failure == "expired" else policy_store())
    rule = next(hit for hit in hits if hit["section"] == "二、运费规则")
    if failure == "missing_section":
        hits.remove(rule)
    elif failure == "wrong_text":
        rule["text"] = rule["text"].replace("99", "199")
    elif failure == "stale_version":
        rule["version"] = "old"
    elif failure == "demo_disabled":
        monkeypatch.setattr(settings, "rag_allow_demo_policies", False)

    manager.execute_tool.return_value = json.dumps({"success": failure != "tool_error", "results": hits})
    assert ask(WEB_QUESTION).reply == "专家按原流程处理"
    manager.execute_tool.assert_called_once()
    owner._plan_tasks.assert_called_once()
    owner._execute_plan.assert_called_once()
    owner._review_result.assert_called_once()


@pytest.mark.parametrize("question,intents", [
    ("新疆偏远地区，订单满多少钱包邮？", ("policy",)),
    ("钻石会员订单满多少钱包邮？", ("policy",)),
    ("这笔订单满多少钱包邮？", ("order", "policy")),
    ("订单满多少钱包邮？再推荐一款耳机。", ("product", "policy")),
    (WEB_QUESTION, ("order", "policy")),
])
def test_special_cases_and_mixed_routes_keep_specialist_flow(chat, question, intents):
    owner, manager, ask = chat
    owner.router.decide = Mock(return_value=RouteDecision("presale", intents, 1, "fixture"))
    assert ask(question).reply == "专家按原流程处理"
    manager.execute_tool.assert_not_called()
    owner._execute_plan.assert_called_once()
    owner._review_result.assert_called_once()
