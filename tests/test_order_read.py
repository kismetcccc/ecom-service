"""Exercise the order branch through the same graph used for HTTP chat."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.config.settings import settings
from app.multi_agent.graph import build_multi_agent_graph
from app.multi_agent.order_read import parse_order_read
from app.multi_agent.quality import collect_evidence


ORDER = "ORD-20261201-BFEAF68E37DD1798"
OTHER = "ORD-20240115-001"


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(settings, "multi_agent_rules_enabled", True)
    manager = Mock()
    manager.available_tool_names.return_value = {"query_order"}
    owner = SimpleNamespace(
        raw_messages=[], router=Mock(), _plan_tasks=Mock(), _execute_plan=Mock(), _review_result=Mock(),
        agents={"postsale": SimpleNamespace(tool_manager=manager)},
    )
    graph = build_multi_agent_graph(owner)

    def turn(text):
        owner.raw_messages.append({"role": "user", "content": text})
        response = graph.invoke({"user_input": text, "review_enabled": True, "previous_message_ids": set()})["result"]
        owner.raw_messages.append({"role": "assistant", "content": response.model_dump_json()})
        owner.router.decide.assert_not_called()
        owner._execute_plan.assert_not_called()
        owner._review_result.assert_not_called()
        assert response.quality_review.reason_code == "DETERMINISTIC_ORDER_READ"
        return response
    return owner.raw_messages, manager, turn


def record(status="purchased", total=5999, **other):
    return {"success": True, "source": "business", "order": {
        "order_id": ORDER, "status": status, "total": total, **other}}


def test_explicit_order_id_then_two_followups(session):
    history, manager, turn = session
    manager.execute_tool.side_effect = [json.dumps(record()), json.dumps(record()), json.dumps(record("refunded", 29.90))]
    first = turn(f"请查订单 {ORDER}，告诉我订单状态和金额。")
    assert "已购买" in first.reply and "¥5999.00" in first.reply
    second = turn("请告诉我上一轮我问过的完整订单号是什么？直接回答这个编号。")
    assert second.reply == ORDER
    # A restarted process sees only serialized history. Status and price must be read again.
    history[:] = json.loads(json.dumps(history))
    third = turn("那这笔订单现在的状态和总金额呢？")
    assert "已退款" in third.reply and "¥29.90" in third.reply
    assert [call.args for call in manager.execute_tool.call_args_list] == [("query_order", {"order_id": ORDER})] * 3
    assert len(collect_evidence(history)) == 3


def append_exchange(history, tool, args, data):
    history.extend([
        {"role": "assistant", "tool_calls": [{"id":"legacy", "type":"function", "function":{
            "name":tool,"arguments":json.dumps(args)}}]},
        {"role":"tool", "tool_call_id":"legacy", "content":json.dumps(data)},
        {"role":"assistant", "content":"早期版本模型生成的回复"},
    ])


def test_authored_order_list_is_rechecked_under_current_user(session):
    history, manager, turn = session
    history.append({"role":"user","content":"我的订单"})
    append_exchange(history, "list_user_orders", {}, {"success":True, "count":1, "orders":[{"order_id":ORDER}]})
    manager.execute_tool.return_value = json.dumps({"success":False,"error_code":"NOT_FOUND"})
    response = turn("刚才的订单号是多少？")
    manager.execute_tool.assert_called_once_with("query_order",{"order_id":ORDER})
    assert response.task_status=="blocked" and ORDER not in response.reply


@pytest.mark.parametrize("prompt", ["它多少钱？", "这个的价格呢？"])
def test_pronouns_after_product_consultation_keep_original_routing(prompt):
    history = [{"role": "user", "content": "看看耳机"}]
    append_exchange(history, "query_product", {"keyword": "耳机"}, {"success": True, "products": []})
    assert parse_order_read(prompt, history) is None
    assert parse_order_read("上一轮订单号是什么？", history).order_id is None


def test_price_pronoun_requires_an_unambiguous_order_topic():
    history = [{"role": "user", "content": "请核对订单并查看其他商品"}]
    append_exchange(history, "query_order", {"order_id": ORDER}, record())
    assert parse_order_read("它多少钱？", history).order_id == ORDER
    history[-3]["tool_calls"][0]["id"] = "first-order-call"
    history[-2]["tool_call_id"] = "first-order-call"
    append_exchange(history, "query_product", {"keyword": "耳机"}, {"success": True, "products": []})
    assert parse_order_read("它多少钱？", history) is None
    assert parse_order_read("这笔订单多少钱？", history).order_id == ORDER


@pytest.mark.parametrize("case", ["prose","different_order","ambiguous","old_turn","orphan","failed","multiple_ids"])
def test_untrusted_or_ambiguous_reference_requires_clarification(session, case):
    history, manager, turn = session
    history.append({"role":"user","content":"查订单 "+ORDER})
    if case in {"prose","multiple_ids"}:
        history.append({"role":"assistant","content":f"订单号为 {ORDER}。"})
    elif case=="orphan":
        history.append({"role":"tool","tool_call_id":"legacy","content":json.dumps(record())})
    elif case=="ambiguous":
        append_exchange(history,"list_user_orders",{},{"success":True,"orders":[{"order_id":ORDER},{"order_id":OTHER}],"count":2})
    else:
        args={"order_id":OTHER if case=="different_order" else ORDER}
        append_exchange(history,"query_order",args,{"success":False} if case=="failed" else record())
        if case=="old_turn":
            history.extend([{"role":"user","content":"你好"},{"role":"assistant","content":"您好"}])
    prompt=f"查订单 {ORDER} 和 {OTHER} 的状态" if case=="multiple_ids" else "上一轮的订单号是什么"
    response=turn(prompt)
    assert response.task_outcomes[0].reason_code=="ORDER_ID_REQUIRED"
    manager.execute_tool.assert_not_called()
    assert ORDER not in response.reply and OTHER not in response.reply


@pytest.mark.parametrize("query", [
    "取消订单", "退款金额", "预计什么时候到", "是否有优惠", "和物流状态",
    "并记住我的尺码", "并删除信息", "和上周金额差多少", "转人工", "不要查询",
])
def test_complex_or_write_requests_retain_original_routing(query):
    assert parse_order_read(f"查订单 {ORDER} {query}",[]) is None


@pytest.mark.parametrize("payload", [
    {"success":False,"error_code":"UNAUTHORIZED"},
    {"success":True,"order":{"order_id":OTHER,"total":"0.00","status":"shipped"}},
    record(total="NaN"), record(total=-1), record(total="0.001"), record(total=100,currency="USD"),
    record(status="任意不可信文本"), record(total=True),
])
def test_unverified_payload_is_never_published_or_kept_as_evidence(session, payload):
    history, manager, turn = session
    manager.execute_tool.return_value = json.dumps(payload)
    result=turn(f"请查一下订单 {ORDER} 的状态和金额")
    assert result.task_status=="blocked" and ORDER not in result.reply
    assert collect_evidence(history)[0].data["success"] is False


def test_only_requested_fields_and_demo_label(session):
    history, manager, turn = session
    data=record(status="shipped", total="1.001", note="自由文本不应进入回复")
    data["source"]="demo_seed"
    manager.execute_tool.return_value=json.dumps(data)
    result=turn(f"查询订单 {ORDER} 的状态")
    assert "已发货" in result.reply and "演示订单" in result.reply and "¥" not in result.reply
    assert "自由文本" not in str(collect_evidence(history)[0].data)
