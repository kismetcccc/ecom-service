"""Narrow order lookups over the current specialist's authenticated read tool."""

import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from app.config.settings import settings
from app.multi_agent.quality import collect_evidence
from app.multi_agent.workflow import call_scoped_tool
from app.schemas.response import CustomerServiceResponse, IntentType, QualityReview, TaskOutcome


_ORDER_ID = re.compile(r"ORD-[A-Z0-9]+(?:-[A-Z0-9]+)*", re.IGNORECASE | re.ASCII)
_STATUS = {
    "pending_payment": "待付款", "pending": "待发货", "purchased": "已购买",
    "shipped": "已发货", "delivered": "已签收", "cancelled": "已取消",
    "refund_processing": "退款处理中", "refunded": "已退款",
}
# Consume the whole utterance. Extra actions, personal facts and policy questions
# belong to the ordinary router even when the message also contains an order ID.
_WORDS = """
请 请问 可以 吗 帮我 帮忙 麻烦 我想知道 我想看 我想查 我想问 告诉我 给我
查询 查一下 查下 查 查看 看看 看下 看一下 核对 再查 再
订单 编号 订单号 订单编号 完整 完整的 是 是什么 是多少 多少 多少钱 哪个 哪一笔
刚才 刚刚 上一轮 上轮 上一条 上一个 上次 我问过 我查过 问过 查过 查的 问的 提到 提到过
这笔 这单 这个 那笔 那个 那单 上述 该 它 我的 我 的 那 现在 当前 最新
状态 金额 总金额 总额 合计 价格 和 及 还有 顺便 直接 只 回答 回复 复述 说出 说 呢 一下
"""
_WORD = re.compile("|".join(sorted(_WORDS.split(), key=len, reverse=True)) + r"|\x00")
_AMOUNT = re.compile("金额|总额|多少钱|合计|价格")


@dataclass(frozen=True)
class OrderRead:
    order_id: str | None
    status: bool
    amount: bool


def _previous_order(history, user_input):
    """Only accept tool-bound evidence from the immediately preceding user turn."""
    end = len(history)
    if end and history[-1].get("role") == "user" and history[-1].get("content") == user_input:
        end -= 1
    start = next((i for i in range(end - 1, -1, -1) if history[i].get("role") == "user"), None)
    if start is None:
        return None
    ids = set()
    try:
        for item in collect_evidence(history[start + 1:end]):
            if item.tool not in {"query_order", "list_user_orders"}:
                if "订单" not in user_input:
                    return None  # A pronoun could refer to a different subject from that turn.
                continue
            if item.data["success"] is not True:
                return None
            if item.tool == "query_order":
                order_id = item.data["order"]["order_id"]
                if order_id != item.arguments.get("order_id"):
                    return None
            else:
                orders = item.data["orders"]
                if not isinstance(orders, list) or len(orders) != 1 or item.data.get("count") != 1:
                    return None
                order_id = orders[0]["order_id"]
            if not isinstance(order_id, str) or len(order_id) > 64 or not _ORDER_ID.fullmatch(order_id):
                return None
            ids.add(order_id)
    except (ValueError, TypeError, KeyError, AttributeError):
        return None
    return ids.pop() if len(ids) == 1 else None


def parse_order_read(text: str, history) -> OrderRead | None:
    if len(text) > 220 or "\x00" in text:
        return None
    order_ids = set(_ORDER_ID.findall(text))
    if any(len(value) > 64 for value in order_ids):
        return None
    words = re.sub(r"[\s，,。.!！?？:：、]+", "", _ORDER_ID.sub("\x00", text))
    if not words or _WORD.sub("", words) or words.replace("\x00", "") in {"", "订单号", "订单编号"}:
        return None  # A bare ID may be the answer to an existing return workflow.
    amount = bool(_AMOUNT.search(words))
    status = "状态" in words
    asks_id = "订单号" in words or "编号" in words
    repeat_id = (not (amount or status) and asks_id
                 and (not order_ids or any(word in words for word in ("复述", "回答", "说出"))))
    if not order_ids and not (status or amount or repeat_id):
        return None  # Leave general "查看我的订单" to the order-list tool.
    explicit = {value.upper() for value in order_ids}
    if explicit:
        order_id = next(iter(explicit)) if len(explicit) == 1 else None
    else:
        order_id = _previous_order(history, text)
        if not order_id and "订单" not in words:
            return None
    default_fields = not (repeat_id or amount or status)
    return OrderRead(order_id, status or default_fields, amount or default_fields)


def _read_total(order):
    # The existing catalog and storefront use yuan for legacy rows without a currency.
    if order.get("currency", "CNY") != "CNY":
        return None
    raw = str(order.get("total"))
    if len(raw) > 40:
        return None
    try:
        amount = Decimal(raw)
        if not amount.is_finite() or not 0 <= amount < 10**14 or amount != amount.quantize(Decimal("0.01")):
            return None
        return format(amount, ".2f")
    except InvalidOperation:
        return None


def run_order_read(request, agents):
    response = CustomerServiceResponse(
        intent=IntentType.ORDER_QUERY, confidence=1,
        reply="请提供一个要查询的订单号，以便核对。",
        quality_review=QualityReview(
            status="disabled" if settings.multi_agent_review_mode == "off" else "skipped",
            mode=settings.multi_agent_review_mode, reason_code="DETERMINISTIC_ORDER_READ",
        ),
    )
    if not request.order_id:
        response.task_outcomes = [TaskOutcome(label="订单查询", status="skipped", reason_code="ORDER_ID_REQUIRED")]
        return response, []
    data, trace = call_scoped_tool(agents, "postsale", "query_order", {"order_id": request.order_id})
    order = data.get("order")
    safe = {}
    if data["success"] is True and isinstance(order, dict) and order.get("order_id") == request.order_id:
        safe["order_id"] = request.order_id
        if isinstance(order.get("status"), str) and order["status"] in _STATUS:
            safe["status"] = order["status"]
        total = _read_total(order)
        if total is not None:
            safe["total"] = total
    if not safe or (request.status and "status" not in safe) or (request.amount and "total" not in safe):
        response.reply = "暂时无法核实该订单，请核对订单号或稍后重试。"
        response.task_status = "blocked"
        response.task_outcomes = [TaskOutcome(label="订单查询", status="blocked", reason_code="ORDER_UNVERIFIED")]
        trace[-1]["content"] = json.dumps({"success": False, "error_code": "ORDER_UNVERIFIED"})
        return response, trace
    demo = data.get("source") in ("demo_seed", "demo")
    prefix = "演示订单" if demo else "订单"
    details = []
    if request.status:
        details.append("状态为" + _STATUS[safe["status"]])
    if request.amount:
        details.append("总金额为 ¥" + safe["total"])
    if details:
        response.reply = f"{prefix}号为 {request.order_id}，" + "，".join(details) + "。"
    else:
        response.reply = f"演示订单号为 {request.order_id}。" if demo else request.order_id
    response.task_outcomes = [TaskOutcome(label="订单查询", status="verified", agent="postsale")]
    response.quality_review.facts_only = True
    response.quality_review.evidence_count = 1
    evidence = {"success": True, "order": safe}
    if data.get("source") in ("demo_seed", "demo", "business"):
        evidence["source"] = data["source"]
    trace[-1]["content"] = json.dumps(evidence)
    return response, trace
