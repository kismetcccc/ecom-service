"""Read one explicitly requested profile field from the current user's memory."""

import re
from time import perf_counter

from app.agent.memory.privacy import filter_memory_text
from app.schemas.response import CustomerServiceResponse, IntentType, TaskOutcome


# These are the stable, correctable fields defined in the memory extraction prompt.
# Restrict the entire utterance to a self-query; actions, other people and new
# values must continue through the normal conversational routes.
_FIELDS = {
    "identity.name": re.compile(r"称呼|昵称|名字|姓名|叫什么|怎么叫|怎么称呼"),
    "preference.color": re.compile(r"颜色|色系"),
    "preference.shoe_size": re.compile(r"鞋码|鞋号|几码"),
}
_WORDS = """
请问 请 告诉我 告诉 直接 回答 回复 只要 就好 就行 只需 说出 复述 提醒
之前 此前 以前 过去 上次 上回 曾经 先前 后来 以后 上一轮 长期 一直
明确 要求 让 希望 约定 记过 记住 记得 记下 记录 保存 还 会 用 使用
我 自己 本人 你 给 为 在 里 中 时 的 是 了 什么 哪种 哪个 哪些 哪一 多少 多大
吗 呢 么 是不是 如何 怎么 叫 客服 服务 会话 对话 我的
称呼 昵称 名字 姓名 叫什么 怎么叫 偏好 偏爱的 喜欢 偏爱 最喜欢
买 购买 购买时 穿 衣服 服装 衣物 颜色 色系 什么颜色 鞋子 鞋 鞋码 鞋号 几码
"""
_WORD = re.compile("|".join(sorted(_WORDS.split(), key=len, reverse=True)))
_QUESTION = re.compile(r"什么|哪[种个些一]|多少|多大|几码|怎么|如何|告诉|复述|说出|记得.*[吗么]")
_RECALL = re.compile(r"之前|此前|以前|过去|上次|上回|曾经|先前|上一轮|长期|记过|记住|记得|记下|记录|保存")
_COLOR_PREFERENCE = re.compile(r"偏好|偏爱|喜欢|(?:记住|记下|记录|保存)的(?:颜色|色系)")
_NICKNAME = re.compile(r"称呼|称作|称为|昵称|名字|姓名|叫我|我叫|用户叫|叫做|nickname|display[_. -]?name", re.I)
_COLOR = re.compile(r"颜色|色系|色调|[红橙黄绿青蓝紫粉黑白灰棕咖金银米褐]色|colou?r", re.I)
_SHOE_SIZE = re.compile(r"鞋码|鞋号|鞋子?尺码|鞋.*\d+\s*码|shoe[_. -]?size", re.I)
_SUBJECT = {"identity.name": _NICKNAME, "preference.color": _COLOR, "preference.shoe_size": _SHOE_SIZE}
_OTHER_PERSON = re.compile(
    r"朋友|同事|家人|妈妈|母亲|爸爸|父亲|女儿|儿子|孩子|伴侣|配偶|妻子|丈夫|[他她]的|"
    r"客服(?:本人)?的(?:名字|姓名|昵称)|你(?:叫(?:什么|啥)|喜欢|偏好|偏爱)|你的(?:名字|称呼|昵称|偏好|鞋码)"
)
_PRODUCTS = (re.compile(r"衣服|衣物|服装|穿衣|clothing|apparel", re.I),
             re.compile(r"鞋|shoe|footwear", re.I))


def requested_memory_field(text: str) -> str | None:
    if len(text) > 160:
        return None
    query = re.sub(r"[\s，,。.!！?？、：:]", "", text)
    self_query = re.sub("告诉我|提醒我", "", query)
    recalls_request = re.search(r"(?:之前|此前|以前|上次|曾经)(?:明确)?(?:要求你|让你)", query)
    own_request = "我" in self_query or ("我" in query and recalls_request)
    if (not own_request or not _RECALL.search(query) or not _QUESTION.search(query)
            or _WORD.sub("", query) or _OTHER_PERSON.search(query)):
        return None
    fields = [key for key, pattern in _FIELDS.items() if pattern.search(query)]
    if len(fields) != 1:
        return None
    if fields[0] == "preference.color" and not _COLOR_PREFERENCE.search(query):
        return None
    return fields[0]


def read_personal_memory(manager, field: str, query: str) -> CustomerServiceResponse:
    started = perf_counter()
    found = set()
    manager.refresh_long_term()
    if manager.memory_enabled and manager.long_term_consent:
        # active_facts refreshes TTL and excludes corrected, deleted or unconfirmed
        # records. Exact keys also work for user edits containing just a field value.
        for fact in manager.ltm.active_facts:
            if (fact.category not in {"preference", "identity"} or fact.source not in {"user", "legacy"}
                    or _OTHER_PERSON.search(fact.content)):
                continue
            if fact.memory_key in _FIELDS and fact.memory_key != field:
                continue
            evidence = f"{fact.memory_key} {fact.content}"
            if field == "preference.color" and any(
                product.search(evidence) and not product.search(query) for product in _PRODUCTS
            ) and any(product.search(query) for product in _PRODUCTS):
                continue
            if fact.memory_key == field or _SUBJECT[field].search(evidence):
                content = filter_memory_text(fact.content)
                if content:
                    found.add(content)
    manager._observe("memory_retrieval", latency_ms=(perf_counter() - started) * 1000,
                     recalled_facts=len(found), prompt_sections=0)
    if len(found) == 1:
        reply = "你当前保存的记录是：“" + found.pop() + "”。"
        status = "verified"
    else:
        reply = ("有多条相关记录，请说明你想核对哪一条。" if found else
                 "目前没有可以确认的这项长期记忆。")
        status = "skipped"
    return CustomerServiceResponse(
        intent=IntentType.ACCOUNT, confidence=1, reply=reply,
        task_outcomes=[TaskOutcome(label="个人记忆查询", status=status, reason_code="PERSONAL_MEMORY_READ")],
    )
