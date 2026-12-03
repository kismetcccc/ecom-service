from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.agent.memory.long_term import MemoryFact
from app.agent.memory.manager import MemoryManager
from app.agent.memory.observability import memory_observability
from app.agent.memory.privacy import MemoryConsentStore
from app.agent.memory.session_service import MemorySessionService
from app.config.settings import settings
from app.multi_agent.graph import build_multi_agent_graph
from app.multi_agent.memory_read import requested_memory_field
from app.multi_agent.router import RouteDecision


NAME_QUERY = "请直接告诉我之前明确要求你记住的客服称呼。"
COLOR_QUERY = "我之前明确要求你长期记住我买衣服偏好的颜色是什么？请直接回答。"


@pytest.fixture
def manager_for(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "database_url", "sqlite:///" + (tmp_path / "db").as_posix())
    monkeypatch.setattr(settings, "multi_agent_rules_enabled", True)
    consent_db = str(tmp_path / "consent.db")
    for user in ("alice", "bob"):
        MemoryConsentStore(consent_db).set_granted(user, True)

    def create(user="alice", session="new-session", enabled=True):
        return MemoryManager(
            Mock(), "offline", user_id=user, session_id=session, memory_enabled=enabled,
            consent_db_path=consent_db, memory_dir=str(tmp_path / "memory"),
        )

    return create


def fact(content, key="identity.name", category="identity", **kwargs):
    kwargs.setdefault("source", "user")
    return MemoryFact(content, category, datetime.now(timezone.utc).isoformat(), memory_key=key, **kwargs)


def recall(manager, query=NAME_QUERY):
    router = Mock()
    graph = build_multi_agent_graph(SimpleNamespace(memory_manager=manager, raw_messages=[], router=router))
    result = graph.invoke({"user_input": query})["result"]
    router.decide.assert_not_called()
    return result


@pytest.mark.parametrize("query,field", [
    (NAME_QUERY, "identity.name"),
    ("我此前要求你以后在客服会话里使用的称呼是什么？请直接回答。", "identity.name"),
    (COLOR_QUERY, "preference.color"),
    ("你还记得我喜欢什么颜色吗？", "preference.color"),
    ("以前我穿的鞋码是多少？", "preference.shoe_size"),
    ("我叫什么名字", None),
    ("我的鞋码是多少", None),
    ("记住我的昵称是小青", None),
    ("告诉我之前客服的名字", None),
    ("我记得你叫什么名字？", None),
    ("我之前买的衣服是什么颜色？", None),
    ("上次我同事喜欢什么颜色？", None),
    ("之前我的称呼和鞋码是什么？", None),
    ("我之前的称呼是什么，顺便帮我退款", None),
])
def test_only_scoped_personal_recall_uses_durable_records(query, field):
    assert requested_memory_field(query) == field


def test_cross_session_reads_current_account_and_writes_only_session(manager_for, monkeypatch):
    writer = manager_for(session="old-session")
    writer.ltm.add_facts([fact("用户希望称呼为风铃")])
    writer.ltm.save()
    reader = manager_for()
    for method in ("update_short_term", "stage_long_term_checkpoint"):
        monkeypatch.setattr(reader, method, Mock(side_effect=AssertionError("recall must be read-only")))
    save = Mock()
    owner = SimpleNamespace(
        session_path="new-session", history_threshold=100, raw_messages=[], summary=None,
        memory_manager=reader, _execute_mode_turn=lambda query: recall(reader, query),
        _memory_save_session=lambda: save,
    )
    result = MemorySessionService(owner).execute_turn(NAME_QUERY)
    assert "风铃" in result.reply
    assert result.task_outcomes[0].status == "verified"
    save.assert_called_once()
    assert [message["role"] for message in owner.raw_messages] == ["user", "assistant"]
    event = memory_observability.snapshot("alice")["recent_events"][-1]
    assert event["event"] == "memory_retrieval"
    assert event["session_id"] == "new-session" and event["recalled_facts"] == 1
    assert event["latency_ms"] >= 0
    assert "风铃" not in recall(manager_for(user="bob")).reply
    assert "风铃" not in recall(manager_for(enabled=False)).reply
    writer.consent_store.set_granted("alice", False)
    assert "风铃" not in recall(reader).reply


def test_refreshed_reader_excludes_removed_expired_and_pending_facts(manager_for):
    writer = manager_for(session="write")
    earlier = fact("用户以前的昵称是松果")
    updated = fact("用户现在的昵称是霜露")
    expired = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    writer.ltm.add_facts([earlier])
    writer.ltm.save()
    reader = manager_for()
    assert "松果" in recall(reader).reply
    writer.ltm.add_facts([updated])
    writer.ltm.facts.extend([
        fact("昵称是到期值", key="", expires_at=expired),
        fact("昵称是已删值", key="", status="deleted"),
        fact("昵称是待确认值", key="", status="pending_confirmation"),
        fact("昵称是推测值", key="", source="model"),
        fact("用户朋友的昵称是第三人", key=""),
    ])
    writer.ltm.save()
    result = recall(reader)
    assert result.task_outcomes[0].status == "verified"
    assert "霜露" in result.reply and "松果" not in result.reply
    writer.ltm.delete_fact(updated.id, "alice")
    assert recall(reader).task_outcomes[0].status == "skipped"


def test_legacy_keys_and_product_scopes_do_not_leak_or_guess(manager_for):
    manager = manager_for()
    manager.ltm.add_facts([
        fact("买衣服喜欢薄荷绿色", key="", category="preference"),
        fact("买鞋偏好银色", key="shoes.colour", category="preference"),
        fact("青竹", key="profile.nickname"),
        fact("鞋号是38码", key="", category="preference"),
    ])
    manager.ltm.save()
    assert "青竹" in recall(manager).reply
    assert "薄荷绿色" in recall(manager, COLOR_QUERY).reply
    assert "38码" in recall(manager, "以前我的鞋码是多少？").reply
    result = recall(manager, "你还记得我喜欢什么颜色吗？")
    assert result.task_outcomes[0].status == "skipped"
    assert "绿色" not in result.reply and "银色" not in result.reply


def test_disabled_rule_keeps_original_route(manager_for, monkeypatch):
    manager = manager_for()
    monkeypatch.setattr(settings, "multi_agent_rules_enabled", False)
    owner = SimpleNamespace(router=Mock(), raw_messages=[], memory_manager=manager)
    owner.router.decide.return_value = RouteDecision("postsale", ("greeting",), 1, "test")
    build_multi_agent_graph(owner).invoke({"user_input": NAME_QUERY, "review_enabled": False})
    owner.router.decide.assert_called_once_with(NAME_QUERY, [])
