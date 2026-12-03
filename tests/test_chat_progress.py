import asyncio
import json
import threading

import pytest
from fastapi.testclient import TestClient

from app.chat_progress import stage_listener
from app.schemas.response import CustomerServiceResponse, IntentType
from app.server import api
from app.server.middleware import ConcurrencyLimitMiddleware
from app.server.pool import AgentPool, AgentPoolFull


PAYLOAD = {"user_id": "alice", "session_id": "main", "message": "hello"}
STREAM = {"Accept": "application/x-ndjson"}


def reply():
    return CustomerServiceResponse(intent=IntentType.GREETING, confidence=1, reply="已保存")


def test_stream_validates_before_accepting_and_preserves_json(monkeypatch):
    calls = []

    async def run(*args):
        calls.append(args)
        listener = stage_listener.get()
        if listener:
            for stage in ("business", "private tool output", "business", "save"):
                await asyncio.to_thread(listener, stage)
        return reply()

    monkeypatch.setattr(api.pool, "chat", run)
    with TestClient(api.app) as client:
        assert client.post("/v1/chat", json=PAYLOAD, headers=STREAM).status_code == 401
        monkeypatch.setitem(api.app.dependency_overrides, api.require_authenticated_user, lambda: "alice")
        assert client.post("/v1/chat", json={**PAYLOAD, "user_id": "bob"}, headers=STREAM).status_code == 403
        invalid = client.post("/v1/chat", json={**PAYLOAD, "session_id": "bad id"}, headers=STREAM)
        assert invalid.status_code == 422 and invalid.headers["content-type"].startswith("application/json")
        assert not calls
        normal = client.post("/v1/chat", json=PAYLOAD)
        assert normal.json()["result"]["reply"] == "已保存"
        streamed = client.post("/v1/chat", json=PAYLOAD, headers=STREAM)
    assert len(calls) == 2
    assert streamed.headers["content-type"].startswith("application/x-ndjson")
    accepted, business, save, final = map(json.loads, streamed.iter_lines())
    assert accepted == {"type": "accepted", "mode": "multi" if api.settings.multi_agent_enabled else "single",
                        "request_id": streamed.headers["x-request-id"]}
    assert business == {"type": "status", "stage": "business"}
    assert save == {"type": "status", "stage": "save"}
    assert final["type"] == "final" and final["data"]["request_id"] == accepted["request_id"]
    assert final["data"]["result"] == normal.json()["result"]


def test_stream_failure_emits_one_terminal_error(monkeypatch):
    async def full(*args):
        raise AgentPoolFull("会话已满")

    monkeypatch.setattr(api.pool, "chat", full)
    monkeypatch.setitem(api.app.dependency_overrides, api.require_authenticated_user, lambda: "alice")
    with TestClient(api.app) as client:
        response = client.post("/v1/chat", json=PAYLOAD, headers=STREAM)
        assert client.post("/v1/chat", json=PAYLOAD).status_code == 503
    accepted, error = map(json.loads, response.iter_lines())
    assert accepted["type"] == "accepted"
    assert error == {"type": "error", "status": 503, "detail": "会话已满", "request_id": accepted["request_id"]}


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
def test_disconnect_keeps_chat_lock_and_admission_slot_until_turn_finishes(monkeypatch, tmp_path, spec):
    async def scenario():
        done_work = threading.Event()
        seen_stage = asyncio.Event()
        disconnected = asyncio.Event()
        calls = []

        class SlowAgent:
            def chat(self, message):
                calls.append(message)
                stage_listener.get()("business")
                assert done_work.wait(4)
                return reply()

        pool = AgentPool(tmp_path, agent_factory=lambda *args: SlowAgent())
        monkeypatch.setattr(api, "pool", pool)
        payload = api.ChatRequest(**PAYLOAD)
        scope = {"type": "http", "path": "/v1/chat", "method": "POST", "asgi": {"spec_version": spec}}

        async def endpoint(scope, receive, send):
            response = await api.chat(payload, "alice", "application/x-ndjson")
            await response(scope, receive, send)

        async def receive():
            await seen_stage.wait()
            disconnected.set()
            return {"type": "http.disconnect"}

        async def send(message):
            if b'"stage":"business"' in message.get("body", b""):
                seen_stage.set()
                if spec == "2.4":
                    disconnected.set()
                    raise OSError("peer gone")

        app = ConcurrencyLimitMiddleware(endpoint, 1, 0.01)
        first = asyncio.create_task(app(scope, receive, send))
        try:
            await asyncio.wait_for(disconnected.wait(), 2)
            second = []

            async def collect(message):
                second.append(message)

            await app(scope, receive, collect)
            assert second[0]["status"] == 503
            assert (await pool._get_user_lock("alice")).locked()
            assert calls == ["hello"]
        finally:
            done_work.set()
            await asyncio.wait_for(first, 3)
        assert app.in_flight == 0
        assert not (await pool._get_user_lock("alice")).locked()

    asyncio.run(scenario())
