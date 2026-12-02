import json
from contextlib import ExitStack

import httpx
import pytest
from openai import OpenAI


@pytest.fixture
def rag_only_mode(monkeypatch, tmp_path):
    """Use the RAG route regardless of the operator's active Wiki publication."""
    from app.config.settings import settings
    monkeypatch.setattr(settings, "wiki_store_dir", str(tmp_path / "wiki"))
    monkeypatch.setattr(settings, "knowledge_mode", "rag")


@pytest.fixture(params=["offline", pytest.param("live", marks=pytest.mark.live_model)])
def model_client(request, monkeypatch, tmp_path):
    """Run the same contract against scripted SDK responses or the opt-in provider."""
    from app.config.openai_client import create_openai_client
    from app.config.settings import settings

    monkeypatch.setattr(settings, "database_url", "sqlite:///" + (tmp_path / "products.db").as_posix())
    with ExitStack() as clients:
        def build(*responses):
            if request.param == "live":
                return clients.enter_context(create_openai_client())

            replies = iter(responses)

            def handle(request):
                message = next(replies)
                return httpx.Response(200, json={
                    "id": "test-response", "object": "chat.completion", "created": 0,
                    "model": "fixture", "choices": [{
                        "index": 0, "message": {"role": "assistant", **message},
                        "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
                    }],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                })

            client = OpenAI(api_key="fixture", base_url="http://fixture.invalid/v1", max_retries=0,
                            http_client=httpx.Client(transport=httpx.MockTransport(handle)))
            return clients.enter_context(client)

        yield build


@pytest.fixture
def script_agent(monkeypatch, model_client):
    """Provide the SDK replies for one isolated single-agent turn."""
    def configure(reply, intent, *, tool=None, arguments=None):
        responses = []
        if tool:
            responses.append({"tool_calls": [{
                "id": "test-call", "type": "function",
                "function": {"name": tool, "arguments": json.dumps(arguments)},
            }]})
        responses.append({"content": reply})
        responses.append({"content": json.dumps({
            "intent": intent, "reply": reply, "confidence": 1.0, "requires_human": False,
        })})
        monkeypatch.setattr("app.agent.chat.create_openai_client", lambda: model_client(*responses))
    return configure
