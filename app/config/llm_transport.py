"""聊天模型的并发与速率控制。"""

import logging
import json
import threading
import time
from collections import deque
from uuid import uuid4

import httpx

from app.config.settings import settings
from app.chat_progress import record_model_send
from app.database import postgres
from app.server.middleware import request_id_var

logger = logging.getLogger(__name__)


class ModelGate:
    """跨会话共享配额。拒绝而不长时间排队，防止浏览器超时后继续积压。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.starts = deque()
        self.cooldown_until = 0.0

    def enter(self):
        with self.lock:
            now = time.monotonic()
            while self.starts and self.starts[0] <= now - 60:
                self.starts.popleft()
            if (now < self.cooldown_until or self.active >= settings.llm_max_inflight
                    or len(self.starts) >= settings.llm_requests_per_minute):
                return False
            self.active += 1
            self.starts.append(now)
            return True

    def leave(self):
        with self.lock:
            self.active -= 1

    def cool_down(self):
        with self.lock:
            self.cooldown_until = max(self.cooldown_until, time.monotonic()
                                      + settings.llm_rate_limit_cooldown_seconds)


class PostgresModelGate:
    """Reserve provider capacity in short transactions shared by containers."""

    def __init__(self):
        self.call = threading.local()

    def enter(self):
        token = uuid4().hex
        try:
            with postgres.connect() as connection:
                postgres.lock(connection, "model:quota")
                connection.execute(
                    "DELETE FROM model_calls WHERE started_at <= CURRENT_TIMESTAMP - interval '1 minute' "
                    "AND (NOT active OR lease_until <= CURRENT_TIMESTAMP)"
                )
                cooling = connection.execute(
                    "SELECT 1 FROM model_cooldown WHERE until > CURRENT_TIMESTAMP"
                ).fetchone()
                active, starts = connection.execute(
                    "SELECT COUNT(*) FILTER (WHERE active AND lease_until > CURRENT_TIMESTAMP), "
                    "COUNT(*) FILTER (WHERE started_at > CURRENT_TIMESTAMP - interval '1 minute') FROM model_calls"
                ).fetchone()
                if cooling or active >= settings.llm_max_inflight or starts >= settings.llm_requests_per_minute:
                    return False
                connection.execute(
                    "INSERT INTO model_calls (call_id, lease_until) "
                    "VALUES (?, CURRENT_TIMESTAMP + ? * interval '1 second')",
                    (token, max(120, settings.llm_timeout_seconds * 3)),
                )
        except Exception:
            logger.warning("shared model quota unavailable")
            return False
        self.call.token = token
        return True

    def leave(self):
        try:
            with postgres.connect() as connection:
                connection.execute("UPDATE model_calls SET active=false WHERE call_id=?", (self.call.token,))
        except Exception:
            logger.warning("shared model slot will expire")

    def cool_down(self):
        try:
            with postgres.connect() as connection:
                postgres.lock(connection, "model:quota")
                connection.execute(
                    "INSERT INTO model_cooldown VALUES (true, CURRENT_TIMESTAMP + ? * interval '1 second') "
                    "ON CONFLICT (singleton) DO UPDATE SET until=GREATEST(model_cooldown.until, excluded.until)",
                    (settings.llm_rate_limit_cooldown_seconds,),
                )
        except Exception:
            logger.warning("shared model cooldown update failed")


_local_model_gate = ModelGate()
_postgres_model_gate = PostgresModelGate()


class GuardedModelClient(httpx.Client):
    """在 HTTP 层覆盖路由、专家、摘要和记忆调用，包括 SDK 的 parse 路径。"""

    def __init__(self, *args, gate=None, **kwargs):
        super().__init__(*args, **kwargs)
        if gate is None:
            gate = _postgres_model_gate if postgres.enabled() else _local_model_gate
        self.gate = gate

    def send(self, request, **kwargs):
        # Central policy also covers SDK parse calls and every specialist/reviewer.
        # Flash defaults to thinking too; disable it across online stages, including
        # review/repair, rather than only changing the specialist's request.
        if (request.url.host in {"dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com", "dashscope-us.aliyuncs.com"}
                and request.url.path.endswith("/chat/completions")):
            try:
                payload = json.loads(request.content)
            except (ValueError, httpx.RequestNotRead):
                payload = None
            rewrite = False
            if isinstance(payload, dict) and payload.get("model") == "qwen3.8-flash":
                payload["enable_thinking"] = False
                payload.pop("thinking_budget", None)
                rewrite = True
            elif isinstance(payload, dict) and payload.get("model") == "qwen3.8-2.4t-a95b":
                payload["enable_thinking"] = True
                configured = settings.llm_required_thinking_budget
                explicit = payload.get("thinking_budget")
                payload["thinking_budget"] = min(explicit, configured) if type(explicit) is int and explicit > 0 else configured
                rewrite = True
            if rewrite:
                headers = request.headers.copy()
                headers.pop("content-length", None)
                request = httpx.Request(request.method, request.url, headers=headers,
                                        content=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                        extensions=request.extensions)
        if not self.gate.enter():
            return httpx.Response(429, request=request, json={"error": {
                "message": "模型服务繁忙，请稍后重试", "type": "local_rate_limit"}})
        started = time.monotonic()
        status = "error"
        try:
            record_model_send()
            response = super().send(request, **kwargs)
            status = response.status_code
            # 非流式聊天需读完正文才释放并发名额，不能只保护响应头阶段。
            response.read()
            response.close()
            if status == 429:
                self.gate.cool_down()
            return response
        finally:
            self.gate.leave()
            logger.warning("llm_request request_id=%s status=%s elapsed_ms=%d", request_id_var.get(), status,
                           (time.monotonic() - started) * 1000)

