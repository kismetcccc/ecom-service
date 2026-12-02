"""HTTP and PostgreSQL probes for the disposable evaluation stack."""

import ast
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx
from dotenv import dotenv_values

from app.evaluation.statistics import percentile, rate


PROVIDER_KEYS = (
    "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_TRUST_ENV", "MODEL_NAME",
    "EMBEDDING_API_KEY", "EMBEDDING_BASE_URL", "EMBEDDING_MODEL", "EMBEDDING_BATCH_SIZE",
    "MEMORY_EXTRACTION_MODEL", "MULTI_AGENT_REVIEW_MODEL", "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_INFLIGHT", "LLM_REQUESTS_PER_MINUTE", "STM_EXTRACTION_BUDGET_SECONDS",
    "RESPONSE_METADATA_TIMEOUT_SECONDS",
)


def provider_config(source: Path, destination: Path) -> dict:
    configured = dotenv_values(source, interpolate=False)
    selected = {key: configured[key] for key in PROVIDER_KEYS if configured.get(key)}
    if not selected.get("OPENAI_API_KEY"):
        raise ValueError("Configure OPENAI_API_KEY in the provider env file")
    if any("\n" in value or "\r" in value for value in selected.values()):
        raise ValueError("Provider configuration values must be single-line")
    destination.write_text("".join(f"{key}={value}\n" for key, value in selected.items()), encoding="utf-8")
    return {
        "model": selected.get("MODEL_NAME", "gpt-4o-mini"),
        "review_model": selected.get("MULTI_AGENT_REVIEW_MODEL") or selected.get("MODEL_NAME", "gpt-4o-mini"),
        "memory_model": selected.get("MEMORY_EXTRACTION_MODEL") or selected.get("MODEL_NAME", "gpt-4o-mini"),
        "embedding_model": selected.get("EMBEDDING_MODEL", "text-embedding-3-small"),
        "requests_per_minute": int(selected.get("LLM_REQUESTS_PER_MINUTE", "20")),
    }


class ProbeFailure(Exception):
    """A safe reportable reason containing no provider response or credentials."""


@dataclass
class Account:
    user_id: str
    token: str

    @property
    def headers(self):
        return {"Authorization": "Bearer " + self.token}

    def session(self, name):
        return f"/v1/sessions/{self.user_id}/{name}"


class Probes:
    def __init__(self, client: httpx.Client, compose: Callable):
        self.client = client
        self.compose = compose

    def request(self, method, path, account=None, *, status=200, body=None):
        response = self.client.request(method, path, headers=account.headers if account else None, json=body)
        if response.status_code != status:
            raise ProbeFailure(f"{method} {path.split('?')[0]} expected {status}, received {response.status_code}")
        if response.headers.get("content-type", "").startswith("application/json"):
            return response.json()
        return response.text

    def register(self):
        user_id = "live-eval-" + uuid4().hex[:16]
        body = {"user_id": user_id, "password": uuid4().hex}
        result = self.request("POST", "/v1/auth/register", status=201, body=body)
        return Account(user_id, result["access_token"]), body

    def chat(self, account, session, prompt):
        headers = {**account.headers, "Accept": "application/x-ndjson"}
        started = perf_counter()
        phases = []
        accepted = final = request_id = None
        payload = {"user_id": account.user_id, "session_id": session, "message": prompt}
        with self.client.stream("POST", "/v1/chat", headers=headers, json=payload) as response:
            if response.status_code != 200 or not response.headers.get("content-type", "").startswith("application/x-ndjson"):
                raise ProbeFailure(f"chat stream HTTP {response.status_code}")
            for line in response.iter_lines():
                if not line:
                    continue
                event = json.loads(line)
                elapsed = round((perf_counter() - started) * 1000, 2)
                kind = event["type"]
                if final is not None:
                    raise ProbeFailure("chat event after final")
                if kind == "accepted" and accepted is None:
                    accepted = elapsed
                    request_id = event["request_id"]
                elif kind == "status" and accepted is not None:
                    if event.keys() != {"type", "stage"}:
                        raise ProbeFailure("chat status contains extra payload")
                    phases.append(event["stage"])
                elif kind == "final" and accepted is not None:
                    data = event["data"]
                    if (data["request_id"], data["user_id"], data["session_id"]) != (
                        request_id, account.user_id, session
                    ):
                        raise ProbeFailure("chat response correlation failed")
                    final = elapsed
                    result = data["result"]
                elif kind == "error":
                    raise ProbeFailure(f"chat in-band status {event.get('status')}")
                else:
                    raise ProbeFailure("invalid chat event sequence")
        if final is None:
            raise ProbeFailure("chat response lacks final event")
        return result, {"request_id": request_id, "accepted_ms": accepted, "final_ms": final, "stages": phases}

    def checkpoint(self, account):
        if not re.fullmatch(r"live-eval-[a-f0-9]{16}", account.user_id):
            raise ValueError("Unexpected evaluation account")
        # These identifiers are generated by the runner. Select metadata only.
        query = f"""
            SELECT json_build_object('id', c.checkpoint_id, 'status', c.status, 'attempts', c.attempts,
                'scrubbed', c.encrypted_payload IS NULL,
                'outbox_ms', (SELECT EXTRACT(EPOCH FROM (o.published_at-o.created_at))*1000
                    FROM runtime.outbox_events o WHERE o.checkpoint_id=c.checkpoint_id AND o.routing_key='run'),
                'persisted_ms', CASE WHEN c.status='completed' AND s.updated_at >= c.created_at
                    THEN EXTRACT(EPOCH FROM (s.updated_at-c.created_at))*1000 END)
            FROM runtime.memory_checkpoints c
            LEFT JOIN memory.memory_states s ON s.user_id=c.user_id
            WHERE c.user_id='{account.user_id}' ORDER BY c.created_at DESC LIMIT 1
        """
        row = self.sql(query)
        return json.loads(row) if row else None

    def sql(self, query):
        return self.compose("exec", "-T", "postgres", "psql", "-U", "ecom", "-d", "ecom",
                            "-XAt", "-v", "ON_ERROR_STOP=1", "-c", query, capture=True).strip()

    def search_knowledge(self, query):
        # Emit only status, ranked source IDs and observed MCP round-trip time.
        command = """
import json, sys, time
from app.config.settings import settings
from app.mcp_client import MCPClient
client = MCPClient(settings.mcp_server_url)
try:
    client.connect()
    started = time.perf_counter()
    data = json.loads(client.call_tool("search_knowledge", {"query": sys.argv[1], "top_k": 3}))
    print("evaluation_search=" + json.dumps({
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        "success": data.get("success", False), "error_code": data.get("error_code"),
        "sources": [row["chunk_id"] for row in data.get("results", [])],
    }))
finally:
    client.close()
"""
        output = self.compose("exec", "-T", "app", "python", "-c", command, query, capture=True)
        line = next(line for line in output.splitlines() if line.startswith("evaluation_search="))
        return json.loads(line.split("=", 1)[1])


def timing_summary(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return {
        "samples": len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values, default=None),
    }


def summarize(cases):
    summaries = {}
    for module in sorted({case["module"] for case in cases}):
        selected = [case for case in cases if case["module"] == module]
        metrics = {}
        for group in ("turns", "short_term", "long_term", "retrieval"):
            rows = [row for case in selected for row in case.get(group, [])]
            fields = (
                ("accepted_ms", "final_ms", "server_ms", "model_calls") if group == "turns"
                else ("elapsed_ms", "recalled_facts") if group == "retrieval"
                else ("elapsed_ms", "prompt_tokens", "completion_tokens", "attempts", "facts_created")
                + (("outbox_ms", "persisted_ms", "visible_after_final_ms", "extraction_attempts")
                   if group == "long_term" else ())
            )
            if rows:
                metrics[group] = {field: timing_summary(rows, field) for field in fields}
        summaries[module] = {
            "pass_rate": rate(sum(case["passed"] for case in selected), len(selected)),
            **metrics,
        }
    return summaries


def attach_logs(cases, app_logs, worker_logs):
    turn_pattern = re.compile(r"chat_turn request_id=(\S+) outcome=(\S+) elapsed_ms=([\d.]+) model_calls=(\d+) stages_ms=(\{.*\})")
    worker_pattern = re.compile(
        r"memory_checkpoint completed id=([0-9a-f]+) elapsed_ms=([\d.]+) prompt_tokens=(\d+|None) "
        r"completion_tokens=(\d+|None) extraction_attempts=(\d+|None) facts_created=(\d+)"
    )
    turns = {match[1]: match for match in turn_pattern.finditer(app_logs)}
    jobs = {match[1]: match for match in worker_pattern.finditer(worker_logs)}
    for case in cases:
        for row in case.get("turns", []):
            if item := turns.get(row["request_id"]):
                row.update(server_ms=float(item[3]), model_calls=int(item[4]), stages_ms=ast.literal_eval(item[5]))
        for row in case.get("long_term", []):
            if item := jobs.get(row["id"]):
                row.update(elapsed_ms=float(item[2]), facts_created=int(item[6]))
                for key, value in zip(("prompt_tokens", "completion_tokens", "extraction_attempts"), item.groups()[2:5]):
                    row[key] = None if value == "None" else int(value)
