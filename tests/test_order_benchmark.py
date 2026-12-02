import json
import sys

import httpx
import pytest

from app.scripts import benchmark_order_read as benchmark


@pytest.mark.parametrize(("options", "business_error", "failures"), [
    ([], False, []),
    (["--accepted-p95-ms", "249"], False, ["accepted_p95"]),
    (["--final-p95-ms", "1999"], False, ["final_p95"]),
    ([], True, ["business_result"]),
])
def test_cli_reports_limits_and_returns_failure(monkeypatch, capsys, options, business_error, failures):
    order_id = "ORD-20240115-001"
    replies = iter([f"{order_id}，已购买，¥42.00", order_id, f"{order_id}，¥42.00"])

    def handle(request):
        path = request.url.path
        if path == "/v1/auth/register":
            return httpx.Response(201, json={"access_token": "synthetic"})
        if path == "/v1/products":
            return httpx.Response(200, json={"products": [{"product_id": "item", "price": 42, "stock": 1}]})
        if path == "/v1/orders":
            return httpx.Response(200, json={"order": {"order_id": order_id, "total": 42}})
        if path != "/v1/chat":
            return httpx.Response(204)
        payload = json.loads(request.content)
        reply = next(replies)
        review = {"facts_only": True, "reason_code": "DETERMINISTIC_ORDER_READ", "evidence_count": 1, "model_calls": 0}
        if business_error and reply == order_id:
            reply = "无法查到订单"
        terminal = {"type": "final", "data": {
            "request_id": "test", "user_id": payload["user_id"], "session_id": payload["session_id"],
            "result": {"reply": reply, "quality_review": review},
        }}
        accepted = {"type": "accepted", "request_id": "test"}
        body = json.dumps(accepted) + "\n" + json.dumps(terminal) + "\n"
        return httpx.Response(200, content=body, headers={"content-type": "application/x-ndjson"})

    client = httpx.Client(transport=httpx.MockTransport(handle), base_url="http://benchmark.test")
    monkeypatch.setattr(benchmark.httpx, "Client", lambda **kwargs: client)
    ticks = iter([0.0, 0.25, 2.0] * 3)
    monkeypatch.setattr(benchmark, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(sys, "argv", ["benchmark", "--base-url", "http://benchmark.test", "--rounds", "1", *options])
    assert benchmark.main() == (1 if failures else 0)
    report = json.loads(capsys.readouterr().out)
    assert report["regression_passed"] == (not failures)
    repeat = report["scenarios"]["repeat_id"]
    assert repeat["failures"] == failures
    assert repeat["passed"] == (0 if business_error else 1)
    assert repeat["accepted_ms"]["p95"] == 250
    assert repeat["final_ms"]["p95"] == 2000
    if business_error:
        assert report["scenarios"]["explicit_lookup"]["regression_passed"] is True
