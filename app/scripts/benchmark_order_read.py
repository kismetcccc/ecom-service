"""Benchmark order chat on a disposable HTTP deployment. Creates one test user and simulated order."""

import argparse
import json
from collections import defaultdict
from contextlib import nullcontext
from decimal import Decimal
from math import ceil, isfinite
from secrets import token_urlsafe
from time import perf_counter
from uuid import uuid4

import httpx

from app.scripts.order_benchmark_stack import isolated_order_stack

DEFAULT_ACCEPTED_P95_MS = 250
DEFAULT_FINAL_P95_MS = 2000


def measure(client, payload, expected, *, exact=False):
    started = perf_counter()
    first_ms = None
    final_ms = None
    request_id = None
    valid = False
    evidence = review_calls = 0
    with client.stream("POST", "/v1/chat", headers={"Accept": "application/x-ndjson"}, json=payload) as response:
        response.raise_for_status()
        if response.headers.get("content-type", "").split(";")[0] != "application/x-ndjson":
            raise ValueError("Expected an NDJSON response")
        for line in response.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            elapsed_ms = (perf_counter() - started) * 1000
            if first_ms is None:
                if event["type"] != "accepted" or not event.get("request_id"):
                    raise ValueError("Missing initial accepted event")
                first_ms = elapsed_ms
                request_id = event["request_id"]
            elif event["type"] == "final":
                final_ms = elapsed_ms
                data = event["data"]
                result = data["result"]
                review = result.get("quality_review") or {}
                evidence = review.get("evidence_count", 0)
                review_calls = review.get("model_calls", 0)
                valid = (data["request_id"] == request_id and data["session_id"] == payload["session_id"]
                         and data["user_id"] == payload["user_id"] and review.get("facts_only") is True
                         and review.get("reason_code") == "DETERMINISTIC_ORDER_READ"
                         and evidence == 1 and review_calls == 0
                         and all(fragment in result["reply"] for fragment in expected)
                         and (not exact or result["reply"] == expected[0]))
                break
            elif event["type"] == "error":
                final_ms = elapsed_ms
                break
    if first_ms is None or final_ms is None:
        raise ValueError("Incomplete chat stream")
    return first_ms, final_ms, valid, evidence, review_calls


def percentiles(values):
    ordered = sorted(values)
    return {name: ordered[ceil(len(values) * p) - 1]
            for name, p in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99))}


def run(client, rounds, accepted_p95_ms=DEFAULT_ACCEPTED_P95_MS, final_p95_ms=DEFAULT_FINAL_P95_MS):
    user = "bench-" + uuid4().hex[:16]
    registered = client.post("/v1/auth/register", json={"user_id": user, "password": token_urlsafe(24)})
    client.headers["Authorization"] = "Bearer " + registered.raise_for_status().json()["access_token"]
    products = client.get("/v1/products").raise_for_status().json()["products"]
    product = next((p for p in products if p["stock"] > 0), None)
    if product is None:
        raise RuntimeError("Test catalog needs at least one available product")
    order = client.post("/v1/orders", json={
        "product_id": product["product_id"], "expected_price": product["price"],
        "quantity": 1, "idempotency_key": uuid4().hex,
    }).raise_for_status().json()["order"]
    order_id = order["order_id"]
    samples = defaultdict(list)
    try:
        amount = "¥" + format(Decimal(str(order["total"])), ".2f")
        turns = [
            ("explicit_lookup", f"请查订单 {order_id}，告诉我订单状态和金额。", (order_id, "已购买", amount)),
            ("repeat_id", "请告诉我上一轮我问过的完整订单号是什么？直接回答这个编号。", (order_id,)),
            ("fresh_amount", "那这笔订单现在的总金额呢？", (order_id, amount)),
        ]
        for iteration in range(rounds):
            session_id = f"order-{iteration}"
            for name, text, expected in turns:
                payload = {"user_id": user, "session_id": session_id, "message": text}
                samples[name].append(measure(client, payload, expected, exact=name == "repeat_id"))
            client.delete(f"/v1/sessions/{user}/{session_id}").raise_for_status()
    finally:
        client.post(f"/v1/orders/{order_id}/cancel").raise_for_status()
    report = {"test_user": user, "p95_limits_ms": {"accepted": accepted_p95_ms, "final": final_p95_ms},
              "scenarios": {}}
    for name, rows in samples.items():
        accepted = percentiles([r[0] for r in rows])
        final = percentiles([r[1] for r in rows])
        passed = sum(r[2] for r in rows)
        failures = []
        if passed != len(rows):
            failures.append("business_result")
        if accepted["p95"] > accepted_p95_ms:
            failures.append("accepted_p95")
        if final["p95"] > final_p95_ms:
            failures.append("final_p95")
        report["scenarios"][name] = {
            "turns": len(rows), "passed": passed,
            "accepted_ms": {key: round(ms, 2) for key, ms in accepted.items()},
            "final_ms": {key: round(ms, 2) for key, ms in final.items()},
            "verified_tool_results": sum(r[3] for r in rows),
            "review_model_calls": sum(r[4] for r in rows),
            "regression_passed": not failures, "failures": failures,
        }
    report["regression_passed"] = all(scenario["regression_passed"] for scenario in report["scenarios"].values())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report["regression_passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--base-url", help="Disposable deployment containing a simulated product catalog")
    target.add_argument("--isolated-docker", action="store_true",
                        help="Start a temporary Docker stack with local images, synthetic data and a model probe")
    parser.add_argument("--rounds", type=int, default=30, help="New sessions to exercise; three requests per session")
    parser.add_argument("--accepted-p95-ms", type=float, default=DEFAULT_ACCEPTED_P95_MS,
                        help="Maximum accepted-event P95 for each scenario in milliseconds (default: %(default)s)")
    parser.add_argument("--final-p95-ms", type=float, default=DEFAULT_FINAL_P95_MS,
                        help="Maximum terminal-event P95 for each scenario in milliseconds (default: %(default)s)")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if any(not isfinite(limit) or limit <= 0 for limit in (args.accepted_p95_ms, args.final_p95_ms)):
        parser.error("P95 limits must be positive and finite")
    stack = isolated_order_stack() if args.isolated_docker else nullcontext(args.base_url.rstrip("/"))
    with stack as url, httpx.Client(base_url=url, trust_env=False, timeout=120) as client:
        return 0 if run(client, args.rounds, args.accepted_p95_ms, args.final_p95_ms) else 1


if __name__ == "__main__":
    raise SystemExit(main())
