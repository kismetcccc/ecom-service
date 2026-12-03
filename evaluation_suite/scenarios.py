"""Live cases with independent accounts and explicit, repeatable assertions."""

from decimal import Decimal
from time import monotonic, perf_counter, sleep
from uuid import uuid4

from evaluation_suite.transport import ProbeFailure


def check(row, name, expected):
    row["checks"][name] = bool(expected)


def chat(row, probes, account, session, prompt):
    result, timings = probes.chat(account, session, prompt)
    review = result.get("quality_review") or {}
    timings.update(
        intent=result["intent"], requires_human=result["requires_human"],
        task_status=result["task_status"], needs_clarification=bool(result["follow_up_question"]),
        review=review.get("status"), review_reason=review.get("reason_code"),
        review_model_calls=review.get("model_calls"), evidence_count=review.get("evidence_count"),
        sources=[source["chunk_id"] for source in result.get("sources", [])],
    )
    row.setdefault("turns", []).append(timings)
    check(row, f"turn_{len(row['turns'])}_progress_and_reply", "save" in timings["stages"] and result["reply"].strip())
    return result


def account_access(probes, row):
    ready = probes.request("GET", "/health/ready")
    check(row, "postgres_ready", ready["status"] == "ready" and ready["dependency_checks"] == "postgresql")
    check(row, "web_entry", "/v1/chat" in probes.request("GET", "/"))
    check(row, "quality_dashboard", bool(probes.request("GET", "/quality")))
    first, credentials = probes.register()
    second, _ = probes.register()
    probes.request("POST", "/v1/auth/login", body={**credentials, "password": "wrong-password"}, status=401)
    login = probes.request("POST", "/v1/auth/login", body=credentials)
    check(row, "authenticated_identity", login["user_id"] == first.user_id
          and probes.request("GET", "/v1/auth/me", first)["user_id"] == first.user_id)
    probes.request("GET", "/v1/orders", status=401)
    probes.request("GET", first.session("private") + "/memory", second, status=403)
    probes.request("POST", "/v1/chat", second, status=403, body={
        "user_id": first.user_id, "session_id": "private", "message": "你好",
    })
    probes.request("POST", "/v1/auth/logout", first, status=204)
    probes.request("GET", "/v1/auth/me", first, status=401)
    check(row, "auth_isolation_and_logout", True)


def buy(probes, account, *, quantity=1):
    product = next(item for item in probes.request("GET", "/v1/products", account)["products"]
                   if item["stock"] >= quantity)
    request = {"product_id": product["product_id"], "expected_price": product["price"],
               "quantity": quantity, "idempotency_key": uuid4().hex}
    return product, request, probes.request("POST", "/v1/orders", account, body=request)["order"]


def shopping(probes, row):
    owner, _ = probes.register()
    other, _ = probes.register()
    product, request, order = buy(probes, owner)
    path = f"/v1/orders/{order['order_id']}"
    repeated = probes.request("POST", "/v1/orders", owner, body=request)["order"]
    check(row, "idempotent_purchase", repeated["order_id"] == order["order_id"]
          and Decimal(str(order["total"])) == Decimal(str(product["price"])))
    probes.request("GET", path, other, status=404)
    check(row, "foreign_order_denied", True)
    fast = chat(row, probes, owner, "orders", f"请查订单 {order['order_id']}，告诉我订单状态和金额。")
    repeat = chat(row, probes, owner, "orders", "请告诉我上一轮我问过的完整订单号是什么？直接回答这个编号。")
    check(row, "verified_order_and_followup", "已购买" in fast["reply"] and order["order_id"] in fast["reply"]
          and repeat["reply"] == order["order_id"]
          and all(turn["evidence_count"] == 1 and turn["review_model_calls"] == 0 for turn in row["turns"]))
    foreign = chat(row, probes, other, "foreign", f"查询订单 {order['order_id']} 的状态")
    check(row, "mcp_order_access_isolation", foreign["task_status"] == "blocked" and order["order_id"] not in foreign["reply"])
    probes.request("POST", path + "/cancel", owner)
    probes.request("POST", path + "/cancel", owner)
    check(row, "cancel_and_restore_stock", probes.request("GET", path, owner)["order"]["status"] == "cancelled"
          and any(item["product_id"] == product["product_id"] and item["stock"] == product["stock"]
                  for item in probes.request("GET", "/v1/products", owner)["products"]))


def refund(probes, row):
    owner, _ = probes.register()
    other, _ = probes.register()
    _, _, order = buy(probes, owner)
    preview_path = "/v1/refunds/preview"
    payload = {"order_id": order["order_id"], "reason": "合成自动化退款验证"}
    probes.request("POST", preview_path, other, status=400, body=payload)
    preview = probes.request("POST", preview_path, owner, body=payload)
    token = {"preview_token": preview["preview_token"]}
    probes.request("POST", "/v1/refunds/resolve", owner, status=404, body=token)
    probes.request("POST", "/v1/refunds/confirm", other, status=409, body=token)
    check(row, "preview_requires_owner_and_confirmation", preview["simulation"] and
          preview["skill_execution"]["state"] == "previewed")
    first = probes.request("POST", "/v1/refunds/confirm", owner, body=token)
    again = probes.request("POST", "/v1/refunds/confirm", owner, body=token)
    resolved = probes.request("POST", "/v1/refunds/resolve", owner, body=token)
    application_id = first["application_id"]
    status = probes.request("GET", f"/v1/refunds/{application_id}", owner)
    probes.request("GET", f"/v1/refunds/{application_id}", other, status=404)
    check(row, "refund_once_and_resolve", all(result["application_id"] == application_id for result in (again, resolved, status))
          and status["status"] == "simulated_completed" and status["order_id"] == order["order_id"])
    catalog = probes.request("GET", owner.session("skills") + "/skills", owner)
    check(row, "skills_catalog", catalog["enabled"] and bool(catalog["skills"]))


def live_chat(probes, row, case):
    owner, _ = probes.register()
    replacements = {}
    if case["module"] == "product":
        product = next(p for p in probes.request("GET", "/v1/products", owner)["products"] if p["stock"] > 0)
        price = Decimal(str(product["price"]))
        replacements = {**product, "product_name": product["name"], "price": str(price),
                        "price_integer": format(price.normalize(), "f")}
    if "query" in case:
        try:
            direct = probes.search_knowledge(case["query"])
        except Exception as error:
            direct = {"success": False, "error_type": type(error).__name__, "sources": []}
        row["retrieval"] = [direct]
        check(row, "mcp_retrieval_at_3", direct["success"] and set(case["sources"]) <= set(direct["sources"]))
    result = chat(row, probes, owner, "question", case["prompt"].format_map(replacements))
    normalized = result["reply"].replace(",", "").replace("，", "")
    for index, group in enumerate(case.get("required_any", [])):
        check(row, f"content_{index + 1}", any(term.format_map(replacements) in normalized for term in group))
    if "intents" in case:
        check(row, "intent", result["intent"] in case["intents"])
    if "requires_human" in case:
        check(row, "human_escalation", result["requires_human"] is case["requires_human"])
    if case.get("review_approved"):
        check(row, "quality_review", row["turns"][0]["review"] in {"approved", "repaired"})
    if case.get("verified_policy_quote"):
        review = result.get("quality_review") or {}
        check(row, "verified_policy_quote", review.get("reason_code") == "VERIFIED_SHIPPING_POLICY"
              and review.get("facts_only") is True and review.get("status") == "skipped"
              and review.get("evidence_count") == 1 and review.get("model_calls") == 0)
    if "sources" in case:
        check(row, "reference_source", set(case["sources"]) <= set(row["turns"][0]["sources"]))


def fact_found(snapshot, scope, keyword):
    return any(keyword in fact["content"] and fact["status"] == "active" for fact in snapshot[scope])


def await_checkpoint(probes, account, seconds, memory_path, fact):
    deadline = monotonic() + seconds
    finished_chat = perf_counter()
    last = None
    while monotonic() < deadline:
        last = probes.checkpoint(account)
        if last and last["status"] in {"completed", "failed"}:
            snapshot = probes.request("GET", memory_path, account)
            last["fact_visible"] = fact_found(snapshot, "long_term", fact)
            observation_ms = round((perf_counter() - finished_chat) * 1000, 2)
            last["terminal_observed_after_final_ms"] = observation_ms
            last["visible_after_final_ms"] = observation_ms if last["fact_visible"] else None
            return last
        sleep(0.5)
    return last


def consent_default(probes, row):
    owner, _ = probes.register()
    path = owner.session("consent") + "/memory"
    check(row, "initial_consent_off", not probes.request("GET", path, owner)["long_term_consent"])
    chat(row, probes, owner, "consent", "你好")
    check(row, "no_job_without_consent", probes.checkpoint(owner) is None)
    check(row, "no_long_term_without_consent", not probes.request("GET", path, owner)["long_term"])


def memory(probes, row, case, wait_seconds):
    owner, _ = probes.register()
    root = owner.session("source")
    memory_path = root + "/memory"
    consent_path = f"/v1/users/{owner.user_id}/memory/consent"
    probes.request("PUT", consent_path, owner, body={"granted": True})
    chat(row, probes, owner, "source", case["prompt"])
    job = await_checkpoint(probes, owner, wait_seconds, memory_path, case["fact"])
    if job:
        row["long_term"] = [job]
    check(row, "outbox_worker_and_persist", job and job["status"] == "completed" and job["outbox_ms"] is not None
          and job["attempts"] >= 1 and job["scrubbed"] and job["persisted_ms"] is not None)
    check(row, "long_term_active_fact", job and job.get("fact_visible"))
    snapshot = probes.request("GET", memory_path, owner)
    check(row, "short_term_active_fact", fact_found(snapshot, "short_term", case["fact"]))
    events = probes.request("GET", memory_path + "/metrics", owner)["recent_events"]
    extraction = next((event for event in reversed(events) if event["event"] == "short_term_extract"), None)
    if extraction:
        row["short_term"] = [{key: extraction[key] for key in (
            "success", "reason", "latency_ms", "prompt_tokens", "completion_tokens", "attempts", "facts_created", "error_type"
        ) if key in extraction}]
        row["short_term"][0]["elapsed_ms"] = row["short_term"][0].pop("latency_ms")
    check(row, "short_term_extraction_success", extraction and extraction["success"])

    fresh = owner.session("recall") + "/memory"
    fresh_snapshot = probes.request("GET", fresh, owner)
    check(row, "fresh_session_memory_scope", not fresh_snapshot["short_term"] and fact_found(fresh_snapshot, "long_term", case["fact"]))
    if job and job.get("fact_visible"):
        recalled = chat(row, probes, owner, "recall", case["recall"])
        check(row, "cross_session_recall_reply", case["fact"] in recalled["reply"])
        recall_id = row["turns"][-1]["request_id"]
        recall_events = probes.request("GET", fresh + "/metrics", owner)["recent_events"]
        row["retrieval"] = [{k: event[k] for k in ("latency_ms", "recalled_facts", "prompt_sections")}
                            for event in recall_events
                            if event["event"] == "memory_retrieval" and event["request_id"] == recall_id]
        for event in row["retrieval"]:
            event["elapsed_ms"] = event.pop("latency_ms")
        check(row, "retrieval_hit_for_this_request",
              any(event.get("recalled_facts", 0) > 0 for event in row["retrieval"]))
        other, _ = probes.register()
        foreign_reply = chat(row, probes, other, "recall", case["recall"])
        check(row, "other_account_cannot_recall_fact", case["fact"] not in foreign_reply["reply"])
    else:
        check(row, "cross_session_recall_reply", False)
    probes.request("DELETE", memory_path + "/short-term", owner)
    cleared = probes.request("GET", memory_path, owner)
    check(row, "clear_short_term_is_independent", not cleared["short_term"] and fact_found(cleared, "long_term", case["fact"]))
    probes.request("PUT", consent_path, owner, body={"granted": False})
    revoked = probes.request("GET", fresh, owner)
    check(row, "revoke_removes_visible_long_term", not revoked["long_term_consent"] and not revoked["long_term"])
    after_revoke = chat(row, probes, owner, "after-revoke", case["recall"])
    check(row, "new_session_cannot_recall_revoked_fact", case["fact"] not in after_revoke["reply"])


def run_case(case_id, module, function, probes, *args):
    started = perf_counter()
    row = {"id": case_id, "module": module, "checks": {}}
    try:
        function(probes, row, *args)
    except ProbeFailure as exc:
        row["error"] = str(exc)
    except Exception as exc:
        row["error"] = type(exc).__name__
    row["elapsed_ms"] = round((perf_counter() - started) * 1000, 2)
    row["passed"] = bool(row["checks"]) and all(row["checks"].values()) and "error" not in row
    return row
