import json

import httpx
import pytest

from evaluation_suite.run import main
from evaluation_suite.scenarios import fact_found, run_case
from evaluation_suite.transport import Account, ProbeFailure, Probes, attach_logs, provider_config, summarize


def test_provider_env_only_copies_the_allowed_provider_settings(tmp_path):
    source = tmp_path / "source.env"
    source.write_text("OPENAI_API_KEY='fixture-value'\nMODEL_NAME=demo\nPGPASSWORD=private-db\n"
                      "AUTH_SECRET_KEY=private-auth\n", encoding="utf-8")
    destination = tmp_path / "forwarded.env"
    configuration = provider_config(source, destination)
    assert configuration["model"] == "demo" and "fixture-value" not in json.dumps(configuration)
    assert destination.read_text(encoding="utf-8") == "OPENAI_API_KEY=fixture-value\nMODEL_NAME=demo\n"


@pytest.mark.parametrize("invalid", ["missing_final", "after_final", "correlation", "private_stage", "upstream_error"])
def test_invalid_stream_never_counts_as_a_success(invalid):
    accepted = {"type": "accepted", "request_id": "abc"}
    final = {"type": "final", "data": {"request_id": "abc", "user_id": "fixture-user",
                                    "session_id": "session", "result": {"reply": "测试结果"}}}
    status = {"type": "status", "stage": "save"}
    frames = [accepted, status, final]
    if invalid == "missing_final":
        frames.pop()
    elif invalid == "after_final":
        frames.append(status)
    elif invalid == "correlation":
        final["data"]["session_id"] = "other"
    elif invalid == "private_stage":
        status["detail"] = "fixture data"
    else:
        frames[-1] = {"type": "error", "status": 429}
    text = "\n".join(map(json.dumps, frames))
    transport = httpx.MockTransport(lambda _: httpx.Response(200, headers={"content-type": "application/x-ndjson"}, text=text))
    with httpx.Client(base_url="http://fixture.invalid", transport=transport) as client:
        with pytest.raises(ProbeFailure):
            Probes(client, None).chat(Account("fixture-user", "fixture"), "session", "合成测试")


def test_report_counts_missing_metrics_and_failed_cases():
    success = {"module": "memory", "passed": True, "turns": [{"request_id": "abc", "accepted_ms": 8, "final_ms": 400}],
               "long_term": [{"id": "cdef", "attempts": 2, "persisted_ms": 320},
                             {"id": "ffff", "attempts": 1, "persisted_ms": None}]}
    failed = run_case("fixture", "memory", lambda *_: None, None)
    rows = [success, failed]
    attach_logs(rows, "chat_turn request_id=abc outcome=success elapsed_ms=200 model_calls=1 stages_ms={'business': 180}",
                "memory_checkpoint completed id=cdef elapsed_ms=120.0 prompt_tokens=42 completion_tokens=16 "
                "extraction_attempts=1 facts_created=2")
    result = summarize(rows)["memory"]
    assert result["pass_rate"]["value"] == 0.5
    assert result["long_term"]["persisted_ms"] == {"samples": 1, "p50": 320, "p95": 320, "max": 320}
    assert result["long_term"]["prompt_tokens"]["p95"] == 42
    assert success["turns"][0]["model_calls"] == 1
    assert not fact_found({"short_term": [{"content": "蓝色", "status": "deleted"}]}, "short_term", "蓝色")


def test_cli_preserves_failed_stage_and_runs_other_stage(monkeypatch, tmp_path):
    def failed(report):
        report["saved_metric"] = 3
        raise RuntimeError("credential-like-fixture")

    monkeypatch.setattr("evaluation_suite.run.offline", failed)
    monkeypatch.setattr("evaluation_suite.run.live", lambda report, _: report.update(passed=True))
    output = tmp_path / "combined.json"
    assert main(["--mode", "all", "--output", str(output)]) == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["live"]["passed"] and report["offline"]["saved_metric"] == 3
    assert report["offline"]["error_type"] == "RuntimeError"
    assert "credential-like-fixture" not in json.dumps(report)
