"""Run isolated regression, real-provider Docker cases, or both."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import httpx

from app.evaluation.benchmark import read_junit
from app.scripts.order_benchmark_stack import isolated_evaluation_stack
from evaluation_suite import scenarios
from evaluation_suite.transport import Probes, attach_logs, provider_config, summarize


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "evaluation_suite"


def load(name):
    return json.loads((SUITE / "cases" / f"{name}.json").read_text(encoding="utf-8"))


def offline(report):
    settings = load("regression")
    with TemporaryDirectory(prefix="ecom-offline-") as workspace:
        temporary = Path(workspace)

        def ignore(directory, names):
            ignored = {"__pycache__", ".pytest_cache"}
            if Path(directory) == ROOT / "app":
                ignored.add("sessions")
            return ignored.intersection(names)

        for name in ("app", "mcp_server", "tests", "deploy", "evaluation_suite"):
            shutil.copytree(ROOT / name, temporary / name, ignore=ignore)
        for name in ("main.py", "pytest.ini", "compose.middleware.yml", "compose.qdrant.yml", "compose.local.yml"):
            shutil.copy2(ROOT / name, temporary / name)
        dashboard_fixture = ROOT / "reports/quant-overview.json"
        if dashboard_fixture.is_file():
            (temporary / "reports").mkdir()
            shutil.copy2(dashboard_fixture, temporary / "reports")
        # Retain process essentials only. Never inherit shell API keys or project paths.
        keep = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE", "LOCALAPPDATA",
                "APPDATA", "PATHEXT", "COMSPEC", "LANG", "LC_ALL"}
        env = {key: value for key, value in os.environ.items() if key.upper() in keep}
        env.update(ECOM_EVAL_WORKER="1", OPENAI_API_KEY="offline-fixture", EMBEDDING_API_KEY="offline-fixture",
                   OPENAI_BASE_URL="http://127.0.0.1:1/v1", EMBEDDING_BASE_URL="http://127.0.0.1:1/v1",
                   DATABASE_URL="sqlite:///app/sessions/ecom.db", MCP_ENABLED="false", MEMORY_ENABLED="false",
                   PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1")
        junit = temporary / "results.xml"
        command = [sys.executable, "-m", "pytest", "-p", "app.evaluation.offline_guard", "-p", "no:cacheprovider",
                   "-q", "--tb=short", "--basetemp=pytest-runtime", "--junitxml", str(junit),
                   *[f"--ignore=tests/{name}" for name in settings["manual_modules"]], "tests", "evaluation_suite"]
        python = subprocess.run(command, cwd=temporary, env=env, check=False)
        rows = read_junit(junit) if junit.exists() else []
        report["pytest"] = {"exit_code": python.returncode, "cases": len(rows),
                            "counts": {status: sum(x["status"] == status for x in rows)
                                       for status in ("passed", "failed", "error", "skipped")},
                            "non_passing": [x for x in rows if x["status"] != "passed"],
                            "excluded_manual_modules": settings["manual_modules"]}
        node = shutil.which("node")
        if node:
            javascript = subprocess.run([node, "--test", "--test-reporter=tap", *settings["node_suites"]], cwd=temporary, env=env,
                                        capture_output=True, encoding="utf-8", errors="replace", check=False)
            print(javascript.stdout)
            if javascript.stderr:
                print(javascript.stderr, file=sys.stderr)
            summary = {}
            for line in javascript.stdout.splitlines():
                parts = line.removeprefix("# ").removeprefix("ℹ ").split()
                if len(parts) == 2 and parts[0] in {"tests", "pass", "fail", "skipped"} and parts[1].isdigit():
                    summary[parts[0]] = int(parts[1])
            report["node"] = {
                "exit_code": javascript.returncode,
                **summary,
                "non_passing": [line for line in javascript.stdout.splitlines() if line.startswith("not ok ")],
            }
        else:
            report["node"] = {"exit_code": None, "error": "Node executable unavailable"}
    report["passed"] = all(report[name]["exit_code"] == 0 for name in ("pytest", "node"))


def live(report, args):
    cases = report["cases"] = []
    expected_modules = {
        "auth": [("auth-access", scenarios.account_access, ())],
        "shopping": [("purchase-order-cancel", scenarios.shopping, ())],
        "refund": [("simulated-refund", scenarios.refund, ())],
        "memory": [("unauthorized-memory", scenarios.consent_default, ())],
    }
    for case in load("chat"):
        expected_modules.setdefault(case["module"], []).append((case["id"], scenarios.live_chat, (case,)))
    expected_modules["memory"].extend((case["id"], scenarios.memory, (case, args.memory_wait)) for case in load("memory"))
    modules = list(dict.fromkeys(args.only or ("auth", "shopping", "refund", "product", "rag", "complaint", "memory")))
    report["planned_cases"] = sum(len(expected_modules[name]) for name in modules)
    with TemporaryDirectory(prefix="ecom-provider-") as credentials:
        env_file = Path(credentials) / "provider.env"
        report["provider_models"] = provider_config(args.provider_env, env_file)
        with isolated_evaluation_stack(env_file) as (url, compose):
            if "rag" in modules:
                try:
                    compose("exec", "-T", "mcp", "python", "-m", "app.scripts.build_kb_index", "--backend", "qdrant", capture=True)
                    report["knowledge_index"] = "built"
                except subprocess.CalledProcessError as exc:
                    report["knowledge_index"] = "failed"
                    errors = ("BadRequestError", "AuthenticationError", "RateLimitError", "APIConnectionError",
                              "APITimeoutError", "UnexpectedResponse", "PermissionError")
                    report["knowledge_index_error"] = next(
                        (name for name in errors if name in (exc.stderr or "")), "build_command_failed"
                    )
            with httpx.Client(base_url=url, timeout=125, trust_env=False) as client:
                probes = Probes(client, compose)
                for module in modules:
                    for case_id, fn, options in expected_modules[module]:
                        print(f"Running {module}/{case_id}", flush=True)
                        if module in {"product", "rag", "complaint", "memory"}:
                            await_model_capacity(probes, report["provider_models"]["requests_per_minute"])
                        row = scenarios.run_case(case_id, module, fn, probes, *options)
                        cases.append(row)
                        unsuccessful = [name for name, value in row["checks"].items() if not value]
                        print(f"{case_id}: {'passed' if row['passed'] else (row.get('error') or ', '.join(unsuccessful))}", flush=True)
            attach_logs(cases,
                        compose("logs", "--no-log-prefix", "--no-color", "app", capture=True),
                        compose("logs", "--no-log-prefix", "--no-color", "worker", capture=True))
    report["modules"] = summarize(cases)
    report["passed"] = len(cases) == report["planned_cases"] and all(row["passed"] for row in cases)
    if "rag" in modules:
        report["passed"] &= report["knowledge_index"] == "built"


def await_model_capacity(probes, configured_limit):
    """Avoid unrelated cases exhausting one another's production rate budget."""
    deadline = monotonic() + 75
    desired = min(configured_limit, 10)
    query = ("SELECT count(*) FROM runtime.model_calls "
             "WHERE started_at > CURRENT_TIMESTAMP - interval '1 minute'")
    while int(probes.sql(query)) > configured_limit - desired:
        if monotonic() >= deadline:
            return
        sleep(2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline", "live", "all"), default="offline")
    parser.add_argument("--provider-env", type=Path, default=ROOT / ".env")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--only", action="append",
                        choices=("auth", "shopping", "refund", "product", "rag", "complaint", "memory"))
    parser.add_argument("--memory-wait", type=float, default=80)
    args = parser.parse_args(argv)
    if not 0 < args.memory_wait < float("inf"):
        parser.error("--memory-wait must be positive and finite")
    now = datetime.now().astimezone()
    output = args.output or ROOT / "reports" / f"evaluation-suite-{now:%Y%m%d-%H%M%S}.json"
    report = {"version": 1, "started_at": now.isoformat(), "mode": args.mode}
    for name, fn, options in (("offline", offline, ()), ("live", live, (args,))):
        if args.mode not in {name, "all"}:
            continue
        stage = report[name] = {}
        try:
            fn(stage, *options)
        except Exception as exc:
            stage.update(passed=False, error_type=type(exc).__name__)
    stages = [report[name]["passed"] for name in ("offline", "live") if name in report]
    report["passed"] = all(stages)
    report["finished_at"] = datetime.now().astimezone().isoformat()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    sys.stderr.reconfigure(errors="backslashreplace")
    raise SystemExit(main())
