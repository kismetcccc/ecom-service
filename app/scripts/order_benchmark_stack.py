"""Isolated Docker fixture for the order chat benchmark."""

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from uuid import uuid4


_ROOT = Path(__file__).resolve().parents[2]
_SEED = """
from app.config.settings import settings
from app.database.products import get_product_repository
from app.server.auth import AuthService
from app.agent.tools.order_store import OrderStore
from app.agent.memory.privacy import MemoryConsentStore
from app.agent.memory.store import MemoryStateStore
from pathlib import Path
assert get_product_repository().count() > 0
AuthService(settings.auth_database_path)
OrderStore(settings.order_database_path)
MemoryConsentStore(settings.memory_consent_db_path)
MemoryStateStore(Path(settings.memory_dir) / 'memory.db')
"""


@contextmanager
def isolated_evaluation_stack(provider_env: Path | None = None):
    project = "ecomorderbench" + uuid4().hex
    with TemporaryDirectory(prefix=project) as temporary:
        directory = Path(temporary).resolve()
        sessions = directory / "sessions"
        sessions.mkdir()
        empty_env = directory / "empty.env"
        empty_env.touch()
        fixture_env = directory / "probe.env"
        fixture_env.write_text(
            "OPENAI_API_KEY=isolated-order-benchmark\nOPENAI_BASE_URL=http://model-probe:8080/v1\n"
            "EMBEDDING_BASE_URL=http://model-probe:8080/v1\n",
            encoding="utf-8",
        )
        probe_env = provider_env.resolve() if provider_env is not None else fixture_env
        environment = {**os.environ, "ECOM_BENCH_SESSIONS": sessions.as_posix(),
                       "ECOM_BENCH_PROVIDER_ENV": probe_env.as_posix(),
                       "ECOM_POSTGRES_PASSWORD": token_hex(24), "ECOM_RABBITMQ_PASSWORD": token_hex(24)}
        command = ["docker", "compose", "-p", project, "--env-file", str(empty_env)]
        for filename in ("compose.middleware.yml", "compose.qdrant.yml", "compose.local.yml",
                         "deploy/compose.order-benchmark.yml"):
            command.extend(["-f", str(_ROOT / filename)])
        if provider_env is not None:
            command.extend(["-f", str(_ROOT / "evaluation_suite" / "compose.live.yml")])

        def compose(*args, capture=False, validate=False):
            run_env = {**environment, "ECOM_BENCH_PROVIDER_ENV": fixture_env.as_posix()} if validate else environment
            return subprocess.run([*command, *args], cwd=_ROOT, env=run_env, check=True, text=True,
                                  encoding="utf-8", stdout=subprocess.PIPE if capture else sys.stderr,
                                  stderr=subprocess.PIPE if capture else None).stdout

        config = json.loads(compose("config", "--format", "json", capture=True, validate=True))
        if config["name"] != project:
            raise RuntimeError("Expected a new test project")
        for kind in ("volumes", "networks"):
            for resource in config[kind].values():
                if resource.get("external") or not resource["name"].startswith(project + "_"):
                    raise RuntimeError(f"Refusing shared {kind}")
        for name, service in config["services"].items():
            provider_service = name in {"app", "mcp", "worker"}
            api_key = service.get("environment", {}).get("OPENAI_API_KEY")
            if service.get("env_file") or api_key != ("isolated-order-benchmark" if provider_service else None):
                raise RuntimeError(f"{name} references a host environment file")
            for mount in service.get("volumes", []):
                if mount["type"] == "bind" and not mount.get("read_only"):
                    if mount["target"] != "/app/app/sessions" or Path(mount["source"]).resolve() != sessions:
                        raise RuntimeError(f"{name} has an unexpected writable bind mount")
        for resource in (["ps", "-aq"], ["volume", "ls", "-q"], ["network", "ls", "-q"]):
            existing = subprocess.check_output(["docker", *resource, "--filter",
                                                f"label=com.docker.compose.project={project}"], text=True)
            if existing.strip():
                raise RuntimeError("Project label already exists")
        print(f"Starting isolated project {project}", file=sys.stderr)
        try:
            compose("run", "--rm", "--no-deps", "--pull", "never", "-e",
                    "DATABASE_URL=sqlite:///app/sessions/ecom.db", "migrate", "python", "-c", _SEED)
            compose("up", "--wait", "--wait-timeout", "180", "--no-build", "--pull", "never")
            endpoint = compose("port", "app", "8000", capture=True).strip()
            host, port = endpoint.rsplit(":", 1)
            if host != "127.0.0.1" or not port.isdigit():
                raise RuntimeError("Expected a temporary loopback port")
            yield "http://" + endpoint, compose
            if provider_env is None:
                logs = compose("logs", "--no-log-prefix", "--no-color", "model-probe", capture=True)
                calls = sum('"POST /' in line for line in logs.splitlines())
                print(f"Model probe received {calls} POST requests", file=sys.stderr)
                if calls:
                    raise RuntimeError("Deterministic benchmark sent requests to the model provider")
        finally:
            compose("down", "--volumes", "--timeout", "10")


@contextmanager
def isolated_order_stack():
    with isolated_evaluation_stack() as (url, _):
        yield url
