"""Import and verify the memory queues before starting AMQP clients."""

import base64
import json
import os
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


API = "http://rabbitmq:15672/api"


def topology_mismatch(http, headers, expected):
    for section, resources in expected.items():
        request = Request(f"{API}/{section}/ecom?disable_stats=true", headers=headers)
        with http.open(request, timeout=10) as response:
            records = json.load(response)
        for resource in resources:
            if not any(
                all(record.get(field) == value for field, value in resource.items())
                for record in records
            ):
                name = resource.get("name") or resource.get("routing_key")
                return f"topology mismatch in {section}: {name}"
    return None


def apply_topology():
    definitions = Path(__file__).with_name("rabbitmq-definitions.json").read_bytes()
    expected = json.loads(definitions)
    credentials = base64.b64encode(f"ecom:{os.environ['RABBITMQ_PASSWORD']}".encode()).decode()
    headers = {"Authorization": f"Basic {credentials}", "Content-Type": "application/json"}
    # Send credentials directly to the broker on the private Compose network.
    http = build_opener(ProxyHandler({}))
    imported = False
    deadline = time.monotonic() + 60
    while True:
        try:
            if not imported:
                request = Request(f"{API}/definitions", data=definitions, headers=headers)
                with http.open(request, timeout=10):
                    imported = True
            reason = topology_mismatch(http, headers, expected)
            if reason is None:
                print("Verified RabbitMQ exchanges, queues, bindings and policies for ecom.")
                return
        except HTTPError as error:
            if error.code < 500 and error.code != 429:
                raise SystemExit(f"RabbitMQ rejected {error.url}: HTTP {error.code}") from None
            reason = f"HTTP {error.code}"
        except (URLError, OSError, HTTPException) as error:
            reason = str(error)
        if time.monotonic() >= deadline:
            raise SystemExit(f"RabbitMQ topology initialization timed out: {reason}")
        time.sleep(2)


if __name__ == "__main__":
    apply_topology()
