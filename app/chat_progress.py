"""Per-turn progress notifications and monotonic latency measurements."""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import logging
from threading import Lock
from time import perf_counter

from app.server.middleware import request_id_var


logger = logging.getLogger("uvicorn.error.chat_latency")
PUBLIC_STAGES = frozenset({"business", "review", "summary", "memory", "save"})
stage_listener: ContextVar[Callable[[str], None] | None] = ContextVar("chat_stage_listener", default=None)


@dataclass
class TurnTimings:
    started: float = field(default_factory=perf_counter)
    stage: str = "prepare"
    elapsed_ms: dict[str, float] = field(default_factory=dict)
    model_calls: int = 0
    lock: Lock = field(default_factory=Lock)
    changed: float = field(init=False)

    def __post_init__(self) -> None:
        self.changed = self.started

    def finish_stage(self, now: float) -> None:
        self.elapsed_ms[self.stage] = self.elapsed_ms.get(self.stage, 0) + (now - self.changed) * 1000
        self.changed = now


_turn: ContextVar[TurnTimings | None] = ContextVar("chat_turn_timings", default=None)


def publish_stage(stage: str) -> None:
    timings = _turn.get()
    if timings is not None:
        with timings.lock:
            timings.finish_stage(perf_counter())
            timings.stage = stage
    listener = stage_listener.get()
    if listener is not None and stage in PUBLIC_STAGES:
        try:
            listener(stage)
        except Exception:
            logger.debug("chat progress listener unavailable")


def record_model_send() -> None:
    timings = _turn.get()
    if timings is not None:
        with timings.lock:
            timings.model_calls += 1


@contextmanager
def measure_turn():
    timings = TurnTimings()
    token = _turn.set(timings)
    outcome = "error"
    try:
        yield timings
        outcome = "success"
    finally:
        _turn.reset(token)
        with timings.lock:
            now = perf_counter()
            timings.finish_stage(now)
            logger.info(
                "chat_turn request_id=%s outcome=%s elapsed_ms=%.1f model_calls=%d stages_ms=%s",
                request_id_var.get(), outcome, (now - timings.started) * 1000,
                timings.model_calls, {key: round(value, 1) for key, value in timings.elapsed_ms.items()},
            )
