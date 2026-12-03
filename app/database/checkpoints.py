"""Durable checkpoint records and transactional outbox writes."""

from dataclasses import dataclass
from uuid import uuid4

from app.database import postgres
from app.config.settings import settings


@dataclass(frozen=True)
class Checkpoint:
    checkpoint_id: str
    user_id: str
    generation: int
    encrypted_payload: bytes


def add_event(connection, checkpoint_id: str, routing_key: str):
    connection.execute(
        "INSERT INTO outbox_events(event_id, checkpoint_id, routing_key) VALUES (?, ?, ?)",
        (uuid4().hex, checkpoint_id, routing_key),
    )


def enqueue(connection, checkpoint: Checkpoint) -> bool:
    postgres.lock(connection, "memory:" + checkpoint.user_id)
    state = connection.execute(
        "SELECT COALESCE((SELECT generation FROM memory_generations WHERE user_id=?), 0), "
        "COALESCE((SELECT granted FROM memory_consents WHERE user_id=?), 0)",
        (checkpoint.user_id, checkpoint.user_id),
    ).fetchone()
    if state[0] != checkpoint.generation or (settings.memory_require_consent and not state[1]):
        return False
    inserted = connection.execute(
        "INSERT INTO memory_checkpoints(checkpoint_id, user_id, generation, encrypted_payload) "
        "VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING RETURNING checkpoint_id",
        (checkpoint.checkpoint_id, checkpoint.user_id, checkpoint.generation, checkpoint.encrypted_payload),
    ).fetchone()
    if inserted:
        add_event(connection, checkpoint.checkpoint_id, "run")
    return bool(inserted)
