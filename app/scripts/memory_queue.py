"""Publish committed outbox events and process durable memory checkpoints."""

import argparse
import json
import logging
import os
import time
from uuid import uuid4

import pika

from app.agent.memory.long_term import LongTermMemory
from app.agent.memory.privacy import MemoryConsentStore
from app.agent.memory.store import StaleMemoryGeneration
from app.config.openai_client import create_openai_client
from app.config.settings import settings
from app.database import postgres
from app.database.checkpoints import add_event

EXCHANGE = "memory.checkpoints"
QUEUE = "memory.checkpoint"
MAX_ATTEMPTS = 4
logger = logging.getLogger(__name__)


def connect_broker():
    return pika.BlockingConnection(pika.ConnectionParameters(
        host=os.environ["RABBITMQ_HOST"],
        virtual_host="ecom",
        credentials=pika.PlainCredentials("ecom", os.environ["RABBITMQ_PASSWORD"]),
        heartbeat=120,
        socket_timeout=5,
        blocked_connection_timeout=5,
    ))


def publish_one(channel):
    with postgres.connect() as connection:
        event = connection.execute(
            "SELECT event_id, checkpoint_id, routing_key FROM outbox_events "
            "WHERE published_at IS NULL ORDER BY created_at, event_id LIMIT 1 FOR UPDATE SKIP LOCKED"
        ).fetchone()
        if not event:
            return False
        event_id, checkpoint_id, routing_key = event
        channel.basic_publish(
            exchange=EXCHANGE, routing_key=routing_key,
            body=json.dumps({"event_id": event_id, "checkpoint_id": checkpoint_id}),
            properties=pika.BasicProperties(
                content_type="application/json", delivery_mode=2, message_id=event_id,
            ),
            mandatory=True,
        )
        connection.execute(
            "UPDATE outbox_events SET published_at=CURRENT_TIMESTAMP WHERE event_id=?", (event_id,),
        )
    return True


def _finish(connection, checkpoint_id, status):
    connection.execute(
        "UPDATE memory_checkpoints SET status=?, encrypted_payload=NULL, claim_token=NULL, "
        "lease_until=NULL WHERE checkpoint_id=?",
        (status, checkpoint_id),
    )


def claim(checkpoint_id, claim_token):
    with postgres.connect() as connection:
        row = connection.execute(
            "SELECT user_id, generation, encrypted_payload, status, attempts, "
            "COALESCE(lease_until>CURRENT_TIMESTAMP, false), created_at FROM memory_checkpoints "
            "WHERE checkpoint_id=? FOR UPDATE",
            (checkpoint_id,),
        ).fetchone()
        if not row or row[3] in {"completed", "failed"}:
            return None
        if row[5]:
            # A broker redelivery can arrive before a crashed worker's lease expires.
            add_event(connection, checkpoint_id, "retry")
            return None
        if row[4] >= MAX_ATTEMPTS:
            _finish(connection, checkpoint_id, "failed")
            add_event(connection, checkpoint_id, "dead")
            return None
        connection.execute(
            "UPDATE memory_checkpoints SET status='processing', attempts=attempts+1, "
            "claim_token=?, lease_until=CURRENT_TIMESTAMP + interval '2 minutes' WHERE checkpoint_id=?",
            (claim_token, checkpoint_id),
        )
        return row[0], row[1], row[2], row[6]


def finish_attempt(checkpoint_id, claim_token, *, failed=False):
    with postgres.connect() as connection:
        row = connection.execute(
            "SELECT attempts FROM memory_checkpoints WHERE checkpoint_id=? AND claim_token=? FOR UPDATE",
            (checkpoint_id, claim_token),
        ).fetchone()
        if not row:
            return
        if not failed:
            _finish(connection, checkpoint_id, "completed")
        elif row[0] >= MAX_ATTEMPTS:
            _finish(connection, checkpoint_id, "failed")
            add_event(connection, checkpoint_id, "dead")
        else:
            connection.execute(
                "UPDATE memory_checkpoints SET status='pending', claim_token=NULL, lease_until=NULL "
                "WHERE checkpoint_id=?", (checkpoint_id,),
            )
            add_event(connection, checkpoint_id, "retry")


def process(checkpoint_id, client):
    claim_token = uuid4().hex
    job = claim(checkpoint_id, claim_token)
    if not job:
        return
    user_id, generation, encrypted, created_at = job
    try:
        memory = LongTermMemory(
            user_id=user_id,
            memory_dir=settings.memory_dir,
            max_facts=settings.max_ltm_facts,
            max_interaction_summaries=settings.max_ltm_interaction_summaries,
            interaction_retention_days=settings.ltm_interaction_retention_days,
            encryption_key=settings.memory_encryption_key,
            ttl_days={
                "identity": settings.ltm_identity_ttl_days,
                "preference": settings.ltm_preference_ttl_days,
                "behavior": settings.ltm_behavior_ttl_days,
                "issue": settings.ltm_issue_ttl_days,
                "other": settings.ltm_other_ttl_days,
            },
            confirmation_days=settings.ltm_confirmation_days,
            retrieval_top_k=settings.memory_retrieval_top_k,
        )
        consent = MemoryConsentStore(settings.memory_consent_db_path)
        if memory.generation != generation or (settings.memory_require_consent and not consent.is_granted(user_id)):
            finish_attempt(checkpoint_id, claim_token)
            return
        memory.load()
        payload = memory.cipher.decrypt_json(encrypted)
        started = time.monotonic()
        stats = memory.extract_and_save(
            client, settings.memory_extraction_model or settings.model_name,
            payload.get("messages", []), payload.get("summary"),
            checkpoint_id=checkpoint_id, source_session=payload.get("source_session", ""),
            checkpoint_claim=(checkpoint_id, claim_token),
            checkpoint_created_at=created_at,
        )
        # Successful merges finalize the job in the same transaction. This also
        # handles already-processed or empty legacy tasks.
        finish_attempt(checkpoint_id, claim_token)
        logger.info(
            "memory_checkpoint completed id=%s elapsed_ms=%.1f prompt_tokens=%s completion_tokens=%s "
            "extraction_attempts=%s facts_created=%s",
            checkpoint_id, (time.monotonic() - started) * 1000, stats.get("prompt_tokens"),
            stats.get("completion_tokens"), stats.get("attempts"), stats.get("facts_created", 0),
        )
    except StaleMemoryGeneration:
        finish_attempt(checkpoint_id, claim_token, failed=True)
    except Exception as error:
        logger.warning("checkpoint attempt failed id=%s type=%s", checkpoint_id, type(error).__name__)
        finish_attempt(checkpoint_id, claim_token, failed=True)


def consume_one(channel, client):
    delivery, _, body = channel.basic_get(QUEUE)
    if delivery is None:
        return False
    try:
        event = json.loads(body)
        checkpoint_id = event["checkpoint_id"]
        if not isinstance(checkpoint_id, str) or not checkpoint_id:
            raise ValueError("invalid checkpoint id")
    except (KeyError, TypeError, ValueError):
        channel.basic_reject(delivery.delivery_tag, requeue=False)
        return True
    process(checkpoint_id, client)
    channel.basic_ack(delivery.delivery_tag)
    return True


def run(mode):
    client = create_openai_client() if mode == "worker" else None
    while True:
        try:
            with connect_broker() as broker:
                channel = broker.channel()
                if mode == "publisher":
                    channel.confirm_delivery()
                else:
                    channel.queue_declare(QUEUE, passive=True)
                logger.info("%s connected to RabbitMQ", mode)
                while True:
                    worked = publish_one(channel) if mode == "publisher" else consume_one(channel, client)
                    if not worked:
                        broker.sleep(0.5)
                    else:
                        broker.process_data_events(time_limit=0)
        except Exception as error:
            logger.warning("%s reconnecting after %s", mode, type(error).__name__)
            time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("publisher", "worker", "health"))
    mode = parser.parse_args().mode
    logging.basicConfig(level=logging.INFO)
    if mode == "health":
        with postgres.connect() as connection:
            connection.execute("SELECT 1")
        with connect_broker() as broker:
            broker.channel().queue_declare(QUEUE, passive=True)
    else:
        run(mode)
