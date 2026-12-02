"""MR-14：支持多进程事务合并的 SQLite Memory 状态存储。"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
import sqlite3

from app.database import postgres


class StaleMemoryGeneration(ValueError):
    """CR-05：删除前创建的任务不可再写入当前记忆。"""


class MemoryStateStore:
    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path)
        if postgres.enabled():
            return
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            # MR-14：并发首次启动时其他进程可能已在切换 WAL；锁冲突可安全忽略，
            # 后续事务仍受 busy_timeout 和 BEGIN IMMEDIATE 保护。
            try:
                connection.execute("PRAGMA journal_mode=WAL")
            except sqlite3.OperationalError as error:
                if "locked" not in str(error).lower():
                    raise
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_states (
                    user_id TEXT PRIMARY KEY,
                    version INTEGER NOT NULL,
                    encrypted_payload BLOB NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS memory_generations "
                "(user_id TEXT PRIMARY KEY, generation INTEGER NOT NULL)"
            )

    def generation(self, user_id: str) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT generation FROM memory_generations WHERE user_id=?", (user_id,),
            ).fetchone()
        return row[0] if row else 0

    @contextmanager
    def _connect(self):
        if postgres.enabled():
            with postgres.connect() as connection:
                yield connection
            return
        connection = sqlite3.connect(self.database_path, timeout=30)
        try:
            connection.execute("PRAGMA busy_timeout=30000")
            with connection:
                yield connection
        finally:
            connection.close()

    def load(self, user_id: str) -> tuple[bytes, int] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT encrypted_payload, version FROM memory_states WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return (row[0], row[1]) if row else None

    def merge_and_save(
        self,
        user_id: str,
        incoming: dict,
        decode: Callable[[bytes], dict],
        encode: Callable[[dict], bytes],
        merge: Callable[[dict, dict], dict],
        expected_generation: int = 0,
        checkpoint_claim: tuple[str, str] | None = None,
    ) -> tuple[dict, int]:
        """MR-14：排他事务内读取、合并、写入，杜绝读旧值后的覆盖丢失。"""
        with self._connect() as connection:
            postgres.begin_write(connection, "memory:" + user_id)
            generation = connection.execute(
                "SELECT generation FROM memory_generations WHERE user_id=?", (user_id,),
            ).fetchone()
            if (generation[0] if generation else 0) != expected_generation:
                raise StaleMemoryGeneration("记忆已删除或授权已撤回，旧任务禁止回写")
            if checkpoint_claim:
                checkpoint_id, claim_token = checkpoint_claim
                job = connection.execute(
                    "SELECT 1 FROM memory_checkpoints WHERE checkpoint_id=? AND claim_token=? "
                    "AND status='processing' AND lease_until>CURRENT_TIMESTAMP FOR UPDATE",
                    (checkpoint_id, claim_token),
                ).fetchone()
                if not job:
                    raise StaleMemoryGeneration("检查点处理权已失效")
            row = connection.execute(
                "SELECT encrypted_payload, version FROM memory_states WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            current = decode(row[0]) if row else {}
            merged = merge(current, incoming)
            next_version = (row[1] if row else 0) + 1
            connection.execute(
                """
                INSERT INTO memory_states(user_id, version, encrypted_payload)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    version = excluded.version,
                    encrypted_payload = excluded.encrypted_payload,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (user_id, next_version, encode(merged)),
            )
            if checkpoint_claim:
                connection.execute(
                    "UPDATE memory_checkpoints SET status='completed', encrypted_payload=NULL, "
                    "claim_token=NULL, lease_until=NULL WHERE checkpoint_id=?",
                    (checkpoint_id,),
                )
            return merged, next_version

    def delete(self, user_id: str) -> bool:
        with self._connect() as connection:
            # CR-05：删除和代次递增位于同一事务，防止旧提取任务复活数据。
            postgres.begin_write(connection, "memory:" + user_id)
            connection.execute(
                "INSERT INTO memory_generations VALUES (?, 1) "
                "ON CONFLICT(user_id) DO UPDATE SET generation=memory_generations.generation+1", (user_id,),
            )
            cursor = connection.execute(
                "DELETE FROM memory_states WHERE user_id = ?", (user_id,)
            )
            if postgres.enabled():
                connection.execute("DELETE FROM memory_checkpoints WHERE user_id=?", (user_id,))
        return cursor.rowcount > 0

    def exists(self, user_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM memory_states WHERE user_id = ?", (user_id,)
            ).fetchone()
        return row is not None
