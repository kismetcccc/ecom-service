"""Back up the local SQLite sources and import them once into PostgreSQL."""

from contextlib import closing
from datetime import datetime
from pathlib import Path
import json
import shutil
import sqlite3

from alembic import command
from alembic.config import Config
from psycopg import sql
from psycopg.types.json import Jsonb

from app.agent.memory.privacy import MemoryCipher
from app.agent.storage import _cipher, decode_session, session_key
from app.agent.tools.mock_data import PRODUCTS
from app.agent.tools.order_store import seed_demo_orders
from app.config.settings import settings
from app.database import postgres
from app.database.checkpoints import Checkpoint, enqueue
from app.identifiers import valid_identifier

SOURCE = "local-sqlite-v1"
FRESH_SOURCE = "fresh-postgres-v1"
TABLES = {
    "ecom.db": ("products",),
    "auth.db": ("users", "revoked_tokens"),
    "orders.db": ("orders", "order_logistics", "purchase_reservations", "refund_previews", "refunds", "refund_audit"),
    "memory_control.db": ("memory_consents",),
    "memory/memory.db": ("memory_states", "memory_generations"),
}
JSON_COLUMNS = {"specs", "payload", "skill_context"}
LEGACY_DEFAULTS = {"origin": "demo_seed", "confirmed": 0, "skill_context": "{}"}


def read_sqlite(path):
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def copy_file(source, root, backup, external_name):
    try:
        relative = source.resolve().relative_to(root.resolve())
    except ValueError:
        relative = Path(".external") / external_name
    target = backup / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target


def sqlite_sources(root):
    return {
        "ecom.db": Path(settings.legacy_product_database_path) if settings.legacy_product_database_path else root / "ecom.db",
        "auth.db": Path(settings.auth_database_path),
        "orders.db": Path(settings.order_database_path),
        "memory_control.db": Path(settings.memory_consent_db_path),
        "memory/memory.db": Path(settings.memory_dir) / "memory.db",
    }


def snapshot(root, sources):
    backup = root / ".migration-backups" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    backup.mkdir(parents=True, exist_ok=False)
    for filename, original in sources.items():
        if not original.is_file():
            raise FileNotFoundError(f"SQLite source missing: {filename}")
        target = backup / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        with closing(read_sqlite(original)) as source, closing(sqlite3.connect(target)) as destination:
            source.backup(destination)
            if destination.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise RuntimeError(f"SQLite snapshot failed integrity check: {filename}")
    return backup


def prepare_fresh_install(connection, sources):
    present = {name for name, path in sources.items() if path.exists()}
    initialized = connection.execute("SELECT 1 FROM sqlite_imports WHERE source=?", (FRESH_SOURCE,)).fetchone()
    if initialized:
        if present:
            raise RuntimeError("SQLite sources appeared after PostgreSQL initialization; import into an empty PostgreSQL database")
        return True
    if present:
        missing = sorted(TABLES.keys() - present)
        if missing:
            raise FileNotFoundError(f"Incomplete SQLite migration sources: {', '.join(missing)}")
        return False
    memory_root = Path(settings.memory_dir)
    if (Path(settings.session_path).is_file() or any(Path(settings.concurrent_session_dir).glob("*/*.json"))
            or any(memory_root.glob("*.json")) or any(memory_root.glob("checkpoints/*/*.json"))):
        raise FileNotFoundError("Legacy session or memory files exist without their SQLite databases")

    for product in PRODUCTS.values():
        connection.execute(
            "INSERT INTO products(product_id,name,category,price,stock,description,specs) "
            "VALUES(?,?,?,?,?,?,?) ON CONFLICT(product_id) DO NOTHING",
            (product["product_id"], product["name"], product["category"], product["price"],
             product["stock"], product["description"], Jsonb(product["specs"])),
        )
    if settings.seed_demo_orders:
        seed_demo_orders(connection)
    counts = {"products": connection.execute("SELECT count(*) FROM products").fetchone()[0],
              "orders": connection.execute("SELECT count(*) FROM orders").fetchone()[0]}
    connection.execute("INSERT INTO sqlite_imports(source, counts) VALUES (?, ?)", (FRESH_SOURCE, Jsonb(counts)))
    print("Initialized fresh PostgreSQL database:", json.dumps(counts, sort_keys=True))
    return True


def import_table(connection, source, table):
    rows = source.execute(f'SELECT * FROM "{table}"').fetchall()
    for original in rows:
        row = dict(original)
        if table in {"orders", "order_logistics"}:
            row.setdefault("origin", LEGACY_DEFAULTS["origin"])
        if table in {"refund_previews", "refunds"}:
            row.setdefault("skill_context", LEGACY_DEFAULTS["skill_context"])
        if table == "refund_previews":
            row.setdefault("confirmed", LEGACY_DEFAULTS["confirmed"])
        for name in JSON_COLUMNS.intersection(row):
            row[name] = Jsonb(json.loads(row[name] if row[name] != "{{}}" else "{}"))
        statement = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
            sql.Identifier(table),
            sql.SQL(", ").join(map(sql.Identifier, row)),
            sql.SQL(", ").join(sql.Placeholder() for _ in row),
        )
        connection.raw.execute(statement, tuple(row.values()))
    count = connection.raw.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table))).fetchone()[0]
    if count != len(rows):
        raise RuntimeError(f"Row count mismatch for {table}")
    return count


def import_runtime(connection, root, backup):
    counts = {"conversation_sessions": 0, "legacy_memory": 0, "memory_checkpoints": 0}
    registered = [row[0] for row in connection.execute("SELECT user_id FROM users")]
    session_paths = [(Path(settings.session_path), Path("session.json"))]
    for user in registered:
        if not valid_identifier(user):
            raise ValueError("A migrated account has an invalid filesystem identifier")
        session_paths.extend((path, Path("concurrent") / user / path.name)
                             for path in (Path(settings.concurrent_session_dir) / user).glob("*.json"))
    for path, relative in session_paths:
        if not path.is_file():
            continue
        raw = copy_file(path, root, backup, relative).read_bytes()
        decoded = decode_session(path, raw)
        if raw.lstrip().startswith(b"{"):
            raw = _cipher(path).encrypt_json(decoded)
        connection.execute(
            "INSERT INTO conversation_sessions(session_key, encrypted_payload) VALUES (?, ?)",
            (session_key(path), raw),
        )
        counts["conversation_sessions"] += 1
        key_path = path.parent / ".keys" / ".memory.key"
        if key_path.is_file():
            copy_file(key_path, root, backup, relative.parent / ".keys" / ".memory.key")

    memory_root = Path(settings.memory_dir)
    cipher = MemoryCipher(memory_root, settings.memory_encryption_key)
    for key_path, relative in ((memory_root / ".memory.key", "memory/.memory.key"),
                               (Path(settings.auth_database_path).with_suffix(".secret"), "auth.secret")):
        if key_path.is_file():
            copy_file(key_path, root, backup, relative)
    for user in registered:
        grant = connection.execute("SELECT granted FROM memory_consents WHERE user_id=?", (user,)).fetchone()
        eligible = not settings.memory_require_consent or bool(grant and grant[0])
        legacy = memory_root / f"{user}.json"
        if legacy.is_file():
            raw = copy_file(legacy, root, backup, Path("memory") / legacy.name).read_bytes()
            if eligible:
                payload = cipher.decrypt_json(raw)
                added = connection.execute(
                    "INSERT INTO memory_states(user_id, version, encrypted_payload) VALUES (?, 1, ?) "
                    "ON CONFLICT DO NOTHING RETURNING user_id", (user, cipher.encrypt_json(payload)),
                ).fetchone()
                counts["legacy_memory"] += bool(added)
        for path in (memory_root / "checkpoints" / user).glob("*.json"):
            raw = copy_file(path, root, backup, Path("memory/checkpoints") / user / path.name).read_bytes()
            if eligible:
                payload = cipher.decrypt_json(raw)
                if payload["checkpoint_id"] != path.stem:
                    raise ValueError("Checkpoint filename does not match its payload")
                counts["memory_checkpoints"] += enqueue(connection, Checkpoint(
                    path.stem, user, payload.get("generation", 0), raw,
                ))
    return counts


def migrate():
    if not postgres.enabled():
        raise ValueError("A PostgreSQL DATABASE_URL is required")
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).resolve().parents[1] / "database" / "migrations"))
    with postgres.connect() as connection:
        postgres.lock(connection, "migration:sqlite")
        command.upgrade(config, "head")
        old = connection.execute("SELECT counts FROM sqlite_imports WHERE source=?", (SOURCE,)).fetchone()
        if old:
            print("Migration already applied:", json.dumps(old[0], sort_keys=True))
            return
        root = Path(settings.auth_database_path).parent
        sources = sqlite_sources(root)
        if prepare_fresh_install(connection, sources):
            return
        backup = snapshot(root, sources)
        counts = {}
        for filename, tables in TABLES.items():
            with closing(read_sqlite(backup / filename)) as source:
                for table in tables:
                    counts[table] = import_table(connection, source, table)
        connection.execute(
            "SELECT setval(pg_get_serial_sequence('commerce.refund_audit', 'event_id'), "
            "GREATEST(COALESCE(MAX(event_id), 0), 1), MAX(event_id) IS NOT NULL) FROM refund_audit"
        )
        counts.update(import_runtime(connection, root, backup))
        connection.execute("INSERT INTO sqlite_imports(source, counts) VALUES (?, ?)", (SOURCE, Jsonb(counts)))
    print(f"Snapshot: {backup}")
    print("Rows imported:", json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    migrate()
