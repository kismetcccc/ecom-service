"""Separate first install from a legacy import before either writes business data."""

import json
import sqlite3

import pytest
from psycopg.types.json import Jsonb

from app.scripts import migrate_postgres as migration


@pytest.fixture
def install(tmp_path, monkeypatch):
    monkeypatch.setattr(migration.settings, "legacy_product_database_path", "")
    monkeypatch.setattr(migration.settings, "auth_database_path", str(tmp_path / "auth.db"))
    monkeypatch.setattr(migration.settings, "order_database_path", str(tmp_path / "orders.db"))
    monkeypatch.setattr(migration.settings, "memory_consent_db_path", str(tmp_path / "memory_control.db"))
    monkeypatch.setattr(migration.settings, "session_path", str(tmp_path / "default.json"))
    monkeypatch.setattr(migration.settings, "concurrent_session_dir", str(tmp_path / "sessions"))
    monkeypatch.setattr(migration.settings, "memory_dir", str(tmp_path / "memory"))
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE import_history(source PRIMARY KEY, counts);
        CREATE TABLE products(product_id PRIMARY KEY,name,category,price,stock,description,specs);
        CREATE TABLE orders(order_id PRIMARY KEY,owner_id,payload,status,updated_at,origin);
        CREATE TABLE order_logistics(tracking_number PRIMARY KEY,owner_id,payload,updated_at,origin);
    """)

    class Connection:
        def execute(self, query, params=()):
            # SQLite reserves the sqlite_ prefix used by the PostgreSQL table.
            return db.execute(query.replace("sqlite_imports", "import_history"),
                              tuple(json.dumps(p.obj) if isinstance(p, Jsonb) else p for p in params))

    try:
        yield Connection(), tmp_path
    finally:
        db.close()


@pytest.mark.parametrize("seed_orders", [True, False])
def test_new_install_initializes_once(install, monkeypatch, seed_orders):
    db, root = install
    monkeypatch.setattr(migration.settings, "seed_demo_orders", seed_orders)
    sources = migration.sqlite_sources(root)
    assert migration.prepare_fresh_install(db, sources)
    assert db.execute("SELECT count(*) FROM products").fetchone()[0] == len(migration.PRODUCTS)
    assert bool(db.execute("SELECT count(*) FROM orders WHERE origin='demo_seed'").fetchone()[0]) == seed_orders
    db.execute("UPDATE products SET stock=0")
    assert migration.prepare_fresh_install(db, sources)
    assert db.execute("SELECT sum(stock) FROM products").fetchone()[0] == 0
    assert not (root / ".migration-backups").exists()
    (root / "auth.db").touch()
    with pytest.raises(RuntimeError, match="after PostgreSQL initialization"):
        migration.prepare_fresh_install(db, sources)


def test_existing_sqlite_requires_all_sources_before_data_changes(install):
    db, root = install
    sources = migration.sqlite_sources(root)
    (root / "auth.db").touch()
    with pytest.raises(FileNotFoundError, match="Incomplete SQLite"):
        migration.prepare_fresh_install(db, sources)
    for name in migration.TABLES:
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    assert not migration.prepare_fresh_install(db, sources)
    assert db.execute("SELECT count(*) FROM sqlite_imports").fetchone()[0] == 0
    assert db.execute("SELECT count(*) FROM products").fetchone()[0] == 0


def test_orphaned_session_cannot_be_mistaken_for_new_install(install):
    db, root = install
    (root / "default.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Legacy session"):
        migration.prepare_fresh_install(db, migration.sqlite_sources(root))
    assert db.execute("SELECT count(*) FROM products").fetchone()[0] == 0


def test_custom_legacy_database_is_detected_and_backed_up(install, monkeypatch):
    db, root = install
    custom = root / "legacy" / "my-orders.sqlite"
    custom.parent.mkdir()
    with sqlite3.connect(custom) as source:
        source.execute("CREATE TABLE sample(id integer)")
        source.execute("INSERT INTO sample VALUES(42)")
    monkeypatch.setattr(migration.settings, "order_database_path", str(custom))
    monkeypatch.setattr(migration.settings, "legacy_product_database_path", str(root / "previous-catalog.db"))
    sources = migration.sqlite_sources(root)
    assert sources["ecom.db"] == root / "previous-catalog.db"
    with pytest.raises(FileNotFoundError, match="Incomplete SQLite"):
        migration.prepare_fresh_install(db, sources)
    for path in sources.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    backup = migration.snapshot(root, sources)
    with sqlite3.connect(backup / "orders.db") as saved:
        assert saved.execute("SELECT id FROM sample").fetchone() == (42,)
