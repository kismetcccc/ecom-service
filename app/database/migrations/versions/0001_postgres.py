"""Initial PostgreSQL schema."""

from alembic import op
from pathlib import Path

revision = "0001_postgres"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    source = Path(__file__).with_name("0001_postgres.sql").read_text(encoding="utf-8")
    for statement in source.split(";"):
        if statement.strip():
            op.execute(statement)
