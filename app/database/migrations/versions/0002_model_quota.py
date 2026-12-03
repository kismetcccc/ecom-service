"""Share the provider quota between the API and memory workers."""

from alembic import op

revision = "0002_model_quota"
down_revision = "0001_postgres"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE runtime.model_calls (
            call_id text PRIMARY KEY,
            started_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
            lease_until timestamptz NOT NULL,
            active boolean NOT NULL DEFAULT true
        )
    """)
    op.execute("""
        CREATE TABLE runtime.model_cooldown (
            singleton boolean PRIMARY KEY CHECK (singleton),
            until timestamptz NOT NULL
        )
    """)
