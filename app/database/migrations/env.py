"""Alembic entry point for the application database."""

from alembic import context
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

from app.config.settings import settings


engine = create_engine(make_url(settings.database_url).set(drivername="postgresql+psycopg"))
with engine.connect() as connection:
    context.configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()
engine.dispose()
