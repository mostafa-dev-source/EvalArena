# Connects Alembic to EvalArena's database and ORM models.

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from evalarena.database.config import get_database_settings
from evalarena.database.base import Base

# Import all models so Alembic can discover their tables.
import evalarena.database.models


config = context.config


if config.config_file_name is not None:
    fileConfig(config.config_file_name)


# Load database credentials from our secure configuration.
settings = get_database_settings()

target_metadata = Base.metadata


def run_migrations_offline():

    # Generate SQL without connecting to PostgreSQL.
    context.configure(
        url=settings.database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online():

    # Create a temporary connection for database migrations.
    engine = create_engine(
        settings.database_url,
        poolclass=pool.NullPool,
        connect_args={"connect_timeout": settings.db_connect_timeout, "options": "-c timezone=UTC"},
        hide_parameters=True,
    )

    try:

        with engine.connect() as connection:

            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                compare_type=True,
                compare_server_default=True,
            )

            # Apply database changes inside a transaction.
            with context.begin_transaction():
                context.run_migrations()

    finally:

        # Release database resources.
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()

else:
    run_migrations_online()
