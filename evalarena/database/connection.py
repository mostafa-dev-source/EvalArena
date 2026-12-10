# Manages database connections, sessions and transactions.

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from billiard.exceptions import SoftTimeLimitExceeded
from psycopg import Error as PsycopgError
from psycopg.pq import TransactionStatus
from pydantic import ValidationError
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine, ExceptionContext
from sqlalchemy.orm import Session, sessionmaker

from evalarena.database.config import get_database_settings


class DatabaseConfigurationError(RuntimeError):
    """The database cannot be configured with the supplied settings."""


def cancel_interrupted_query(context: ExceptionContext) -> None:
    if not isinstance(context.original_exception, SoftTimeLimitExceeded) or context.connection is None:
        return

    # A Celery signal bypasses psycopg's usual cancellation path.
    context.is_disconnect = True
    context.invalidate_pool_on_disconnect = False
    connection = context.connection.connection.driver_connection
    if connection is not None and connection.info.transaction_status == TransactionStatus.ACTIVE:
        try:
            connection.cancel_safe(timeout=3)
        except (PsycopgError, OSError):
            # Discard the interrupted connection even if PostgreSQL is unreachable.
            pass


@lru_cache(maxsize=1)
def get_engine() -> Engine:

    try:
        settings = get_database_settings()
    except ValidationError:
        raise DatabaseConfigurationError("Invalid database configuration") from None

    # Create a reusable database connection pool.
    engine = create_engine(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout,
        pool_recycle=settings.db_pool_recycle,
        pool_pre_ping=True,
        connect_args={"connect_timeout": settings.db_connect_timeout, "options": "-c timezone=UTC"},
        echo=False,
        hide_parameters=True,
    )
    event.listen(engine, "handle_error", cancel_interrupted_query)
    return engine


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker:

    # Create independent sessions for database operations.
    return sessionmaker(
        bind=get_engine(),
        autoflush=False,
        expire_on_commit=False,
    )


@contextmanager
def session_scope() -> Iterator[Session]:

    session = get_session_factory()()

    try:
        # Save changes when the operation succeeds.
        yield session
        session.commit()

    except SoftTimeLimitExceeded:
        session.invalidate()
        raise

    except Exception:
        # Undo uncommitted changes when an operation fails.
        session.rollback()
        raise

    finally:
        # Return the connection to the pool.
        session.close()


def get_db() -> Iterator[Session]:

    # Provide a database session to FastAPI requests.
    with get_session_factory()() as session:
        yield session
