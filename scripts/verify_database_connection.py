# Verifies local PostgreSQL connectivity and reports the applied Alembic revision.

import json

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from evalarena.database.connection import DatabaseConfigurationError, get_engine


def main() -> int:
    try:
        engine = get_engine()
        with engine.connect() as connection:
            database, version = connection.execute(
                text("SELECT current_database(), current_setting('server_version')")
            ).one()
            migrated = connection.scalar(text("SELECT to_regclass('public.alembic_version')"))
            revision = connection.scalar(text("SELECT version_num FROM public.alembic_version")) if migrated else None
        print(json.dumps({"connected": True, "database": database, "server_version": version,
                          "revision": revision, "pool_size": engine.pool.size()}, indent=2))
        return 0
    except (SQLAlchemyError, DatabaseConfigurationError) as error:
        print(json.dumps({"connected": False, "error_type": type(error).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
