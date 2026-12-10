# Verifies that EvalArena can connect to PostgreSQL.

from sqlalchemy import text

from evalarena.database.connection import get_engine


def main():

    engine = get_engine()

    try:

        with engine.connect() as connection:

            result = connection.execute(
                text("""
                    SELECT
                        current_database() AS database,
                        current_user AS username,
                        current_setting('server_version') AS version,
                        inet_server_port() AS port
                """)
            ).mappings().one()

            print("=== EvalArena Database ===")
            print("Connection: SUCCESS")
            print(f"Database: {result['database']}")
            print(f"Username: {result['username']}")
            print(f"PostgreSQL: {result['version']}")
            print(f"Port: {result['port']}")

            print(f"Pool size: {engine.pool.size()}")

    finally:

        engine.dispose()


if __name__ == "__main__":
    main()