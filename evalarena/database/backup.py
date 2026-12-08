# Creates PostgreSQL 18 archives and verifies restoration into a fresh isolated database.

from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess

from sqlalchemy import create_engine, text

from evalarena.database.base import Base
from evalarena.database.config import DatabaseSettings
import evalarena.database.models  # Registers the core tables used for verification.


def run_postgres_binary(binary_directory: Path, executable: str, arguments: list[str],
                        settings: DatabaseSettings | None = None) -> str:
    suffix = ".exe" if os.name == "nt" else ""
    binary = binary_directory / f"{executable}{suffix}"
    environment = {name: value for name, value in os.environ.items() if not name.startswith("PG")}
    if settings is not None:
        environment["PGPASSWORD"] = settings.db_password.get_secret_value()
        arguments = ["--host", settings.db_host, "--port", str(settings.db_port),
                     "--username", settings.db_user, "--no-password", *arguments]
    completed = subprocess.run([str(binary), *arguments], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               stdin=subprocess.DEVNULL, env=environment, timeout=240, check=False)
    if completed.returncode:
        # The native diagnostic can contain connection and data details.
        raise RuntimeError(f"{executable} failed with exit code {completed.returncode}")
    return completed.stdout.decode("utf-8", errors="replace")


def verify_binary_version(binary_directory: Path, executable: str) -> None:
    output = run_postgres_binary(binary_directory, executable, ["--version"])
    if not re.search(r"\) 18(?:\.|\s|$)", output):
        raise ValueError("Database backup and restore require PostgreSQL 18 binaries")


def create_backup(settings: DatabaseSettings, binary_directory: Path, archive: Path) -> None:
    verify_binary_version(binary_directory, "pg_dump")
    verify_binary_version(binary_directory, "pg_restore")
    archive = archive.resolve()
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("xb"):
        pass
    try:
        run_postgres_binary(binary_directory, "pg_dump", [
            "--format=custom", "--no-owner", "--no-privileges", "--lock-wait-timeout=10s",
            "--file", str(archive), "--dbname", settings.db_name,
        ], settings)
        listing = run_postgres_binary(binary_directory, "pg_restore", ["--list", str(archive)])
        if not archive.stat().st_size or "alembic_version" not in listing:
            raise RuntimeError("The archive does not contain an Alembic-managed schema")
    except Exception:
        archive.unlink()
        raise


def database_snapshot(settings: DatabaseSettings) -> dict:
    engine = create_engine(settings.database_url, hide_parameters=True,
                           connect_args={"connect_timeout": settings.db_connect_timeout})
    try:
        with engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
            connection.execute(text("SET TRANSACTION READ ONLY"))
            connection.execute(text("SET LOCAL TIME ZONE 'UTC'"))
            revisions = list(connection.scalars(text("SELECT version_num FROM public.alembic_version ORDER BY version_num")))
            tables = {}
            for table in sorted(Base.metadata.tables):
                identifier = connection.dialect.identifier_preparer.quote(table)
                digest = sha256()
                count = 0
                result = connection.execution_options(stream_results=True).exec_driver_sql(
                    f"SELECT to_jsonb(record)::text FROM public.{identifier} AS record ORDER BY record.id"
                )
                for (record,) in result:
                    count += 1
                    digest.update(record.encode("utf-8") + b"\n")
                tables[table] = {"rows": count, "sha256": digest.hexdigest()}
            return {"revisions": revisions, "tables": tables}
    finally:
        engine.dispose()


def restore_backup(source: DatabaseSettings, target: DatabaseSettings,
                   binary_directory: Path, archive: Path) -> None:
    verify_binary_version(binary_directory, "pg_restore")
    if (target.db_host not in {"localhost", "127.0.0.1", "::1"}
            or target.db_name == source.db_name
            or not re.fullmatch(r"[a-z0-9_]+_restore", target.db_name)):
        raise ValueError("Restore requires a distinct local database ending in _restore")
    engine = create_engine(target.database_url, hide_parameters=True,
                           connect_args={"connect_timeout": target.db_connect_timeout})
    try:
        with engine.connect() as connection:
            empty = connection.scalar(text(
                "SELECT NOT EXISTS (SELECT 1 FROM pg_catalog.pg_class AS relation "
                "JOIN pg_catalog.pg_namespace AS namespace ON namespace.oid = relation.relnamespace "
                "WHERE namespace.nspname = 'public')"
            ))
        if not empty:
            raise ValueError("Restore target must be an empty database")
    finally:
        engine.dispose()
    run_postgres_binary(binary_directory, "pg_restore", [
        "--exit-on-error", "--single-transaction", "--no-owner", "--no-privileges",
        "--dbname", target.db_name, str(archive.resolve()),
    ], target)
