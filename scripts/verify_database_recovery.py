# Creates a PostgreSQL backup and optionally proves a byte-level row digest match after restore.

import argparse
import json
from pathlib import Path

from pydantic import SecretStr

from evalarena.database.backup import create_backup, database_snapshot, restore_backup
from evalarena.database.config import get_database_settings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--restore-database")
    parser.add_argument("--restore-host", default="127.0.0.1")
    parser.add_argument("--restore-port", type=int)
    parser.add_argument("--restore-user")
    parser.add_argument("--restore-password-file", type=Path)
    arguments = parser.parse_args()
    source = get_database_settings()
    if arguments.restore_database and not all((
        arguments.restore_port, arguments.restore_user, arguments.restore_password_file,
    )):
        parser.error("Supply the isolated restore port, user and password file")
    source_snapshot = database_snapshot(source) if arguments.restore_database else None
    create_backup(source, arguments.bin, arguments.archive)
    if source_snapshot is None:
        print("Archive inventory verified")
        return 0
    destination_password = arguments.restore_password_file.read_text(encoding="utf-8").strip()
    target = source.model_copy(update={
        "db_host": arguments.restore_host, "db_port": arguments.restore_port,
        "db_name": arguments.restore_database, "db_user": arguments.restore_user,
        "db_password": SecretStr(destination_password),
    })
    restore_backup(source, target, arguments.bin, arguments.archive)
    restored_snapshot = database_snapshot(target)
    if source_snapshot != restored_snapshot:
        raise RuntimeError("Restored data or schema revision differs from the source snapshot")
    print(json.dumps({"verified": True, "snapshot": restored_snapshot}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
