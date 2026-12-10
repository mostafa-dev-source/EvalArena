# Imports a legacy vector export into a confirmed PostgreSQL database.

import argparse
import json
from pathlib import Path
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from evalarena.database.config import get_database_settings
from evalarena.database.connection import get_session_factory
from evalarena.database.migration.vector_importer import VectorExport, import_vectors
from evalarena.database.models.auth import User


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--database", required=True, help="Confirm the configured target database name")
    parser.add_argument("--rename", action="append", default=[], metavar="SOURCE=TARGET")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run", action="store_true", help="Verify the import and roll back every change"
    )
    mode.add_argument(
        "--commit", action="store_true", help="Commit after all records and probes are verified"
    )
    ownership = parser.add_mutually_exclusive_group()
    ownership.add_argument(
        "--owner", type=UUID, help="Assign legacy agent memories to this existing user"
    )
    ownership.add_argument(
        "--local-memory", action="store_true", help="Assign memories to the local CLI namespace"
    )
    args = parser.parse_args()
    try:
        renames = dict(item.split("=", 1) for item in args.rename)
        if len(renames) != len(args.rename) or any(
            not name.strip() for pair in renames.items() for name in pair
        ):
            raise ValueError("Pass distinct, nonempty SOURCE=TARGET mappings.")
        if args.database != get_database_settings().db_name:
            raise ValueError("The confirmed database name does not match the configured target.")
        export = VectorExport.model_validate_json(args.export.read_bytes())
        with get_session_factory()() as session:
            if session.scalar(select(func.current_database())) != args.database:
                raise ValueError(
                    "PostgreSQL connected to a different database than the confirmed target."
                )
            if args.owner and session.get(User, args.owner) is None:
                raise ValueError("The requested memory owner does not exist.")
            owner = str(args.owner) if args.owner else ("" if args.local_memory else None)
            report = import_vectors(session, export, renames, memory_owner=owner)
            if args.commit:
                session.commit()
            else:
                session.rollback()
    except ValidationError as error:
        locations = ", ".join(
            ".".join(map(str, item["loc"])) for item in error.errors(include_input=False)[:5]
        )
        parser.exit(1, f"Legacy import failed validation at {locations or 'record root'}.\n")
    except (OSError, SQLAlchemyError) as error:
        parser.exit(
            1,
            f"Legacy import failed ({type(error).__name__}). Check file access and the target schema.\n",
        )
    except ValueError as error:
        parser.exit(1, f"Legacy import failed: {error}\n")
    print(json.dumps({"mode": "committed" if args.commit else "rolled back", "collections": report}))


if __name__ == "__main__":
    main()
