# Provides a command-line interface for experiment migration.

import argparse
import json

from datetime import timezone, timedelta

from evalarena.database.migration.experiment_migrator import (
    ExperimentMigrator,
)


def main():

    parser = argparse.ArgumentParser(
        description="Migrate EvalArena JSON experiments"
    )

    parser.add_argument(
        "--source",
        default="experiments",
    )

    parser.add_argument(
        "--utc-offset",
        type=float,
        required=True,
        help="Original timestamp timezone offset",
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Commit changes instead of performing a dry run",
    )

    args = parser.parse_args()

    if not -14 <= args.utc_offset <= 14:
        parser.error("Invalid UTC offset")

    legacy_timezone = timezone(
        timedelta(hours=args.utc_offset)
    )

    migrator = ExperimentMigrator(
        source_directory=args.source,
        legacy_timezone=legacy_timezone,
    )

    report = migrator.migrate(
        dry_run=not args.apply
    )

    print("=== EvalArena Migration Report ===")

    print(json.dumps(report, indent=4))

    return 1 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())