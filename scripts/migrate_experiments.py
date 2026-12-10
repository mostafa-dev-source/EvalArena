# Validates, previews, imports or verifies historical experiment files.

import argparse
from datetime import timedelta, timezone
import json
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from evalarena.database.migration.experiment_migrator import ExperimentMigrator, HistoricalConflict


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="experiments")
    timezones = parser.add_mutually_exclusive_group()
    timezones.add_argument("--utc-offset", type=float, help="Confirmed historical UTC offset in hours")
    timezones.add_argument("--timezone", help="Confirmed historical IANA time zone")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--apply", action="store_true", help="Commit imports")
    modes.add_argument("--verify-existing", action="store_true", help="Compare current records without writes")
    modes.add_argument("--validate-only", action="store_true", help="Validate sources without a database")
    parser.add_argument("--reconcile-timestamps", action="store_true",
                        help="Preview or apply a correction supported by original file write times")
    parser.add_argument("--previous-utc-offset", type=float, help="UTC offset used by the prior import")
    arguments = parser.parse_args()
    historical_timezone = None
    if arguments.utc_offset is not None:
        if not -14 <= arguments.utc_offset <= 14:
            parser.error("Invalid UTC offset")
        historical_timezone = timezone(timedelta(hours=arguments.utc_offset))
    elif arguments.timezone:
        try:
            historical_timezone = ZoneInfo(arguments.timezone)
        except ZoneInfoNotFoundError:
            parser.error("Unknown historical time zone")
    migrator = ExperimentMigrator(arguments.source, legacy_timezone=historical_timezone)
    if arguments.reconcile_timestamps:
        if (historical_timezone is None or arguments.previous_utc_offset is None
                or not -14 <= arguments.previous_utc_offset <= 14
                or arguments.verify_existing or arguments.validate_only):
            parser.error("Correction needs a verified timezone and the previous UTC offset")
        previous_offset = timezone(timedelta(hours=arguments.previous_utc_offset))
        try:
            report = migrator.reconcile_timestamps(previous_offset, dry_run=not arguments.apply)
        except HistoricalConflict as error:
            print(json.dumps({"failed": 1, "reason": str(error)}))
            return 1
        print(json.dumps(report, indent=2))
        return 0
    if arguments.previous_utc_offset is not None:
        parser.error("--previous-utc-offset is only used for timestamp correction")
    report = migrator.migrate(
        dry_run=not arguments.apply, verify_existing=arguments.verify_existing, validate_only=arguments.validate_only,
    )
    print(json.dumps(report, indent=2))
    return int(bool(report["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
