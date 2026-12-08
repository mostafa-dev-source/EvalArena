# Tests session lifecycle, credential masking, and historical input validation.

from datetime import datetime, timezone
import json
from secrets import token_urlsafe
from unittest.mock import Mock
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from evalarena.database import connection
from evalarena.database.config import DatabaseSettings
from evalarena.database.migration.experiment_migrator import ExperimentMigrator, HistoricalTimezoneRequired


def test_database_settings_mask_the_password_and_validate_connection_limits():
    password = token_urlsafe()
    settings = DatabaseSettings(_env_file=None, db_password=password, db_port=55438)
    assert settings.database_url.port == 55438
    assert password not in repr(settings)
    assert password not in str(settings.database_url)
    with pytest.raises(ValidationError):
        DatabaseSettings(_env_file=None, db_password=password, db_connect_timeout=0)


@pytest.mark.parametrize("succeed", [True, False])
def test_session_scope_closes_and_commits_or_rolls_back(monkeypatch, succeed):
    database_session = Mock()
    monkeypatch.setattr(connection, "get_session_factory", lambda: lambda: database_session)
    if succeed:
        with connection.session_scope() as opened:
            assert opened is database_session
    else:
        with pytest.raises(RuntimeError), connection.session_scope():
            raise RuntimeError("Controlled rollback")
    assert database_session.commit.call_count == int(succeed)
    assert database_session.rollback.call_count == int(not succeed)
    database_session.close.assert_called_once()


@pytest.mark.parametrize("updates", [
    {"experiment_id": "invalid"},
    {"timestamp": 1_000_000},
    {"accuracy": True},
    {"accuracy": float("inf")},
    {"training_time": -1},
])
def test_historical_validation_rejects_invalid_fields(tmp_path, updates):
    record = {"experiment_id": str(uuid4()), "model": "Forest", "dataset": "Iris",
              "timestamp": "2026-02-01T11:00:00+00:00", **updates}
    source = tmp_path / "legacy.json"
    source.write_text(json.dumps(record), encoding="utf-8")
    report = ExperimentMigrator(tmp_path).migrate(validate_only=True)
    assert report["failed"] == 1


def test_historical_validation_detects_corruption_and_keeps_optional_fields_unknown(tmp_path):
    good = tmp_path / "missing-optional.json"
    good.write_text(json.dumps({"experiment_id": str(uuid4()), "model": "Tree",
                                "dataset": "Iris", "timestamp": "2026-02-01T11:00:00"}),
                    encoding="utf-8")
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    migrator = ExperimentMigrator(tmp_path)
    record, _, checksum = migrator.read_experiment(good)
    assert record.accuracy is None and record.inference_time is None and len(checksum) == 64
    assert migrator.migrate(validate_only=True)["failed"] == 1
    with pytest.raises(HistoricalTimezoneRequired):
        migrator.normalize_timestamp(record.timestamp)
    assert ExperimentMigrator(legacy_timezone=timezone.utc).normalize_timestamp(record.timestamp).tzinfo is timezone.utc


def test_ambiguous_historical_clock_time_requires_explicit_offset():
    migrator = ExperimentMigrator(legacy_timezone=ZoneInfo("America/New_York"))
    with pytest.raises(HistoricalTimezoneRequired):
        migrator.normalize_timestamp(datetime(2026, 11, 1, 1, 30))
