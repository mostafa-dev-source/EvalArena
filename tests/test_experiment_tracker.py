
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evalarena.experiments.experiment_tracker import save_experiment


def test_save_experiment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    path = save_experiment(
        model_name="LogisticRegression",
        dataset_name="Iris",
        accuracy=0.95,
        parameters={"max_iter": 1000}
    )

    file_path = Path(path)

    assert file_path.exists()
    assert file_path.parent == Path("experiments")

    with file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["model"] == "LogisticRegression"
    assert data["dataset"] == "Iris"
    assert data["accuracy"] == pytest.approx(0.95)
    assert data["parameters"] == {"max_iter": 1000}
    assert isinstance(data["experiment_id"], str)
    assert data["experiment_id"]
    assert isinstance(data["timestamp"], str)
    assert data["timestamp"]


def test_unique_experiment_ids(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    path1 = Path(save_experiment("ModelA", "Iris", 0.90, {}))
    path2 = Path(save_experiment("ModelA", "Iris", 0.95, {}))

    assert path1 != path2
    assert path1.exists()
    assert path2.exists()

    with path1.open("r", encoding="utf-8") as f:
        data1 = json.load(f)

    with path2.open("r", encoding="utf-8") as f:
        data2 = json.load(f)

    assert data1["experiment_id"] != data2["experiment_id"]


def test_collision_recovery(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    experiment_dir = Path("experiments")
    experiment_dir.mkdir()

    existing_file = experiment_dir / "existing.json"
    existing_file.write_text("original", encoding="utf-8")

    ids = iter(["existing", "new"])

    monkeypatch.setattr(
        "evalarena.experiments.experiment_tracker.uuid.uuid4",
        lambda: SimpleNamespace(hex=next(ids))
    )

    path = Path(
        save_experiment("ModelA", "Iris", 0.95, {})
    )

    assert path == Path("experiments") / "new.json"
    assert path.exists()
    assert existing_file.read_text(encoding="utf-8") == "original"

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["experiment_id"] == "new"


def test_max_retries(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    experiment_dir = Path("experiments")
    experiment_dir.mkdir()

    existing_file = experiment_dir / "duplicate.json"
    existing_file.write_text("original", encoding="utf-8")

    monkeypatch.setattr(
        "evalarena.experiments.experiment_tracker.uuid.uuid4",
        lambda: SimpleNamespace(hex="duplicate")
    )

    with pytest.raises(RuntimeError):
        save_experiment("ModelA", "Iris", 0.95, {})

    assert existing_file.read_text(encoding="utf-8") == "original"


def test_save_performance_metrics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    path = Path(
        save_experiment(
            model_name="RandomForest",
            dataset_name="Iris",
            accuracy=0.95,
            parameters={"n_estimators": 100},
            training_time=0.12,
            inference_time=0.003
        )
    )

    assert path.exists()

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["model"] == "RandomForest"
    assert data["dataset"] == "Iris"
    assert data["accuracy"] == pytest.approx(0.95)
    assert data["training_time"] == pytest.approx(0.12)
    assert data["inference_time"] == pytest.approx(0.003)
    assert data["parameters"] == {"n_estimators": 100}


def test_default_performance_metrics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    path = Path(
        save_experiment(
            model_name="DecisionTree",
            dataset_name="Iris",
            accuracy=0.90,
            parameters={}
        )
    )

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["training_time"] is None
    assert data["inference_time"] is None
