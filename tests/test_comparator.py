
import json

from evalarena.experiments.comparator import load_experiments


def test_load_experiments(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    # Create experiments folder
    experiment_dir = tmp_path / "experiments"
    experiment_dir.mkdir()

    # Create a fake experiment
    experiment = {
        "model": "LogisticRegression",
        "dataset": "Iris",
        "accuracy": 0.95
    }

    file_path = experiment_dir / "test.json"

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(experiment, f)

    # Load experiments
    results = load_experiments()

    # Verify the result
    assert len(results) == 1
    assert results[0] == experiment


def test_load_experiments_missing_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    results = load_experiments()

    assert results == []


from evalarena.experiments.comparator import rank_models


def test_rank_models():
    experiments = [
        {"model": "ModelA", "accuracy": 0.85},
        {"model": "ModelB", "accuracy": 0.95},
        {"model": "ModelC", "accuracy": 0.90}
    ]

    ranked = rank_models(experiments)

    assert ranked[0]["model"] == "ModelB"
    assert ranked[1]["model"] == "ModelC"
    assert ranked[2]["model"] == "ModelA"

