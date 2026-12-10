
import json
from pathlib import Path


def load_experiments(directory="experiments"):
    experiment_dir = Path(directory)
    experiments = []

    # TODO 1: If the folder doesn't exist,
    # return an empty list
    if not experiment_dir.exists():
        return experiments

    # TODO 2: Find all .json files
    json_files = sorted(experiment_dir.glob("*.json"))

    # TODO 3: Open each file and read its JSON
    for json_file in json_files:
        with open(json_file, "r", encoding="utf-8") as f:
            experiment_data = json.load(f)
    # TODO 4: Add the experiment to the list
        experiments.append(experiment_data)
    # TODO 5: Return all experiments
    return experiments


def rank_models(experiments):
    ranked = sorted(
        experiments,
        key=lambda experiment: experiment["accuracy"],
        reverse=True
    )

    return ranked
