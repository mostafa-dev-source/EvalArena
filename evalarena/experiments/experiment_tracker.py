
import json
import uuid
from datetime import datetime
from pathlib import Path


def save_experiment(
    model_name,
    dataset_name,
    accuracy,
    parameters,
    training_time=None,
    inference_time=None,
    *,
    directory="experiments",
):
    experiment_dir = Path(directory)
    experiment_dir.mkdir(parents=True, exist_ok=True)

    for attempt in range(5):
        experiment_id = uuid.uuid4().hex

        experiment_data = {
            "experiment_id": experiment_id,
            "model": model_name,
            "dataset": dataset_name,
            "parameters": parameters,
            "accuracy": accuracy,
            "training_time": training_time,
            "inference_time": inference_time,
            "timestamp": datetime.now().isoformat()
        }

        file_path = experiment_dir / f"{experiment_id}.json"

        try:
            with open(file_path, "x", encoding="utf-8") as f:
                json.dump(experiment_data, f, indent=4)

            return str(file_path)

        except FileExistsError:
            continue

    raise RuntimeError(
        "Could not create a unique experiment file after 5 attempts"
    )
