
import json

from evalarena.api.schemas.llm import (
    FineTuningRequest,
)

from evalarena.api.services.fine_tuning_service import (
    FineTuningService,
)


def main():

    service = FineTuningService()

    request = FineTuningRequest(
        epochs=1,
        batch_size=1,
        learning_rate=0.0001,
        num_layers=1,
        max_length=32,
    )

    result = service.fine_tune(request)

    print("\n=== EvalArena Fine-Tuning ===")

    print(json.dumps(
        result,
        indent=4,
    ))


if __name__ == "__main__":
    main()
