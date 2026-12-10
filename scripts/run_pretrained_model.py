
from evalarena.llm.pretrained_model import (
    PretrainedLanguageModel,
)


def main():

    print("=== EvalArena Pretrained Model ===")

    print("\nLoading model...")

    # Create the pretrained model wrapper.
    model = PretrainedLanguageModel(
        model_name="distilbert/distilgpt2",
        device="cpu",
    )

    # Load the tokenizer and trained parameters.
    model.load()

    # Read the model information.
    info = model.get_model_info()

    print("\n=== Model Information ===")

    for key, value in info.items():

        print(f"{key}: {value}")

    # Choose sentences for next-token prediction.
    prompts = [
        "The capital of France is",
        "Artificial intelligence is",
        "Python is a programming",
        "The sun rises in the",
        "I love learning",
    ]

    # Test every sentence.
    for prompt in prompts:

        print(f"\nInput: {prompt}")

        # Get the five most probable next tokens.
        predictions = model.predict_next_token(
            prompt,
            top_k=5,
        )

        for prediction in predictions:

            token = prediction["token"]
            probability = prediction["probability"]

            print(
                f"{token!r}: {probability:.2%}"
            )


if __name__ == "__main__":
    main()
