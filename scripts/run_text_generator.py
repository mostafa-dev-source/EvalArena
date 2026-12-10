
from evalarena.llm.pretrained_model import PretrainedLanguageModel
from evalarena.llm.text_generator import TextGenerator


def main():

    print("=== EvalArena Text Generation ===")

    # Load the pretrained model.
    pretrained = PretrainedLanguageModel(
        model_name="distilbert/distilgpt2",
        device="cpu",
    )

    pretrained.load()

    # Create the text generator.
    generator = TextGenerator(pretrained)

    # Choose a prompt.
    prompt = "Artificial intelligence is"

    print("\nPrompt:", prompt)

    # Compare all generation strategies.
    results = generator.compare_strategies(
        prompt=prompt,
        max_new_tokens=30,
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        seed=42,
    )

    # Display every generation result.
    for result in results:

        print("\n" + "=" * 50)

        print("Strategy:", result["strategy"])

        print("\nGenerated text:")
        print(result["full_text"])

        print(
            "\nInput tokens:",
            result["input_tokens"],
        )

        print(
            "Generated tokens:",
            result["generated_tokens"],
        )

        print(
            "Generation time:",
            f'{result["generation_time"]:.4f}s',
        )

        print(
            "Tokens per second:",
            f'{result["tokens_per_second"]:.2f}',
        )

    # Rank strategies by generation speed.
    ranked = sorted(
        results,
        key=lambda result: result["tokens_per_second"],
        reverse=True,
    )

    print("\n=== Generation Speed Leaderboard ===")

    for position, result in enumerate(ranked, start=1):

        print(
            f'{position}. {result["strategy"]}: '
            f'{result["tokens_per_second"]:.2f} tokens/s'
        )


if __name__ == "__main__":
    main()
