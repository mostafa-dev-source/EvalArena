
from sklearn.model_selection import train_test_split

from evalarena.data.language_dataset import (
    LanguageDataset,
    load_language_texts,
)

from evalarena.llm.pretrained_model import (
    PretrainedLanguageModel,
)

from evalarena.llm.text_generator import TextGenerator

from evalarena.llm.fine_tuner import (
    LanguageModelFineTuner,
)


def main():

    print("=== EvalArena LLM Fine-Tuning ===")

    # Load the pretrained language model.
    pretrained = PretrainedLanguageModel(
        model_name="distilbert/distilgpt2",
        device="cpu",
    )

    pretrained.load()

    # Load the custom training texts.
    texts = load_language_texts(
        "datasets/evalarena_training.json"
    )

    # Separate training and validation examples.
    train_texts, validation_texts = train_test_split(
        texts,
        test_size=0.25,
        random_state=42,
    )

    # Prepare the training dataset.
    train_dataset = LanguageDataset(
        train_texts,
        pretrained.tokenizer,
        max_length=32,
    )

    # Prepare the validation dataset.
    validation_dataset = LanguageDataset(
        validation_texts,
        pretrained.tokenizer,
        max_length=32,
    )

    print("\nTraining examples:", len(train_dataset))

    print(
        "Validation examples:",
        len(validation_dataset),
    )

    # Create the generator and fine-tuner.
    generator = TextGenerator(pretrained)

    tuner = LanguageModelFineTuner(pretrained)

    prompt = "EvalArena is"

    # Generate text before training.
    before_text = generator.generate(
        prompt,
        max_new_tokens=20,
        strategy="greedy",
    )

    print("\n=== Before Fine-Tuning ===")
    print(before_text["full_text"])

    # Display trainable parameter information.
    info = tuner.configure_trainable_layers(1)

    print("\n=== Parameter Information ===")

    for key, value in info.items():
        print(f"{key}: {value}")

    # Train the model.
    print("\n=== Training ===")

    results = tuner.fine_tune(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        epochs=3,
        batch_size=2,
        learning_rate=0.0001,
        num_layers=1,
        seed=42,
    )

    # Generate text after training.
    after_text = generator.generate(
        prompt,
        max_new_tokens=20,
        strategy="greedy",
    )

    print("\n=== After Fine-Tuning ===")
    print(after_text["full_text"])

    # Compare validation performance.
    print("\n=== Performance Comparison ===")

    print(
        "Loss before:",
        f'{results["before"]["loss"]:.4f}',
    )

    print(
        "Loss after:",
        f'{results["after"]["loss"]:.4f}',
    )

    print(
        "Perplexity before:",
        f'{results["before"]["perplexity"]:.4f}',
    )

    print(
        "Perplexity after:",
        f'{results["after"]["perplexity"]:.4f}',
    )

    print(
        "Loss improvement:",
        f'{results["loss_improvement"]:.4f}',
    )

    print(
        "Improved:",
        results["improved"],
    )

    print(
        "Training time:",
        f'{results["training_time"]:.2f}s',
    )

    # Save the fine-tuned model.
    path = tuner.save_model(
        "checkpoints/evalarena-gpt2"
    )

    print("\nModel saved to:", path)


if __name__ == "__main__":
    main()
