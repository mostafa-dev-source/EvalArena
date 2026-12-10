
import torch

from evalarena.llm.tokenizer import SimpleTokenizer
from evalarena.llm.transformer import MiniTransformer


def main():

    # Make random values reproducible.
    torch.manual_seed(42)

    # Create the tokenizer.
    tokenizer = SimpleTokenizer()

    # Learn vocabulary.
    tokenizer.fit([
        "I love learning AI",
        "Python is powerful",
        "AI is the future",
        "I love Python",
        "AI models learn from data",
    ])

    # Create our Transformer language model.
    model = MiniTransformer(
        vocab_size=tokenizer.vocab_size(),
        embedding_dim=32,
        num_heads=4,
        num_layers=2,
        max_sequence_length=128,
        dropout=0.1,
    )

    # Enable evaluation mode.
    model.eval()

    # Choose an input sentence.
    sentence = "I love learning"

    # Convert text into token IDs.
    token_ids = tokenizer.encode(sentence)

    tokens = torch.tensor(
        [token_ids],
        dtype=torch.long,
    )

    with torch.no_grad():

        # Run the Transformer.
        logits, weights = model(
            tokens,
            return_attention=True,
        )

        # Get the prediction for the next token.
        next_token_logits = logits[0, -1]

        # Convert prediction scores into probabilities.
        probabilities = torch.softmax(
            next_token_logits,
            dim=-1,
        )

        # Find the five highest-scoring tokens.
        top_probabilities, top_ids = torch.topk(
            probabilities,
            k=min(5, tokenizer.vocab_size()),
        )

    # Display model information.
    print("=== EvalArena MiniTransformer ===")

    print("\nInput:", sentence)
    print("Token IDs:", token_ids)

    print("\nVocabulary size:", model.vocab_size)
    print("Transformer blocks:", model.num_layers)
    print("Attention heads:", model.num_heads)
    print("Embedding dimension:", model.embedding_dim)
    print("Parameters:", model.count_parameters())

    print("\nInput shape:", tokens.shape)
    print("Output shape:", logits.shape)

    # Display next-token predictions.
    print("\nTop 5 predicted tokens:")

    for probability, token_id in zip(
        top_probabilities,
        top_ids,
    ):

        word = tokenizer.decode([token_id.item()])

        print(
            f"{word}: {probability.item():.2%}"
        )

    # Display attention shapes.
    for index, layer_weights in enumerate(weights):

        print(
            f"\nLayer {index + 1} attention shape:",
            layer_weights.shape,
        )

    print("\nNote: This model has not been trained.")


if __name__ == "__main__":
    main()
