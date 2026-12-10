
import torch

from evalarena.llm.tokenizer import SimpleTokenizer
from evalarena.llm.embeddings import TokenEmbedding
from evalarena.llm.attention import ScaledDotProductAttention


def main():

    # Make random values reproducible.
    torch.manual_seed(42)

    # Create our tokenizer.
    tokenizer = SimpleTokenizer()

    # Learn vocabulary from example sentences.
    tokenizer.fit([
        "I love artificial intelligence",
        "Python is powerful",
        "AI is the future",
    ])

    # Create our embedding layer.
    embedding = TokenEmbedding(
        vocab_size=tokenizer.vocab_size(),
        embedding_dim=8,
    )

    # Create our attention mechanism.
    attention = ScaledDotProductAttention()

    # Choose an example sentence.
    sentence = "I love artificial intelligence"

    # Convert text into token IDs.
    token_ids = tokenizer.encode(sentence)

    # Add a batch dimension.
    tokens = torch.tensor(
        [token_ids],
        dtype=torch.long,
    )

    with torch.no_grad():

        # Convert token IDs into vectors.
        vectors = embedding(tokens)

        # Use the same vectors as query, key and value.
        query = vectors
        key = vectors
        value = vectors

        # Calculate attention.
        output, weights = attention(
            query,
            key,
            value,
        )

    # Display the results.
    print("Sentence:", sentence)

    print("Token IDs:", token_ids)

    print("\nEmbedding shape:", vectors.shape)

    print("\nAttention weights:")
    print(weights)

    print("\nAttention output:")
    print(output)

    print("\nOutput shape:", output.shape)

    print("Weights shape:", weights.shape)


if __name__ == "__main__":
    main()
