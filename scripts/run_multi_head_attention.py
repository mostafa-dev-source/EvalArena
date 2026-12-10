
import torch

from evalarena.llm.tokenizer import SimpleTokenizer
from evalarena.llm.embeddings import TokenEmbedding
from evalarena.llm.multi_head_attention import MultiHeadAttention


def main():

    # Make random values reproducible.
    torch.manual_seed(42)

    # Create the tokenizer.
    tokenizer = SimpleTokenizer()

    # Learn the vocabulary.
    tokenizer.fit([
        "I love learning AI",
        "Python is powerful",
        "AI is the future",
    ])

    # Create the embedding layer.
    embedding = TokenEmbedding(
        vocab_size=tokenizer.vocab_size(),
        embedding_dim=16,
    )

    # Create four attention heads.
    attention = MultiHeadAttention(
        embedding_dim=16,
        num_heads=4,
    )

    # Choose an example sentence.
    sentence = "I love learning AI"

    # Convert text into token IDs.
    token_ids = tokenizer.encode(sentence)

    # Convert IDs into a tensor.
    tokens = torch.tensor(
        [token_ids],
        dtype=torch.long,
    )

    # Create a causal mask.
    mask = attention.create_causal_mask(
        sequence_length=len(token_ids),
        device=tokens.device,
    )

    with torch.no_grad():

        # Convert tokens into embedding vectors.
        vectors = embedding(tokens)

        # Calculate multi-head attention.
        output, weights = attention(
            vectors,
            mask=mask,
        )

    # Display model information.
    print("Sentence:", sentence)

    print("Token IDs:", token_ids)

    print("Embedding shape:", vectors.shape)

    print("Number of heads:", attention.num_heads)

    print("Head dimension:", attention.head_dim)

    print("Output shape:", output.shape)

    print("Weights shape:", weights.shape)

    print(
        "Trainable parameters:",
        attention.count_parameters(),
    )

    # Display each attention head separately.
    for head in range(attention.num_heads):

        print(f"\nAttention Head {head + 1}:")

        print(weights[0, head])


if __name__ == "__main__":
    main()
