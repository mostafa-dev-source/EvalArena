
import torch

from evalarena.llm.tokenizer import SimpleTokenizer
from evalarena.llm.embeddings import TokenEmbedding


def main():

    # Make the random values reproducible.
    torch.manual_seed(42)

    # Create our tokenizer.
    tokenizer = SimpleTokenizer()

    # Learn vocabulary from example sentences.
    tokenizer.fit([
        "I love artificial intelligence",
        "Python is powerful",
        "AI is the future",
        "I love Python",
    ])

    # Create the embedding model.
    model = TokenEmbedding(
        vocab_size=tokenizer.vocab_size(),
        embedding_dim=8,
    )

    # Choose an example sentence.
    sentence = "I love Python"

    # Convert text into token IDs.
    token_ids = tokenizer.encode(sentence)

    # Convert IDs into a PyTorch tensor.
    tokens = torch.tensor(
        token_ids,
        dtype=torch.long,
    )

    # Convert token IDs into vectors.
    with torch.no_grad():
        embeddings = model(tokens)

    # Display the results.
    print("Original text:", sentence)

    print("Token IDs:", token_ids)

    print("\nEmbeddings:")
    print(embeddings)

    print("\nEmbedding shape:", embeddings.shape)

    print("Vocabulary size:", model.vocab_size)

    print("Total parameters:", model.count_parameters())

    # Get the IDs of two known words.
    ai_id = tokenizer.vocab["ai"]
    python_id = tokenizer.vocab["python"]

    # Compare their current vectors.
    similarity = model.similarity(ai_id, python_id)

    print("\nAI and Python similarity:", similarity)


if __name__ == "__main__":
    main()
