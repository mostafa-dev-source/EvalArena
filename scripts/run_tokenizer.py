
from evalarena.llm.tokenizer import SimpleTokenizer


def main():

    # Create our tokenizer.
    tokenizer = SimpleTokenizer()

    # Provide training sentences.
    texts = [
        "I love artificial intelligence",
        "Python is powerful",
        "AI is the future",
        "I love Python",
    ]

    # Learn the vocabulary.
    tokenizer.fit(texts)

    # Choose a sentence to encode.
    sentence = "I love Python"

    # Convert text into numbers.
    encoded = tokenizer.encode(sentence)

    # Convert numbers back into text.
    decoded = tokenizer.decode(encoded)

    # Make the sequence length equal to eight.
    padded = tokenizer.pad(encoded, 8)

    # Display the results.
    print("Original text:", sentence)
    print("Tokens:", tokenizer.tokenize(sentence))
    print("Encoded:", encoded)
    print("Decoded:", decoded)
    print("Padded:", padded)
    print("Vocabulary size:", tokenizer.vocab_size())
    print("Vocabulary:", tokenizer.vocab)


if __name__ == "__main__":
    main()
