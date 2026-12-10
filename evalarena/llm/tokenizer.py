
import re


class SimpleTokenizer:

    def __init__(self):
        # Special tokens used by the tokenizer.
        self.vocab = {
            "<PAD>": 0,
            "<UNK>": 1,
        }

        # Reverse dictionary for decoding numbers.
        self.inverse_vocab = {
            0: "<PAD>",
            1: "<UNK>",
        }

    def tokenize(self, text):
        # Convert text to lowercase.
        text = text.lower()

        # Split text into words and punctuation.
        return re.findall(r"\w+|[^\w\s]", text)

    def fit(self, texts):
        # Learn vocabulary from training texts.
        for text in texts:

            tokens = self.tokenize(text)

            for token in tokens:

                # Add new tokens to the vocabulary.
                if token not in self.vocab:

                    token_id = len(self.vocab)

                    self.vocab[token] = token_id

                    self.inverse_vocab[token_id] = token

        return self

    def encode(self, text):
        # Split text into tokens.
        tokens = self.tokenize(text)

        # Convert tokens into numbers.
        # Unknown tokens receive ID 1.
        return [
            self.vocab.get(token, self.vocab["<UNK>"])
            for token in tokens
        ]

    def decode(self, token_ids):
        # Convert numbers back into tokens.
        tokens = [
            self.inverse_vocab.get(token_id, "<UNK>")
            for token_id in token_ids
        ]

        # Join tokens into text.
        return " ".join(tokens)

    def vocab_size(self):
        # Return the number of known tokens.
        return len(self.vocab)

    def pad(self, token_ids, max_length):
        # Reject invalid sequence lengths.
        if max_length < 0:
            raise ValueError("max_length cannot be negative.")

        # Shorten sequences that are too long.
        token_ids = list(token_ids[:max_length])

        # Add padding to shorter sequences.
        padding_length = max_length - len(token_ids)

        return token_ids + [self.vocab["<PAD>"]] * padding_length
