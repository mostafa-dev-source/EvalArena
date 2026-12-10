
import json

import torch

from torch.utils.data import Dataset


def load_language_texts(file_path):

    # Read the JSON dataset.
    with open(file_path, "r", encoding="utf-8") as file:
        texts = json.load(file)

    # Check the dataset structure.
    if not isinstance(texts, list) or not texts:
        raise ValueError("Dataset must be a non-empty list.")

    # Check every training example.
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Invalid training text.")

    return texts


class LanguageDataset(Dataset):

    def __init__(self, texts, tokenizer, max_length=64):

        # Check the dataset.
        if not texts:
            raise ValueError("Dataset cannot be empty.")

        if max_length < 2:
            raise ValueError("max_length must be at least 2.")

        # Use EOS as padding if necessary.
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        self.examples = []

        for text in texts:

            # Check the training text.
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Invalid training text.")

            # Convert text into token IDs.
            token_ids = tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length - 1,
            )

            # Add the end-of-text token.
            token_ids = [*token_ids, tokenizer.eos_token_id]

            # Calculate the required padding.
            padding_length = max_length - len(token_ids)

            attention_mask = (
                [1] * len(token_ids)
                + [0] * padding_length
            )

            input_ids = (
                token_ids
                + [tokenizer.pad_token_id] * padding_length
            )

            input_ids = torch.tensor(
                input_ids,
                dtype=torch.long,
            )

            attention_mask = torch.tensor(
                attention_mask,
                dtype=torch.long,
            )

            # Copy tokens as training targets.
            labels = input_ids.clone()

            # Ignore padding when calculating loss.
            labels[attention_mask == 0] = -100

            self.examples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            })

    def __len__(self):

        # Return the number of training examples.
        return len(self.examples)

    def __getitem__(self, index):

        # Return one training example.
        return self.examples[index]
