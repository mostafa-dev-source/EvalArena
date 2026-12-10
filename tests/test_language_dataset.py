
import json

import pytest
import torch

from evalarena.data.language_dataset import (
    LanguageDataset,
    load_language_texts,
)


# Create a small tokenizer for testing.
class FakeTokenizer:

    eos_token_id = 1
    pad_token_id = 0

    def encode(self, text, **kwargs):

        tokens = [2] * len(text.split())

        return tokens[:kwargs["max_length"]]


@pytest.fixture
def tokenizer():

    return FakeTokenizer()


@pytest.fixture
def dataset(tokenizer):

    return LanguageDataset(
        ["EvalArena tests models", "AI learns patterns"],
        tokenizer,
        max_length=8,
    )


# Check dataset size.
def test_dataset_length(dataset):

    assert len(dataset) == 2


# Check returned fields.
def test_dataset_structure(dataset):

    assert set(dataset[0]) == {
        "input_ids",
        "attention_mask",
        "labels",
    }


# Check tensor shapes.
def test_tensor_shapes(dataset):

    for value in dataset[0].values():
        assert value.shape == (8,)


# Check tensor data types.
def test_tensor_dtype(dataset):

    for value in dataset[0].values():
        assert value.dtype == torch.long


# Check padding.
def test_padding(dataset):

    assert dataset[0]["input_ids"].tolist() == [
        2, 2, 2, 1, 0, 0, 0, 0
    ]


# Check the attention mask.
def test_attention_mask(dataset):

    assert dataset[0]["attention_mask"].tolist() == [
        1, 1, 1, 1, 0, 0, 0, 0
    ]


# Check ignored padding labels.
def test_padding_labels(dataset):

    assert dataset[0]["labels"].tolist() == [
        2, 2, 2, 1, -100, -100, -100, -100
    ]


# Check valid labels.
def test_valid_labels(dataset):

    example = dataset[0]

    mask = example["attention_mask"] == 1

    assert torch.equal(
        example["labels"][mask],
        example["input_ids"][mask],
    )


# Check truncation.
def test_truncation(tokenizer):

    dataset = LanguageDataset(
        ["one two three four five six"],
        tokenizer,
        max_length=4,
    )

    assert dataset[0]["input_ids"].tolist() == [
        2, 2, 2, 1
    ]


# Check empty datasets.
def test_empty_dataset(tokenizer):

    with pytest.raises(ValueError):
        LanguageDataset([], tokenizer)


# Check invalid training examples.
@pytest.mark.parametrize("text", ["", " ", None, 123])
def test_invalid_text(tokenizer, text):

    with pytest.raises(ValueError):
        LanguageDataset([text], tokenizer)


# Check invalid sequence lengths.
@pytest.mark.parametrize("length", [0, 1, -1])
def test_invalid_length(tokenizer, length):

    with pytest.raises(ValueError):
        LanguageDataset(
            ["Hello"],
            tokenizer,
            max_length=length,
        )


# Check JSON dataset loading.
def test_load_json(tmp_path):

    path = tmp_path / "dataset.json"

    texts = ["EvalArena", "Machine learning"]

    path.write_text(
        json.dumps(texts),
        encoding="utf-8",
    )

    assert load_language_texts(path) == texts


# Check invalid JSON dataset contents.
@pytest.mark.parametrize(
    "data",
    [[], {}, "Hello", [123], [""]],
)
def test_invalid_json_dataset(tmp_path, data):

    path = tmp_path / "dataset.json"

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_language_texts(path)


# Check missing dataset files.
def test_missing_file(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_language_texts(
            tmp_path / "missing.json"
        )
