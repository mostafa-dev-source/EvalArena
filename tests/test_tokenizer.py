
import pytest

from evalarena.llm.tokenizer import SimpleTokenizer


# Create a tokenizer for each test.
@pytest.fixture
def tokenizer():

    tokenizer = SimpleTokenizer()

    tokenizer.fit([
        "I love AI",
        "AI is powerful",
        "Python is fun",
    ])

    return tokenizer


# Check special tokens.
def test_special_tokens(tokenizer):

    assert tokenizer.vocab["<PAD>"] == 0
    assert tokenizer.vocab["<UNK>"] == 1


# Check that text is split correctly.
def test_tokenize(tokenizer):

    result = tokenizer.tokenize("I love AI")

    assert result == ["i", "love", "ai"]


# Check punctuation handling.
def test_punctuation(tokenizer):

    result = tokenizer.tokenize("Hello, world!")

    assert result == ["hello", ",", "world", "!"]


# Check lowercase conversion.
def test_lowercase(tokenizer):

    assert tokenizer.tokenize("HELLO") == ["hello"]


# Check that vocabulary is learned.
def test_fit(tokenizer):

    assert "python" in tokenizer.vocab
    assert "ai" in tokenizer.vocab


# Check text-to-number conversion.
def test_encode(tokenizer):

    result = tokenizer.encode("I love AI")

    assert result == [2, 3, 4]


# Check unknown words.
def test_unknown_token(tokenizer):

    assert tokenizer.encode("unknownword") == [1]


# Check number-to-text conversion.
def test_decode(tokenizer):

    assert tokenizer.decode([2, 3, 4]) == "i love ai"


# Check encoding and decoding together.
def test_round_trip(tokenizer):

    text = "Python is fun"

    encoded = tokenizer.encode(text)

    decoded = tokenizer.decode(encoded)

    assert decoded == text.lower()


# Check vocabulary size.
def test_vocab_size(tokenizer):

    assert tokenizer.vocab_size() == 9


# Check that repeated words are not duplicated.
def test_duplicate_tokens(tokenizer):

    old_size = tokenizer.vocab_size()

    tokenizer.fit(["AI AI AI"])

    assert tokenizer.vocab_size() == old_size


# Check padding.
def test_padding(tokenizer):

    assert tokenizer.pad([2, 3], 5) == [
        2, 3, 0, 0, 0
    ]


# Check sequence truncation.
def test_truncation(tokenizer):

    assert tokenizer.pad([2, 3, 4], 2) == [2, 3]


# Check empty text.
def test_empty_text(tokenizer):

    assert tokenizer.encode("") == []


# Check invalid padding length.
def test_invalid_padding(tokenizer):

    with pytest.raises(ValueError):

        tokenizer.pad([2, 3], -1)


# Check unknown token IDs.
def test_unknown_id(tokenizer):

    assert tokenizer.decode([999]) == "<UNK>"
