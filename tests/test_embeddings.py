
import math

import pytest
import torch

from evalarena.llm.embeddings import TokenEmbedding


# Create a fresh embedding model for each test.
@pytest.fixture
def model():

    torch.manual_seed(42)

    return TokenEmbedding(
        vocab_size=20,
        embedding_dim=8,
    )


# Check that the model was created correctly.
def test_model_creation(model):

    assert isinstance(model, torch.nn.Module)


# Check vocabulary size.
def test_vocab_size(model):

    assert model.vocab_size == 20


# Check embedding dimensions.
def test_embedding_dim(model):

    assert model.embedding_dim == 8


# Check the embedding table shape.
def test_embedding_weights(model):

    assert model.embedding.weight.shape == (20, 8)


# Check a single sequence of tokens.
def test_forward_single_sequence(model):

    tokens = torch.tensor([2, 3, 4])

    output = model(tokens)

    assert output.shape == (3, 8)


# Check multiple sequences at once.
def test_forward_batch(model):

    tokens = torch.tensor([
        [2, 3, 4],
        [5, 6, 7],
    ])

    output = model(tokens)

    assert output.shape == (2, 3, 8)


# Check a single token embedding.
def test_get_embedding(model):

    vector = model.get_embedding(2)

    assert vector.shape == (8,)


# Check that the padding vector contains zeros.
def test_padding_embedding(model):

    vector = model.get_embedding(0)

    assert torch.all(vector == 0)


# Check that repeated tokens have identical vectors.
def test_repeated_tokens(model):

    output = model(torch.tensor([2, 2]))

    assert torch.equal(output[0], output[1])


# Check that a token is similar to itself.
def test_self_similarity(model):

    score = model.similarity(2, 2)

    assert score == pytest.approx(1.0)


# Check the similarity score range.
def test_similarity_range(model):

    score = model.similarity(2, 3)

    assert math.isfinite(score)
    assert -1.000001 <= score <= 1.000001


# Check that similarity works in both directions.
def test_similarity_symmetry(model):

    first = model.similarity(2, 3)
    second = model.similarity(3, 2)

    assert first == pytest.approx(second)


# Check the number of embedding parameters.
def test_parameter_count(model):

    assert model.count_parameters() == 160


# Check that embeddings can calculate gradients.
def test_gradients(model):

    tokens = torch.tensor([2, 3, 4])

    output = model(tokens)

    loss = output.sum()

    loss.backward()

    assert model.embedding.weight.grad is not None


# Check that training updates embedding values.
def test_training_updates_embeddings(model):

    old_weights = model.embedding.weight.detach().clone()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.1,
    )

    optimizer.zero_grad()

    output = model(torch.tensor([2, 3, 4]))

    loss = output.sum()

    loss.backward()

    optimizer.step()

    assert not torch.equal(
        old_weights,
        model.embedding.weight,
    )


# Check that padding does not receive gradients.
def test_padding_gradient(model):

    output = model(torch.tensor([0, 2, 3]))

    output.sum().backward()

    gradient = model.embedding.weight.grad[0]

    assert torch.all(gradient == 0)


# Check invalid model settings.
@pytest.mark.parametrize(
    "kwargs",
    [
        {"vocab_size": 0},
        {"vocab_size": -1},
        {"vocab_size": 20, "embedding_dim": 0},
        {"vocab_size": 20, "embedding_dim": -1},
        {"vocab_size": 20, "padding_idx": 20},
        {"vocab_size": 20, "padding_idx": -1},
    ],
)
def test_invalid_settings(kwargs):

    with pytest.raises(ValueError):
        TokenEmbedding(**kwargs)


# Check invalid token IDs.
@pytest.mark.parametrize("token_id", [-1, 20, 100])
def test_invalid_token_id(model, token_id):

    with pytest.raises(ValueError):
        model.get_embedding(token_id)
