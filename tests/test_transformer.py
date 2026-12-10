
import pytest
import torch

from evalarena.llm.positional_embedding import PositionalEmbedding
from evalarena.llm.feed_forward import FeedForwardNetwork
from evalarena.llm.transformer_block import TransformerBlock
from evalarena.llm.transformer import MiniTransformer


# Create a fresh Transformer.
@pytest.fixture
def model():

    torch.manual_seed(42)

    return MiniTransformer(
        vocab_size=50,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        max_sequence_length=32,
        dropout=0.0,
    )


# Create example token IDs.
@pytest.fixture
def tokens():

    return torch.tensor([
        [2, 3, 4, 5],
        [6, 7, 8, 9],
    ], dtype=torch.long)


# Check positional embedding shape.
def test_position_shape():

    layer = PositionalEmbedding(32, 16)

    output = layer(torch.zeros(2, 4, 16))

    assert output.shape == (2, 4, 16)


# Check that positions have different vectors.
def test_different_positions():

    layer = PositionalEmbedding(32, 16)

    output = layer(torch.zeros(1, 4, 16))

    assert not torch.allclose(
        output[:, 0],
        output[:, 1],
    )


# Check invalid sequence length.
def test_position_length():

    layer = PositionalEmbedding(4, 16)

    with pytest.raises(ValueError):
        layer(torch.zeros(1, 5, 16))


# Check feed-forward output shape.
def test_feed_forward_shape():

    network = FeedForwardNetwork(16)

    output = network(torch.randn(2, 4, 16))

    assert output.shape == (2, 4, 16)


# Check feed-forward gradients.
def test_feed_forward_gradients():

    network = FeedForwardNetwork(16)

    output = network(torch.randn(2, 4, 16))

    output.square().mean().backward()

    for parameter in network.parameters():
        assert parameter.grad is not None


# Check Transformer block output.
def test_transformer_block():

    block = TransformerBlock(
        embedding_dim=16,
        num_heads=4,
    )

    output, weights = block(
        torch.randn(2, 4, 16)
    )

    assert output.shape == (2, 4, 16)
    assert weights.shape == (2, 4, 4, 4)


# Check model creation.
def test_model_creation(model):

    assert isinstance(model, torch.nn.Module)


# Check the number of blocks.
def test_number_of_layers(model):

    assert len(model.blocks) == 2


# Check the language model output shape.
def test_output_shape(model, tokens):

    logits = model(tokens)

    assert logits.shape == (2, 4, 50)


# Check that predictions contain valid numbers.
def test_finite_output(model, tokens):

    logits = model(tokens)

    assert torch.isfinite(logits).all()


# Check attention weights from every block.
def test_attention_output(model, tokens):

    logits, weights = model(
        tokens,
        return_attention=True,
    )

    assert len(weights) == 2

    for layer_weights in weights:

        assert layer_weights.shape == (2, 4, 4, 4)


# Check that future tokens are blocked.
def test_causal_mask(model, tokens):

    _, weights = model(
        tokens,
        return_attention=True,
    )

    future_mask = torch.triu(
        torch.ones(4, 4, dtype=torch.bool),
        diagonal=1,
    )

    for layer_weights in weights:

        assert torch.all(
            layer_weights.masked_select(future_mask) == 0
        )


# Check that future tokens cannot affect past outputs.
def test_causal_independence(model, tokens):

    model.eval()

    changed_tokens = tokens.clone()

    changed_tokens[:, -1] = 20

    with torch.no_grad():

        first = model(tokens)

        second = model(changed_tokens)

    assert torch.allclose(
        first[:, :-1],
        second[:, :-1],
        atol=1e-6,
    )


# Check that padding receives no attention.
def test_padding_attention(model):

    tokens = torch.tensor([
        [2, 3, 0, 0],
    ])

    _, weights = model(
        tokens,
        return_attention=True,
    )

    for layer_weights in weights:

        assert torch.all(
            layer_weights[..., 2:] == 0
        )


# Check that padding logits are zero.
def test_padding_output(model):

    tokens = torch.tensor([
        [2, 3, 0, 0],
    ])

    logits = model(tokens)

    assert torch.all(logits[:, 2:] == 0)


# Check completely padded input.
def test_all_padding(model):

    tokens = torch.zeros(
        2, 4, dtype=torch.long
    )

    logits, weights = model(
        tokens,
        return_attention=True,
    )

    assert torch.isfinite(logits).all()
    assert torch.all(logits == 0)

    for layer_weights in weights:
        assert torch.all(layer_weights == 0)


# Check that extra right padding changes nothing.
def test_padding_independence(model):

    model.eval()

    first = torch.tensor([[2, 3]])
    second = torch.tensor([[2, 3, 0, 0]])

    with torch.no_grad():

        first_output = model(first)

        second_output = model(second)

    assert torch.allclose(
        first_output,
        second_output[:, :2],
        atol=1e-6,
    )


# Check that probabilities add up to one.
def test_probabilities(model, tokens):

    logits = model(tokens)

    probabilities = torch.softmax(
        logits,
        dim=-1,
    )

    sums = probabilities.sum(dim=-1)

    assert torch.allclose(
        sums,
        torch.ones_like(sums),
    )


# Check that gradients reach the model parameters.
def test_gradients(model, tokens):

    logits = model(tokens)

    loss = logits.square().mean()

    loss.backward()

    for parameter in model.parameters():

        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


# Check that next-token training works.
def test_training_step(model, tokens):

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    loss_function = torch.nn.CrossEntropyLoss(
        ignore_index=0,
    )

    # Predict each next token.
    inputs = tokens[:, :-1]
    targets = tokens[:, 1:]

    old_weights = (
        model.output_layer.weight
        .detach()
        .clone()
    )

    optimizer.zero_grad()

    logits = model(inputs)

    loss = loss_function(
        logits.reshape(-1, model.vocab_size),
        targets.reshape(-1),
    )

    loss.backward()

    optimizer.step()

    assert torch.isfinite(loss)

    assert not torch.equal(
        old_weights,
        model.output_layer.weight,
    )


# Check that the parameter count is correct.
def test_parameter_count(model):

    assert model.count_parameters() == 8754


# Check different numbers of Transformer blocks.
@pytest.mark.parametrize("num_layers", [1, 2, 4])
def test_different_layer_counts(num_layers):

    model = MiniTransformer(
        vocab_size=50,
        embedding_dim=16,
        num_heads=4,
        num_layers=num_layers,
    )

    assert len(model.blocks) == num_layers


# Check invalid model settings.
@pytest.mark.parametrize(
    "kwargs",
    [
        {"vocab_size": 0},
        {"vocab_size": 50, "num_layers": 0},
        {"vocab_size": 50, "num_heads": 0},
        {"vocab_size": 50, "embedding_dim": 15},
        {"vocab_size": 50, "max_sequence_length": 0},
        {"vocab_size": 50, "dropout": 1.0},
    ],
)
def test_invalid_settings(kwargs):

    with pytest.raises(ValueError):
        MiniTransformer(**kwargs)


# Check invalid input shape.
def test_invalid_input_shape(model):

    with pytest.raises(ValueError):
        model(torch.tensor([2, 3, 4]))


# Check sequences that are too long.
def test_sequence_too_long(model):

    tokens = torch.ones(
        1, 33, dtype=torch.long
    )

    with pytest.raises(ValueError):
        model(tokens)


# Check empty sequences.
def test_empty_sequence(model):

    tokens = torch.empty(
        1, 0, dtype=torch.long
    )

    with pytest.raises(ValueError):
        model(tokens)


# Check invalid token data type.
def test_invalid_dtype(model):

    with pytest.raises(ValueError):
        model(torch.randn(2, 4))


# Check deterministic evaluation.
def test_evaluation_mode(model, tokens):

    model.eval()

    with torch.no_grad():

        first = model(tokens)

        second = model(tokens)

    assert torch.equal(first, second)
