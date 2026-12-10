
import pytest
import torch

from evalarena.llm.multi_head_attention import MultiHeadAttention


# Create a fresh model for each test.
@pytest.fixture
def model():

    torch.manual_seed(42)

    return MultiHeadAttention(
        embedding_dim=16,
        num_heads=4,
    )


# Create example input vectors.
@pytest.fixture
def inputs():

    torch.manual_seed(42)

    return torch.randn(2, 5, 16)


# Check model creation.
def test_model_creation(model):

    assert isinstance(model, torch.nn.Module)


# Check the number of heads.
def test_num_heads(model):

    assert model.num_heads == 4


# Check the dimension of each head.
def test_head_dimension(model):

    assert model.head_dim == 4


# Check the embedding dimension.
def test_embedding_dimension(model):

    assert model.embedding_dim == 16


# Check the shape after splitting heads.
def test_split_heads(model, inputs):

    output = model.split_heads(inputs)

    assert output.shape == (2, 4, 5, 4)


# Check the shape after combining heads.
def test_combine_heads(model):

    inputs = torch.randn(2, 4, 5, 4)

    output = model.combine_heads(inputs)

    assert output.shape == (2, 5, 16)


# Check that splitting and combining preserves values.
def test_split_combine_round_trip(model, inputs):

    split = model.split_heads(inputs)

    combined = model.combine_heads(split)

    assert torch.equal(inputs, combined)


# Check the final output shape.
def test_output_shape(model, inputs):

    output, _ = model(inputs)

    assert output.shape == (2, 5, 16)


# Check attention weights for every head.
def test_weights_shape(model, inputs):

    _, weights = model(inputs)

    assert weights.shape == (2, 4, 5, 5)


# Check that attention weights add up to one.
def test_weights_sum(model, inputs):

    _, weights = model(inputs)

    sums = weights.sum(dim=-1)

    assert torch.allclose(
        sums,
        torch.ones_like(sums),
    )


# Check that attention weights are positive or zero.
def test_positive_weights(model, inputs):

    _, weights = model(inputs)

    assert torch.all(weights >= 0)


# Check that outputs contain valid numbers.
def test_finite_values(model, inputs):

    output, weights = model(inputs)

    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()


# Check the number of trainable parameters.
def test_parameter_count(model):

    assert model.count_parameters() == 1088


# Check that different heads can learn different patterns.
def test_different_head_patterns(model, inputs):

    _, weights = model(inputs)

    assert not torch.allclose(
        weights[:, 0],
        weights[:, 1],
    )


# Check different numbers of heads.
@pytest.mark.parametrize("num_heads", [1, 2, 4, 8, 16])
def test_different_head_counts(inputs, num_heads):

    model = MultiHeadAttention(
        embedding_dim=16,
        num_heads=num_heads,
    )

    output, weights = model(inputs)

    assert output.shape == (2, 5, 16)

    assert weights.shape == (
        2, num_heads, 5, 5
    )


# Check that changing head count preserves parameter count.
def test_same_parameter_count():

    first = MultiHeadAttention(16, 1)
    second = MultiHeadAttention(16, 4)

    assert (
        first.count_parameters()
        == second.count_parameters()
    )


# Check the causal mask.
def test_causal_mask():

    mask = MultiHeadAttention.create_causal_mask(3)

    expected = torch.tensor([
        [True, False, False],
        [True, True, False],
        [True, True, True],
    ])

    assert torch.equal(mask, expected)


# Check that future tokens are blocked in every head.
def test_causal_attention(model, inputs):

    mask = model.create_causal_mask(5)

    _, weights = model(inputs, mask=mask)

    assert torch.all(
        weights.masked_select(~mask) == 0
    )


# Check that future tokens cannot change past outputs.
def test_causal_independence(model, inputs):

    mask = model.create_causal_mask(5)

    changed_inputs = inputs.clone()

    # Change the final token.
    changed_inputs[:, -1, :] += 100

    with torch.no_grad():

        first, _ = model(inputs, mask=mask)

        second, _ = model(
            changed_inputs,
            mask=mask,
        )

    assert torch.allclose(
        first[:, :-1],
        second[:, :-1],
        atol=1e-6,
    )


# Check fully blocked attention.
def test_fully_masked(model, inputs):

    mask = torch.zeros(5, 5, dtype=torch.bool)

    output, weights = model(inputs, mask=mask)

    assert torch.all(output == 0)
    assert torch.all(weights == 0)


# Check different masks for different sentences.
def test_batch_mask(model, inputs):

    mask = torch.ones(2, 5, 5, dtype=torch.bool)

    # Block the final key in the first sentence.
    mask[0, :, -1] = False

    _, weights = model(inputs, mask=mask)

    assert torch.all(weights[0, :, :, -1] == 0)
    assert torch.all(weights[1, :, :, -1] > 0)


# Check that gradients reach all trainable layers.
def test_gradients(model, inputs):

    output, _ = model(inputs)

    loss = output.square().mean()

    loss.backward()

    for parameter in model.parameters():

        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


# Check that training updates model parameters.
def test_training_updates_weights(model, inputs):

    old_weights = (
        model.query_projection.weight
        .detach()
        .clone()
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.01,
    )

    optimizer.zero_grad()

    output, _ = model(inputs)

    loss = output.square().mean()

    loss.backward()

    optimizer.step()

    assert not torch.equal(
        old_weights,
        model.query_projection.weight,
    )


# Check invalid model configurations.
@pytest.mark.parametrize(
    "embedding_dim,num_heads",
    [
        (0, 4),
        (-1, 4),
        (16, 0),
        (16, -1),
        (16, 3),
        (8, 16),
    ],
)
def test_invalid_settings(embedding_dim, num_heads):

    with pytest.raises(ValueError):

        MultiHeadAttention(
            embedding_dim,
            num_heads,
        )


# Check invalid input shape.
def test_invalid_input_shape(model):

    with pytest.raises(ValueError):

        model(torch.randn(5, 16))


# Check invalid embedding dimension.
def test_invalid_embedding_size(model):

    with pytest.raises(ValueError):

        model(torch.randn(2, 5, 32))


# Check invalid mask length.
def test_invalid_mask_length():

    with pytest.raises(ValueError):

        MultiHeadAttention.create_causal_mask(0)


# Compare our implementation with PyTorch.
def test_matches_pytorch(model, inputs):

    reference = torch.nn.MultiheadAttention(
        embed_dim=16,
        num_heads=4,
        batch_first=True,
    )

    # Copy our weights into the PyTorch model.
    with torch.no_grad():

        reference.in_proj_weight.copy_(
            torch.cat([
                model.query_projection.weight,
                model.key_projection.weight,
                model.value_projection.weight,
            ])
        )

        reference.in_proj_bias.copy_(
            torch.cat([
                model.query_projection.bias,
                model.key_projection.bias,
                model.value_projection.bias,
            ])
        )

        reference.out_proj.weight.copy_(
            model.output_projection.weight
        )

        reference.out_proj.bias.copy_(
            model.output_projection.bias
        )

        # Calculate results from both implementations.
        output, weights = model(inputs)

        expected_output, expected_weights = reference(
            inputs,
            inputs,
            inputs,
            need_weights=True,
            average_attn_weights=False,
        )

    # Check that both implementations agree.
    assert torch.allclose(
        output,
        expected_output,
        atol=1e-6,
        rtol=1e-5,
    )

    assert torch.allclose(
        weights,
        expected_weights,
        atol=1e-6,
        rtol=1e-5,
    )
