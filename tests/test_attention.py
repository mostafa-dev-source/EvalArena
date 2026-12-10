
import pytest
import torch

from evalarena.llm.attention import ScaledDotProductAttention


# Create an attention model.
@pytest.fixture
def attention():
    return ScaledDotProductAttention()


# Create example query, key and value tensors.
@pytest.fixture
def tensors():

    torch.manual_seed(42)

    query = torch.randn(2, 4, 8)
    key = torch.randn(2, 4, 8)
    value = torch.randn(2, 4, 8)

    return query, key, value


# Check model creation.
def test_model_creation(attention):

    assert isinstance(attention, torch.nn.Module)


# Check the output shape.
def test_output_shape(attention, tensors):

    output, weights = attention(*tensors)

    assert output.shape == (2, 4, 8)


# Check the attention weight shape.
def test_weights_shape(attention, tensors):

    output, weights = attention(*tensors)

    assert weights.shape == (2, 4, 4)


# Check that attention weights add up to one.
def test_weights_sum(attention, tensors):

    _, weights = attention(*tensors)

    sums = weights.sum(dim=-1)

    assert torch.allclose(
        sums,
        torch.ones_like(sums),
    )


# Check that attention weights are not negative.
def test_positive_weights(attention, tensors):

    _, weights = attention(*tensors)

    assert torch.all(weights >= 0)


# Check that outputs contain valid numbers.
def test_finite_output(attention, tensors):

    output, weights = attention(*tensors)

    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()


# Check attention without a batch dimension.
def test_single_sequence(attention):

    query = torch.randn(4, 8)
    key = torch.randn(4, 8)
    value = torch.randn(4, 8)

    output, weights = attention(query, key, value)

    assert output.shape == (4, 8)
    assert weights.shape == (4, 4)


# Check different query and key sequence lengths.
def test_different_sequence_lengths(attention):

    query = torch.randn(2, 3, 8)
    key = torch.randn(2, 5, 8)
    value = torch.randn(2, 5, 8)

    output, weights = attention(query, key, value)

    assert output.shape == (2, 3, 8)
    assert weights.shape == (2, 3, 5)


# Check a different value vector size.
def test_different_value_dimension(attention):

    query = torch.randn(2, 4, 8)
    key = torch.randn(2, 4, 8)
    value = torch.randn(2, 4, 16)

    output, _ = attention(query, key, value)

    assert output.shape == (2, 4, 16)


# Check that masked tokens receive zero attention.
def test_attention_mask(attention, tensors):

    mask = torch.tensor([
        True, True, False, False
    ])

    _, weights = attention(
        *tensors,
        mask=mask,
    )

    assert torch.all(weights[..., 2:] == 0)


# Check that allowed weights still add up to one.
def test_masked_weights_sum(attention, tensors):

    mask = torch.tensor([
        True, True, False, False
    ])

    _, weights = attention(*tensors, mask=mask)

    sums = weights.sum(dim=-1)

    assert torch.allclose(
        sums,
        torch.ones_like(sums),
    )


# Check that fully blocked rows return zeros.
def test_fully_masked_attention(attention, tensors):

    mask = torch.zeros(4, dtype=torch.bool)

    output, weights = attention(
        *tensors,
        mask=mask,
    )

    assert torch.all(weights == 0)
    assert torch.all(output == 0)


# Check that future tokens can be blocked.
def test_causal_mask(attention, tensors):

    mask = torch.tril(
        torch.ones(4, 4, dtype=torch.bool)
    )

    _, weights = attention(*tensors, mask=mask)

    assert torch.all(
        weights.masked_select(~mask) == 0
    )


# Check that identical scores produce equal weights.
def test_uniform_attention(attention):

    query = torch.zeros(1, 4, 8)
    key = torch.zeros(1, 4, 8)
    value = torch.randn(1, 4, 8)

    _, weights = attention(query, key, value)

    expected = torch.full((1, 4, 4), 0.25)

    assert torch.allclose(weights, expected)


# Check that attention supports backpropagation.
def test_gradients(attention):

    query = torch.randn(2, 4, 8, requires_grad=True)
    key = torch.randn(2, 4, 8, requires_grad=True)
    value = torch.randn(2, 4, 8, requires_grad=True)

    output, _ = attention(query, key, value)

    output.sum().backward()

    for tensor in (query, key, value):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


# Check invalid query and key dimensions.
def test_invalid_dimensions(attention):

    query = torch.randn(2, 4, 8)
    key = torch.randn(2, 4, 16)
    value = torch.randn(2, 4, 8)

    with pytest.raises(ValueError):
        attention(query, key, value)


# Check mismatched key and value lengths.
def test_invalid_sequence_lengths(attention):

    query = torch.randn(2, 4, 8)
    key = torch.randn(2, 4, 8)
    value = torch.randn(2, 6, 8)

    with pytest.raises(ValueError):
        attention(query, key, value)


# Check the result against PyTorch's attention.
def test_matches_pytorch(attention, tensors):

    query, key, value = tensors

    output, _ = attention(query, key, value)

    expected = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
    )

    assert torch.allclose(
        output,
        expected,
        atol=1e-6,
        rtol=1e-5,
    )
