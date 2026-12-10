
import pytest
import torch

from evalarena.models.regularized_network import RegularizedIrisNetwork


def test_output_shape():
    model = RegularizedIrisNetwork()
    output = model(torch.randn(10, 4))
    assert output.shape == (10, 3)


def test_custom_hidden_size():
    model = RegularizedIrisNetwork(hidden_size=32)
    assert model.hidden.out_features == 32
    assert model.output.in_features == 32


def test_dropout_probability():
    model = RegularizedIrisNetwork(dropout_rate=0.4)
    assert model.dropout.p == pytest.approx(0.4)


def test_dropout_disabled_in_eval_mode():
    model = RegularizedIrisNetwork(dropout_rate=0.8)
    model.eval()

    inputs = torch.randn(10, 4)
    with torch.no_grad():
        first = model(inputs)
        second = model(inputs)

    assert torch.equal(first, second)


def test_dropout_active_in_training():
    torch.manual_seed(42)
    model = RegularizedIrisNetwork(hidden_size=128, dropout_rate=0.5)
    model.train()

    inputs = torch.ones(100, 4)
    first = model(inputs)
    second = model(inputs)

    assert not torch.equal(first, second)


def test_invalid_hidden_size():
    with pytest.raises(ValueError):
        RegularizedIrisNetwork(hidden_size=0)


def test_invalid_dropout_rate():
    with pytest.raises(ValueError):
        RegularizedIrisNetwork(dropout_rate=1.0)

    with pytest.raises(ValueError):
        RegularizedIrisNetwork(dropout_rate=-0.1)
