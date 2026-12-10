
import torch
from evalarena.models.neural_network import IrisNeuralNetwork


def test_neural_network_output_shape():
    model = IrisNeuralNetwork()

    x = torch.randn(5, 4)

    output = model(x)

    assert output.shape == (5, 3)


def test_neural_network_single_sample():
    model = IrisNeuralNetwork()

    x = torch.randn(1, 4)

    output = model(x)

    assert output.shape == (1, 3)


def test_neural_network_batch():
    model = IrisNeuralNetwork()

    x = torch.randn(32, 4)

    output = model(x)

    assert output.shape == (32, 3)


def test_neural_network_output_type():
    model = IrisNeuralNetwork()

    x = torch.randn(5, 4)

    output = model(x)

    assert isinstance(output, torch.Tensor)


def test_neural_network_parameters():
    model = IrisNeuralNetwork()

    assert model.hidden.in_features == 4
    assert model.hidden.out_features == 8

    assert model.output.in_features == 8
    assert model.output.out_features == 3

    assert isinstance(model.relu, torch.nn.ReLU)
