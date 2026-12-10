
import pytest
import torch

from evalarena.training.early_stopping import EarlyStopping


def make_model():
    return torch.nn.Linear(4, 3)


def test_initial_state():
    stopper = EarlyStopping(patience=3)

    assert stopper.best_loss == float("inf")
    assert stopper.counter == 0
    assert stopper.should_stop is False


def test_first_improvement():
    stopper = EarlyStopping(patience=3)
    model = make_model()

    result = stopper.step(0.5, model)

    assert result is False
    assert stopper.best_loss == pytest.approx(0.5)
    assert stopper.counter == 0


def test_improvement_resets_counter():
    stopper = EarlyStopping(patience=3)
    model = make_model()

    stopper.step(0.5, model)
    stopper.step(0.6, model)
    stopper.step(0.4, model)

    assert stopper.counter == 0
    assert stopper.best_loss == pytest.approx(0.4)


def test_stops_after_patience():
    stopper = EarlyStopping(patience=2)
    model = make_model()

    stopper.step(0.5, model)
    assert stopper.step(0.6, model) is False
    assert stopper.step(0.7, model) is True

    assert stopper.should_stop is True


def test_min_delta():
    stopper = EarlyStopping(patience=2, min_delta=0.1)
    model = make_model()

    stopper.step(1.0, model)
    stopper.step(0.95, model)

    assert stopper.counter == 1
    assert stopper.best_loss == pytest.approx(1.0)


def test_restore_best_weights():
    model = make_model()
    stopper = EarlyStopping(patience=2)

    stopper.step(0.5, model)

    original_weights = {
        key: value.clone()
        for key, value in model.state_dict().items()
    }

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(10.0)

    stopper.step(0.8, model)
    stopper.restore_best_weights(model)

    for key, value in model.state_dict().items():
        assert torch.equal(value, original_weights[key])


def test_invalid_patience():
    with pytest.raises(ValueError):
        EarlyStopping(patience=0)


def test_invalid_min_delta():
    with pytest.raises(ValueError):
        EarlyStopping(min_delta=-0.1)


def test_invalid_validation_loss():
    stopper = EarlyStopping()
    model = make_model()

    with pytest.raises(ValueError):
        stopper.step(float("nan"), model)
