
import copy
import math


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        if patience < 1:
            raise ValueError("patience must be at least 1")

        if min_delta < 0:
            raise ValueError("min_delta cannot be negative")

        self.patience = patience
        self.min_delta = min_delta

        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False
        self.best_model_state = None

    def step(self, validation_loss, model):
        validation_loss = float(validation_loss)

        if not math.isfinite(validation_loss):
            raise ValueError("validation_loss must be finite")

        if validation_loss < self.best_loss - self.min_delta:
            self.best_loss = validation_loss
            self.counter = 0
            self.best_model_state = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1

            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop

    def restore_best_weights(self, model):
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)
