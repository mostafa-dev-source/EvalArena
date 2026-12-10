import sys
from pathlib import Path

# Direct execution puts the package directory on the import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evalarena.data.dataset import load_dataset
from evalarena.training.trainer import train_multiple_models
from evalarena.evaluation.evaluator import evaluate_model


X_train, X_test, y_train, y_test = load_dataset()

models = train_multiple_models(X_train, y_train)

print("\n=== EvalArena Model Results ===")

for name, model in models.items():
    accuracy = evaluate_model(model, X_test, y_test)

    print(f"{name}: {accuracy * 100:.2f}%")
