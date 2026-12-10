
from sklearn.metrics import accuracy_score

def evaluate_model(model, X_test, y_test):
    # TODO 1: Generate predictions
    y_pred = model.predict(X_test)
    # TODO 2: Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    # TODO 3: Return accuracy
    return accuracy
  