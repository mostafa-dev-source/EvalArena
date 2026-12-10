from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

def load_dataset():
    # TODO: Load the Iris dataset
    iris = load_iris()
    # TODO: Separate features X and labels y
    X = iris.data
    y = iris.target
    # TODO: Split data (80% training, 20% testing)
    X_train , X_test , y_train , y_test = train_test_split(X , y , test_size=0.2 , random_state=42)
    # TODO: Return X_train, X_test, y_train, y_test
    return X_train , X_test , y_train , y_test