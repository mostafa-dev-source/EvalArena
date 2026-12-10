
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


# Train a single AI model
def train_model(X_train, y_train):
    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    return model


# Create multiple AI models
def get_models():
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000
        ),

        "DecisionTree": DecisionTreeClassifier(
            random_state=42
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }

    return models


# Train all AI models
def train_multiple_models(X_train, y_train):
    models = get_models()

    trained_models = {}

    # Loop through each model
    for name, model in models.items():

        print(f"Training {name}...")

        # Train the model
        model.fit(X_train, y_train)

        # Store the trained model
        trained_models[name] = model

    return trained_models
