import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


PROCESSED_DIR = "processed"
MODEL_DIR = "models"
RANDOM_SEED = 42


def load_data():
    x_train = pd.read_csv(os.path.join(PROCESSED_DIR, "X_train_scaled.csv"))
    x_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test_scaled.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DIR, "y_train.csv"))["Label"]
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv"))["Label"]

    return x_train, x_test, y_train, y_test


def build_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_SEED,
        ),
        "SVM": SVC(
            kernel="rbf",
            random_state=RANDOM_SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
        ),
    }


def evaluate_models(models, x_train, x_test, y_train, y_test):
    results = {}
    predictions = {}

    for name, model in models.items():
        print(f"\nTraining: {name}")
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        accuracy = accuracy_score(y_test, y_pred)
        results[name] = accuracy
        predictions[name] = y_pred

        print(f"Accuracy: {accuracy:.4f}")
        print(classification_report(y_test, y_pred))

    return results, predictions


def plot_confusion_matrix(y_test, y_pred, model_name):
    matrix = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()


def save_best_model(models, results):
    os.makedirs(MODEL_DIR, exist_ok=True)

    best_name = max(results, key=results.get)
    best_model = models[best_name]
    model_path = os.path.join(MODEL_DIR, "best_mental_state_model.pkl")

    joblib.dump(best_model, model_path)

    print("\nBest model:", best_name)
    print(f"Best accuracy: {results[best_name]:.4f}")
    print("Saved model to:", model_path)

    return best_name, model_path


def main():
    x_train, x_test, y_train, y_test = load_data()

    print("X_train shape:", x_train.shape)
    print("X_test shape:", x_test.shape)
    print("\ny_train label counts:")
    print(y_train.value_counts().sort_index())
    print("\ny_test label counts:")
    print(y_test.value_counts().sort_index())

    models = build_models()
    results, predictions = evaluate_models(models, x_train, x_test, y_train, y_test)

    print("\nModel comparison:")
    print(pd.Series(results).sort_values(ascending=False))

    best_name, _ = save_best_model(models, results)
    plot_confusion_matrix(y_test, predictions[best_name], best_name)


if __name__ == "__main__":
    main()
