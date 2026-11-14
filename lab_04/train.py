"""Train decision trees on handwritten digits and track each run in MLflow."""

import argparse

import mlflow
import mlflow.sklearn
from matplotlib.figure import Figure
from sklearn.datasets import load_digits
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

EXPERIMENT_NAME = "Lab 04 - Handwritten Digits"
RANDOM_SEED = 42
TEST_SIZE = 0.25


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--depths",
        type=int,
        nargs="+",
        default=[3, 8],
        help="maximum tree depths to try (default: 3 8)",
    )
    args = parser.parse_args()
    if any(depth < 1 for depth in args.depths):
        parser.error("tree depths must be positive integers")

    # Both trees get exactly the same training and test examples.
    features, labels = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=labels,
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    for depth in args.depths:
        with mlflow.start_run(run_name=f"depth-{depth}"):
            tree = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_SEED)
            tree.fit(X_train, y_train)
            predictions = tree.predict(X_test)

            accuracy = accuracy_score(y_test, predictions)
            macro_f1 = f1_score(y_test, predictions, average="macro")
            mlflow.log_params({
                "dataset": "sklearn_digits",
                "model": "DecisionTreeClassifier",
                "max_depth": depth,
                "random_seed": RANDOM_SEED,
                "test_size": TEST_SIZE,
            })
            mlflow.log_metrics({"test_accuracy": accuracy, "test_macro_f1": macro_f1})

            # Save the chart alongside the run so we can inspect its mistakes.
            chart = Figure(figsize=(7, 6), layout="constrained")
            axes = chart.subplots()
            ConfusionMatrixDisplay.from_predictions(
                y_test,
                predictions,
                labels=range(10),
                ax=axes,
                cmap="Blues",
                colorbar=False,
            )
            axes.set_title(f"Test predictions (maximum depth {depth})")
            mlflow.log_figure(chart, "confusion_matrix.png")

            saved_model = mlflow.sklearn.log_model(
                tree,
                name="decision_tree",
                input_example=X_train[:1],
                # This tree was just trained here, so its internal tree type is trusted.
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )
            print(f"Depth {depth}: accuracy={accuracy:.3f}, macro F1={macro_f1:.3f}")
            print(f"Saved model: {saved_model.model_uri}")


if __name__ == "__main__":
    main()
