from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from model import FEATURE_NAMES, MODEL_PATH


def main():
    wine = load_wine()
    columns = [wine.feature_names.index(name) for name in FEATURE_NAMES]
    features = wine.data[:, columns]
    x_train, x_test, y_train, y_test = train_test_split(
        features, wine.target, test_size=0.2, random_state=42, stratify=wine.target
    )

    classifier = DecisionTreeClassifier(max_depth=4, random_state=42)
    classifier.fit(x_train, y_train)
    print(f"Test accuracy: {classifier.score(x_test, y_test):.1%} on {len(y_test)} wines")

    with TemporaryDirectory(dir=MODEL_PATH.parent) as directory:
        temporary_model = Path(directory) / MODEL_PATH.name
        joblib.dump(classifier, temporary_model)
        temporary_model.replace(MODEL_PATH)
    print(f"Saved {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
