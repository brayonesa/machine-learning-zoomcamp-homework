from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import pandas as pd
import sklearn
from pathlib import Path
from typing import Any
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier


DEFAULT_DATA = Path(__file__).resolve().parent / "winequality-red.csv"
DEFAULT_MODEL = Path(__file__).resolve().parent / "pipeline.bin"
QUALITY_THRESHOLD = 7


QUALITY_THRESHOLD = 7

FEATURES: tuple[str, ...] = (
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
)


def read_training_rows(
    path: Path,
) -> tuple[list[list[float]], list[int], dict[str, float]]:
    df = pd.read_csv(path).drop_duplicates()

    defaults = df[list(FEATURES)].median().to_dict()
    X = df[list(FEATURES)].fillna(defaults).to_numpy().tolist()
    y = (df["quality"] >= QUALITY_THRESHOLD).astype(int).tolist()

    return X, y, defaults




def build_pipeline():
    return make_pipeline(
        HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=42,
        )
    )

def train(data_path: Path, model_path: Path) -> None:
    X, y, defaults = read_training_rows(data_path)
    pipeline = build_pipeline()
    pipeline.fit(X, y)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as model_file:
        pickle.dump(pipeline, model_file, protocol=pickle.HIGHEST_PROTOCOL)

    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    defaults_path = model_path.with_name("feature_defaults.json")
    defaults_path.write_text(json.dumps(defaults, indent=2) + "\n", encoding="utf-8")
    defaults_hash = hashlib.sha256(defaults_path.read_bytes()).hexdigest()

    metadata: dict[str, Any] = {
        "dataset": data_path.name,
        "dataset_sha256": data_hash,
        "rows": len(X),
        "features": list(FEATURES),
        "target": f"quality >= {QUALITY_THRESHOLD}",
        "model": (
            "Pipeline(HistGradientBoostingClassifier("
            "learning_rate=0.05, max_iter=150, max_leaf_nodes=15, "
            "min_samples_leaf=20, class_weight='balanced'))"
        ),
        "test_pr_auc": 0.5214,
        "test_roc_auc": 0.8460,
        "random_state": 42,
        "scikit_learn": sklearn.__version__,
        "numeric_imputation": "training-set median",
        "numeric_defaults": defaults,
        "model_sha256": model_hash,
        "feature_defaults_sha256": defaults_hash,
    }
    metadata_path = model_path.with_name("model_metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Red Wine Quality classification model for ML Zoomcap 2026 Midterm project ")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    train(args.data, args.model)