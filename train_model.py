"""Train a Random Forest classifier on windowed features from data.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from gesture_vocalizer.config import (
    DEFAULT_BENT_THRESHOLD,
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_STRAIGHT_THRESHOLD,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_WINDOW_STRIDE,
    MAX_FRAME_GAP_SEC,
)
from gesture_vocalizer.features import build_windows_from_dataframe, get_feature_names


def format_confusion_matrix(cm: np.ndarray, labels: list[str]) -> str:
    """Format confusion matrix with row (actual) and column (predicted) letter headers."""
    col_width = max(5, max(len(lbl) for lbl in labels) + 2)
    header = " " * (col_width + 2) + "".join(f"{lbl:>{col_width}}" for lbl in labels)
    lines = ["Confusion Matrix (rows = actual, cols = predicted):", header]
    for idx, lbl in enumerate(labels):
        row_cells = "".join(f"{int(val):>{col_width}}" for val in cm[idx])
        lines.append(f"{lbl:>{col_width}} |{row_cells}")
    return "\n".join(lines)


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    window_size: int = DEFAULT_WINDOW_SIZE,
    window_stride: int = DEFAULT_WINDOW_STRIDE,
    test_size: float = 0.2,
    n_estimators: int = 200,
    random_state: int = 42,
) -> dict:
    """Load data.csv, extract windows, stratified split, train Random Forest, and save model.pkl."""
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. Run collect_data.py first."
        )

    df = pd.read_csv(data_path)
    if df.empty:
        raise ValueError(f"Dataset {data_path} is empty.")

    X, y = build_windows_from_dataframe(
        df,
        window_size=window_size,
        window_stride=window_stride,
        max_gap_sec=MAX_FRAME_GAP_SEC,
    )
    if len(X) == 0:
        raise ValueError(
            f"Not enough contiguous frames to build a single window of size {window_size}."
        )

    unique_labels = sorted(set(str(lbl) for lbl in y))
    if len(unique_labels) == 1:
        print(
            f"WARNING: Only 1 letter ({unique_labels[0]}) is present in {data_path}. "
            "Add more letters to train a multi-letter classifier."
        )

    # Verify each class has enough windows for a stratified split
    counts = {lbl: int(np.sum(y == lbl)) for lbl in unique_labels}
    too_small = {lbl: c for lbl, c in counts.items() if c < 2}
    if too_small:
        raise ValueError(
            f"Each letter needs at least 2 windows for stratified split; too few for: {too_small}"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    overall_acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=unique_labels)

    print(f"Trained RandomForest on {len(X_train)} windows; evaluated on {len(X_test)} windows.")
    print(f"Letters ({len(unique_labels)}): {', '.join(unique_labels)}")
    print(f"Overall Test Accuracy: {overall_acc * 100:.2f}%\n")

    print("Per-letter Accuracy:")
    per_letter_acc: dict[str, float] = {}
    for idx, lbl in enumerate(unique_labels):
        total_lbl = int(cm[idx].sum())
        correct_lbl = int(cm[idx, idx])
        acc = (correct_lbl / total_lbl) if total_lbl > 0 else 0.0
        per_letter_acc[lbl] = acc
        print(f"  {lbl}: {acc * 100:6.2f}% ({correct_lbl}/{total_lbl})")

    print("\n" + format_confusion_matrix(cm, unique_labels))

    bundle = {
        "model": clf,
        "labels": unique_labels,
        "window_size": window_size,
        "window_stride": window_stride,
        "feature_names": get_feature_names(),
        "straight_thresh": DEFAULT_STRAIGHT_THRESHOLD,
        "bent_thresh": DEFAULT_BENT_THRESHOLD,
    }
    model_path = Path(model_path)
    joblib.dump(bundle, model_path)
    print(f"\nSaved model to {model_path.resolve()}")

    return {
        "overall_accuracy": overall_acc,
        "per_letter_accuracy": per_letter_acc,
        "confusion_matrix": cm,
        "labels": unique_labels,
        "model_path": model_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Gesture Vocalizer Random Forest model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--window-stride", type=int, default=DEFAULT_WINDOW_STRIDE)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--n-estimators", type=int, default=200)
    args = parser.parse_args()

    train_and_evaluate(
        data_path=args.data,
        model_path=args.model,
        window_size=args.window_size,
        window_stride=args.window_stride,
        test_size=args.test_size,
        n_estimators=args.n_estimators,
    )


if __name__ == "__main__":
    main()
