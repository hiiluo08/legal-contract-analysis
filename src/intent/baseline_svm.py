from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from joblib import dump
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.intent.baseline_tfidf import (
    LABELS,
    build_feature_union,
    load_intent_gold,
    split_train_val_test,
)


def _build_svm_pipeline() -> Pipeline:
    classifier = LinearSVC(class_weight="balanced", max_iter=10000)
    return Pipeline([("features", build_feature_union()), ("clf", classifier)])


def train_svm_model(gold_path: Path, model_path: Path) -> dict[str, Any]:
    texts, labels = load_intent_gold(gold_path)
    if len(texts) < 8:
        raise ValueError("Insufficient training data: need at least 8 labeled rows.")
    if len(set(labels)) < 2:
        raise ValueError("Need at least 2 distinct labels to train SVM.")

    x_train, x_val, x_test, y_train, _, y_test = split_train_val_test(texts, labels, random_state=42)

    model = _build_svm_pipeline()
    model.fit(x_train, y_train)

    pred_test = model.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred_test)),
        "macro_f1": float(f1_score(y_test, pred_test, labels=LABELS, average="macro", zero_division=0)),
        "per_class_f1": {
            label: float(
                f1_score(
                    y_test,
                    pred_test,
                    labels=[label],
                    average="macro",
                    zero_division=0,
                )
            )
            for label in LABELS
        },
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    dump(
        {
            "model": model,
            "labels": LABELS,
            "feature_spec": "char(2-4)+word(1-2)+modal(4)",
            "class_weight": "balanced",
            "split_sizes": {
                "train": len(x_train),
                "val": len(x_val),
                "test": len(x_test),
            },
            "test_metrics": metrics,
        },
        model_path,
    )

    return {
        "metrics": metrics,
        "split_sizes": {"train": len(x_train), "val": len(x_val), "test": len(x_test)},
        "model_path": model_path,
    }


def main() -> int:
    gold_path = Path("data/annotations/intent_gold.csv")
    model_path = Path("models/intent/svm.pkl")

    if not gold_path.exists():
        raise FileNotFoundError(f"Missing gold data: {gold_path.as_posix()}")

    result = train_svm_model(gold_path=gold_path, model_path=model_path)
    metrics = result["metrics"]

    print(
        "[INFO] svm split sizes: "
        f"train={result['split_sizes']['train']}, "
        f"val={result['split_sizes']['val']}, "
        f"test={result['split_sizes']['test']}"
    )
    print(f"[INFO] svm model saved: {result['model_path'].as_posix()}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print("Per-class F1:")
    for label in LABELS:
        print(f"  {label}: {metrics['per_class_f1'][label]:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
