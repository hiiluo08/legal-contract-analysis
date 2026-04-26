from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from joblib import load
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.intent import baseline_svm
from src.intent.baseline_tfidf import LABELS, load_intent_gold, rule_based_label, train_tfidf_lr_model


def _safe_print(text: str) -> None:
    encoding = sys.stdout.encoding or "utf-8"
    print(text.encode(encoding, errors="replace").decode(encoding, errors="replace"))


def _load_model(path: Path) -> Any:
    payload = load(path)
    if isinstance(payload, dict) and "model" in payload:
        model = payload["model"]
    else:
        model = payload
    if not hasattr(model, "predict"):
        raise TypeError(f"Model at {path.as_posix()} does not expose predict().")
    return model


def _sanitize_predictions(predictions: list[str]) -> list[str]:
    return [label if label in LABELS else "Obligation" for label in predictions]


def _compute_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    per_class = {
        label: float(
            f1_score(
                y_true,
                y_pred,
                labels=[label],
                average="macro",
                zero_division=0,
            )
        )
        for label in LABELS
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "per_class_f1": per_class,
    }


def _print_comparison_table(results: dict[str, dict[str, Any]]) -> None:
    header = (
        "System",
        "Accuracy",
        "Macro-F1",
        "Obligation-F1",
        "Prohibition-F1",
        "Right-F1",
        "TermCond-F1",
    )
    _safe_print(" | ".join(header))
    _safe_print("-" * 118)
    for name in ["Rule-based", "TF-IDF+LR", "SVM", "PhoBERT"]:
        metric = results[name]
        _safe_print(
            f"{name:<12} | "
            f"{metric['accuracy']:.4f}   | "
            f"{metric['macro_f1']:.4f}  | "
            f"{metric['per_class_f1']['Obligation']:.4f}        | "
            f"{metric['per_class_f1']['Prohibition']:.4f}         | "
            f"{metric['per_class_f1']['Right']:.4f}  | "
            f"{metric['per_class_f1']['Termination Condition']:.4f}"
        )


def _select_best_system(results: dict[str, dict[str, Any]]) -> str:
    ordered = sorted(
        results.items(),
        key=lambda item: (item[1]["macro_f1"], item[1]["accuracy"]),
        reverse=True,
    )
    return ordered[0][0]


def _print_confusion_matrix(y_true: list[str], y_pred: list[str], system_name: str) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=list(LABELS))
    _safe_print(f"\nBest system: {system_name}")
    _safe_print("Confusion matrix (rows=true, cols=pred):")
    _safe_print("true\\pred".ljust(24) + " ".join(label[:10].ljust(10) for label in LABELS))
    for label, row in zip(LABELS, matrix):
        _safe_print(label[:22].ljust(24) + " ".join(str(int(value)).ljust(10) for value in row))


def _print_top_misclassified_examples(
    texts: list[str],
    y_true: list[str],
    y_pred: list[str],
    limit: int = 5,
) -> None:
    errors = [(text, true_label, pred_label) for text, true_label, pred_label in zip(texts, y_true, y_pred) if true_label != pred_label]

    _safe_print(f"\nTop-{limit} misclassified examples:")
    if not errors:
        _safe_print("  No misclassified examples.")
        return

    for idx, (text, true_label, pred_label) in enumerate(errors[:limit], start=1):
        clipped = text if len(text) <= 220 else text[:217] + "..."
        _safe_print(f"{idx}. true={true_label} | pred={pred_label}")
        _safe_print(f"   text: {clipped}")


def _predict_phobert(
    texts: list[str],
    model_dir: Path,
    batch_size: int = 16,
    max_length: int = 128,
) -> list[str]:
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing PhoBERT checkpoint directory: {model_dir.as_posix()}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, use_safetensors=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    id2label_raw = getattr(model.config, "id2label", {}) or {}
    id2label: dict[int, str] = {}
    for key, value in id2label_raw.items():
        try:
            id2label[int(key)] = str(value)
        except (TypeError, ValueError):
            continue

    predictions: list[str] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
            logits = model(**encoded).logits
            pred_ids = logits.argmax(dim=-1).detach().cpu().tolist()
            for pred_id in pred_ids:
                label = id2label.get(pred_id, LABELS[pred_id] if 0 <= pred_id < len(LABELS) else "Obligation")
                predictions.append(label if label in LABELS else "Obligation")
    return predictions


def main() -> int:
    gold_path = Path("data/annotations/intent_gold.csv")
    tfidf_model_path = Path("models/intent/tfidf_lr.pkl")
    svm_model_path = Path("models/intent/svm.pkl")
    phobert_dir = Path("models/intent/phobert")

    if not gold_path.exists():
        raise FileNotFoundError(f"Missing gold data: {gold_path.as_posix()}")

    texts, labels = load_intent_gold(gold_path)
    if not texts:
        raise ValueError("No valid rows found in intent_gold.csv")

    if not tfidf_model_path.exists():
        _safe_print(f"[WARN] Missing {tfidf_model_path.as_posix()}, training TF-IDF+LR now.")
        train_tfidf_lr_model(texts=texts, labels=labels, model_path=tfidf_model_path)

    if not svm_model_path.exists():
        _safe_print(f"[WARN] Missing {svm_model_path.as_posix()}, training SVM now.")
        baseline_svm.train_svm_model(gold_path=gold_path, model_path=svm_model_path)

    if not (phobert_dir / "config.json").exists():
        raise FileNotFoundError(
            f"Missing PhoBERT model files in {phobert_dir.as_posix()}. "
            "Run python src/intent/transformer_intent.py first."
        )

    tfidf_model = _load_model(tfidf_model_path)
    svm_model = _load_model(svm_model_path)

    predictions = {
        "Rule-based": [rule_based_label(text) for text in texts],
        "TF-IDF+LR": _sanitize_predictions(tfidf_model.predict(texts).tolist()),
        "SVM": _sanitize_predictions(svm_model.predict(texts).tolist()),
        "PhoBERT": _sanitize_predictions(_predict_phobert(texts, phobert_dir)),
    }

    results = {name: _compute_metrics(labels, pred) for name, pred in predictions.items()}

    _print_comparison_table(results)

    tfidf_macro = results["TF-IDF+LR"]["macro_f1"]
    if tfidf_macro <= 0.50:
        raise RuntimeError(f"TF-IDF+LR Macro-F1 must be > 0.50, got {tfidf_macro:.4f}")

    phobert_macro = results["PhoBERT"]["macro_f1"]
    if phobert_macro < tfidf_macro:
        _safe_print(
            "[NOTE] PhoBERT Macro-F1 is lower than TF-IDF+LR. "
            "This can happen with limited or noisy training data and minimal hyperparameter tuning."
        )

    best_name = _select_best_system(results)
    _print_confusion_matrix(labels, predictions[best_name], best_name)
    _print_top_misclassified_examples(texts, labels, predictions[best_name], limit=5)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
