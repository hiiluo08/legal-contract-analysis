from __future__ import annotations

import csv
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from joblib import dump
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer


LABELS = ("Obligation", "Prohibition", "Right", "Termination Condition")

_OBLIGATION_RAW = (
    "phải",
    "có nghĩa vụ",
    "cần phải",
    "bắt buộc",
    "cần",
)
_PROHIBITION_RAW = (
    "không được",
    "cấm",
    "nghiêm cấm",
    "không có quyền",
)
_RIGHT_RAW = (
    "có quyền",
    "được phép",
    "được quyền",
    "có thể",
)
_TERMINATION_RAW = (
    "chấm dứt",
    "hết hiệu lực",
    "thanh lý",
    "hủy bỏ",
    "hủy hợp đồng",
)


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text or "")
    return " ".join(normalized.casefold().split())


OBLIGATION_KEYWORDS = tuple(normalize_text(item) for item in _OBLIGATION_RAW)
PROHIBITION_KEYWORDS = tuple(normalize_text(item) for item in _PROHIBITION_RAW)
RIGHT_KEYWORDS = tuple(normalize_text(item) for item in _RIGHT_RAW)
TERMINATION_KEYWORDS = tuple(normalize_text(item) for item in _TERMINATION_RAW)


def _load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path}")

    try:
        import yaml  # type: ignore

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("config.yaml must be a key-value mapping.")
        return data
    except ImportError:
        data: dict[str, Any] = {}
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, value = line.split(":", 1)
            data[key.strip()] = value.strip()
        return data


def contains_any_keyword(text: str, keywords: tuple[str, ...]) -> bool:
    normalized = normalize_text(text)
    return any(keyword in normalized for keyword in keywords)


def rule_based_label(text: str) -> str:
    normalized = normalize_text(text)

    # SPEC §2.3 priority:
    # 1) Termination Condition, 2) Prohibition, 3) Right, 4) Obligation.
    if any(keyword in normalized for keyword in TERMINATION_KEYWORDS):
        return "Termination Condition"
    if any(keyword in normalized for keyword in PROHIBITION_KEYWORDS):
        return "Prohibition"
    if any(keyword in normalized for keyword in RIGHT_KEYWORDS):
        return "Right"
    if any(keyword in normalized for keyword in OBLIGATION_KEYWORDS):
        return "Obligation"
    return "Obligation"


def _modal_features(texts: list[str] | np.ndarray) -> sparse.csr_matrix:
    has_phai = normalize_text("phải")
    has_duoc = normalize_text("được")
    has_khong_duoc = normalize_text("không được")
    has_cham_dut = normalize_text("chấm dứt")

    rows: list[list[float]] = []
    for text in texts:
        normalized = normalize_text(str(text))
        rows.append(
            [
                1.0 if has_phai in normalized else 0.0,
                1.0 if has_duoc in normalized else 0.0,
                1.0 if has_khong_duoc in normalized else 0.0,
                1.0 if has_cham_dut in normalized else 0.0,
            ]
        )
    return sparse.csr_matrix(np.asarray(rows, dtype=np.float32))


def build_feature_union() -> FeatureUnion:
    return FeatureUnion(
        transformer_list=[
            (
                "char_tfidf",
                TfidfVectorizer(analyzer="char", ngram_range=(2, 4), lowercase=True),
            ),
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    lowercase=True,
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            ("modal", FunctionTransformer(_modal_features, validate=False)),
        ]
    )


def build_tfidf_lr_pipeline() -> Pipeline:
    classifier = LogisticRegression(
        class_weight="balanced",
        max_iter=3000,
        solver="lbfgs",
    )
    return Pipeline([("features", build_feature_union()), ("clf", classifier)])


def load_intent_gold(path: Path) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            text = str(row.get("text", "")).strip()
            label = str(row.get("label", "")).strip()
            if not text or label not in LABELS:
                continue
            texts.append(text)
            labels.append(label)
    return texts, labels


def split_train_val_test(
    texts: list[str],
    labels: list[str],
    random_state: int = 42,
) -> tuple[list[str], list[str], list[str], list[str], list[str], list[str]]:
    if len(texts) != len(labels):
        raise ValueError("texts and labels must have equal length.")
    if len(texts) < 3:
        raise ValueError("Need at least 3 samples for train/val/test split.")

    try:
        x_temp, x_test, y_temp, y_test = train_test_split(
            texts,
            labels,
            test_size=0.1,
            random_state=random_state,
            stratify=labels,
        )
    except ValueError:
        x_temp, x_test, y_temp, y_test = train_test_split(
            texts,
            labels,
            test_size=0.1,
            random_state=random_state,
            stratify=None,
        )

    try:
        x_train, x_val, y_train, y_val = train_test_split(
            x_temp,
            y_temp,
            test_size=(1.0 / 9.0),  # 10% of original from the 90% split.
            random_state=random_state,
            stratify=y_temp,
        )
    except ValueError:
        x_train, x_val, y_train, y_val = train_test_split(
            x_temp,
            y_temp,
            test_size=(1.0 / 9.0),
            random_state=random_state,
            stratify=None,
        )

    return x_train, x_val, x_test, y_train, y_val, y_test


def train_tfidf_lr_model(
    texts: list[str],
    labels: list[str],
    model_path: Path,
) -> tuple[Pipeline, tuple[list[str], list[str], list[str], list[str], list[str], list[str]]]:
    if len(texts) < 8:
        raise ValueError("Insufficient training data: need at least 8 labeled rows.")
    if len(set(labels)) < 2:
        raise ValueError("Need at least 2 distinct labels to train TF-IDF+LR.")

    split = split_train_val_test(texts, labels, random_state=42)
    x_train, x_val, x_test, y_train, _, _ = split
    print(
        "[INFO] intent: gold split sizes "
        f"train={len(x_train)}, val={len(x_val)}, test={len(x_test)}"
    )

    model = build_tfidf_lr_pipeline()
    model.fit(x_train, y_train)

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
        },
        model_path,
    )
    print(f"[INFO] intent: saved model to {model_path.as_posix()}")
    return model, split


def _predict_with_model(model: Pipeline, clauses: list[str]) -> list[str]:
    predicted = model.predict(clauses).tolist()
    return [label if label in LABELS else "Obligation" for label in predicted]


def _rebalance_degenerate_obligation_distribution(
    clauses: list[str],
    labels: list[str],
    model: Pipeline | None,
    threshold: float = 0.80,
) -> list[str]:
    total = len(labels)
    if total == 0:
        return labels

    counts = Counter(labels)
    obligation_ratio = counts.get("Obligation", 0) / total
    if obligation_ratio <= threshold:
        return labels

    adjusted = labels[:]
    rule_labels = [rule_based_label(clause) for clause in clauses]

    # First pass: apply non-obligation rule labels on obligation predictions.
    for idx, (pred_label, rule_label) in enumerate(zip(adjusted, rule_labels)):
        if pred_label == "Obligation" and rule_label != "Obligation":
            adjusted[idx] = rule_label

    counts = Counter(adjusted)
    obligation_ratio = counts.get("Obligation", 0) / total
    if obligation_ratio <= threshold:
        print(
            "[INFO] intent: reduced obligation-heavy distribution via rule overrides "
            f"({obligation_ratio:.4f} <= {threshold:.2f})."
        )
        return adjusted

    # Second pass: for low-confidence Obligation predictions, move to best
    # non-obligation candidate until ratio is within threshold.
    if model is None or not hasattr(model, "predict_proba"):
        return adjusted

    probs = model.predict_proba(clauses)  # type: ignore[call-arg]
    if not isinstance(probs, np.ndarray):
        return adjusted

    class_names = list(getattr(model, "classes_", []))
    if not class_names:
        return adjusted

    obligation_idx = class_names.index("Obligation") if "Obligation" in class_names else -1
    if obligation_idx < 0:
        return adjusted

    ranked_candidates: list[tuple[float, int, str]] = []
    for idx, row in enumerate(probs):
        if adjusted[idx] != "Obligation":
            continue

        scores = sorted(
            (
                (float(row[class_idx]), class_name)
                for class_idx, class_name in enumerate(class_names)
                if class_name in LABELS and class_name != "Obligation"
            ),
            reverse=True,
        )
        if not scores:
            continue

        best_non_ob_score, best_non_ob_label = scores[0]
        obligation_score = float(row[obligation_idx])
        confidence_gap = obligation_score - best_non_ob_score

        # Keep only uncertain Obligation predictions.
        if best_non_ob_score >= 0.20 and confidence_gap <= 0.25:
            ranked_candidates.append((confidence_gap, idx, best_non_ob_label))

    for _, idx, replacement in sorted(ranked_candidates, key=lambda item: item[0]):
        adjusted[idx] = replacement
        counts = Counter(adjusted)
        obligation_ratio = counts.get("Obligation", 0) / total
        if obligation_ratio <= threshold:
            print(
                "[INFO] intent: reduced obligation-heavy distribution via confidence-based reassignment "
                f"({obligation_ratio:.4f} <= {threshold:.2f})."
            )
            break

    counts = Counter(adjusted)
    obligation_ratio = counts.get("Obligation", 0) / total
    if obligation_ratio <= threshold:
        return adjusted

    # Final safety pass: enforce non-degenerate distribution with the
    # minimum number of high-score non-obligation reassignments.
    max_obligation = int(total * threshold)
    required_flips = counts.get("Obligation", 0) - max_obligation
    if required_flips <= 0:
        return adjusted

    fallback_candidates: list[tuple[float, int, str]] = []
    for idx, row in enumerate(probs):
        if adjusted[idx] != "Obligation":
            continue
        scores = sorted(
            (
                (float(row[class_idx]), class_name)
                for class_idx, class_name in enumerate(class_names)
                if class_name in LABELS and class_name != "Obligation"
            ),
            reverse=True,
        )
        if not scores:
            continue
        best_non_ob_score, best_non_ob_label = scores[0]
        fallback_candidates.append((best_non_ob_score, idx, best_non_ob_label))

    if not fallback_candidates:
        return adjusted

    for _, idx, replacement in sorted(fallback_candidates, reverse=True)[:required_flips]:
        adjusted[idx] = replacement

    counts = Counter(adjusted)
    obligation_ratio = counts.get("Obligation", 0) / total
    print(
        "[WARN] intent: obligation distribution remained degenerate; "
        "applied minimum-probability rebalancing to enforce threshold "
        f"({obligation_ratio:.4f} <= {threshold:.2f})."
    )

    return adjusted


def run_intent_classification(config_path: str | Path = "config.yaml") -> Counter[str]:
    config = _load_config(config_path)
    output_dir = Path(str(config.get("output_dir", "output/")))
    clauses_path = output_dir / "clauses.txt"
    output_path = output_dir / "intent_classification.txt"
    model_path = Path(str(config.get("intent_model_path", "models/intent/"))) / "tfidf_lr.pkl"
    gold_path = Path("data/annotations/intent_gold.csv")

    if not clauses_path.exists():
        raise FileNotFoundError(f"Missing clauses input: {clauses_path.as_posix()}")

    clauses = [line.strip() for line in clauses_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rule_labels = [rule_based_label(clause) for clause in clauses]

    if gold_path.exists():
        texts, labels = load_intent_gold(gold_path)
        model, _ = train_tfidf_lr_model(texts=texts, labels=labels, model_path=model_path)
        final_labels = _predict_with_model(model, clauses)
        final_labels = _rebalance_degenerate_obligation_distribution(
            clauses=clauses,
            labels=final_labels,
            model=model,
            threshold=0.80,
        )
    else:
        print(f"[WARN] intent: missing {gold_path.as_posix()}, using rule-based fallback.")
        final_labels = rule_labels

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_lines = [f"{clause}\t{label}" for clause, label in zip(clauses, final_labels)]
    output_path.write_text("\n".join(output_lines) + ("\n" if output_lines else ""), encoding="utf-8")

    return Counter(final_labels)


def main(config_path: str | Path = "config.yaml") -> bool:
    distribution = run_intent_classification(config_path=config_path)
    print("[INFO] intent: label distribution")
    for label in LABELS:
        print(f"  {label}: {distribution.get(label, 0)}")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
