from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROLES = ("Agent", "Theme", "Recipient", "Time", "Condition")
GOLD_PATH = Path("data/annotations/srl_gold.jsonl")
PRED_PATH = Path("output/srl_results.json")


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def _safe_divide(num: int, den: int) -> float:
    return (num / den) if den else 0.0


def _load_gold(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing SRL gold file: {path.as_posix()}")

    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        if isinstance(row, dict):
            rows.append(row)
    if not rows:
        raise ValueError("srl_gold.jsonl has no valid rows.")
    return rows


def _load_predictions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing SRL prediction file: {path.as_posix()}")

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("output/srl_results.json must be a JSON array.")
    rows = [row for row in data if isinstance(row, dict)]
    if not rows:
        raise ValueError("output/srl_results.json has no valid rows.")
    return rows


def _alignment_score(gold: dict[str, Any], pred: dict[str, Any]) -> int:
    score = 0
    if _normalize_text(pred.get("predicate", "")) == _normalize_text(gold.get("predicate", "")):
        score += 100

    gold_roles = gold.get("roles", {})
    pred_roles = pred.get("roles", {})
    if not isinstance(gold_roles, dict):
        gold_roles = {}
    if not isinstance(pred_roles, dict):
        pred_roles = {}

    for role in ROLES:
        gold_value = _normalize_text(gold_roles.get(role, ""))
        pred_value = _normalize_text(pred_roles.get(role, ""))
        if gold_value and pred_value and gold_value == pred_value:
            score += 5
        elif (not gold_value) and (not pred_value):
            score += 1
    return score


def _align_frames(
    gold_frames: list[dict[str, Any]],
    pred_frames: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    pred_by_clause: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pred in pred_frames:
        clause_id = str(pred.get("clause_id", "")).strip()
        if clause_id:
            pred_by_clause[clause_id].append(pred)

    used_indexes: dict[str, set[int]] = defaultdict(set)
    aligned: list[tuple[dict[str, Any], dict[str, Any] | None]] = []

    for gold in gold_frames:
        clause_id = str(gold.get("clause_id", "")).strip()
        candidates = pred_by_clause.get(clause_id, [])
        available = [idx for idx in range(len(candidates)) if idx not in used_indexes[clause_id]]
        if not available:
            aligned.append((gold, None))
            continue

        best_idx = max(available, key=lambda idx: _alignment_score(gold, candidates[idx]))
        used_indexes[clause_id].add(best_idx)
        aligned.append((gold, candidates[best_idx]))

    return aligned


def evaluate() -> bool:
    gold_frames = _load_gold(GOLD_PATH)
    pred_frames = _load_predictions(PRED_PATH)

    gold_clause_ids = {str(item.get("clause_id", "")).strip() for item in gold_frames}
    filtered_pred_frames = [
        row
        for row in pred_frames
        if str(row.get("clause_id", "")).strip() in gold_clause_ids
    ]

    aligned_pairs = _align_frames(gold_frames, filtered_pred_frames)
    total = len(aligned_pairs)
    if total == 0:
        raise ValueError("No aligned SRL frames to evaluate.")

    predicate_correct = 0
    full_frame_exact = 0
    role_stats: dict[str, dict[str, int]] = {
        role: {"tp": 0, "fp": 0, "fn": 0} for role in ROLES
    }
    error_counter: Counter[str] = Counter()

    for gold, pred in aligned_pairs:
        gold_roles = gold.get("roles", {})
        if not isinstance(gold_roles, dict):
            gold_roles = {}

        if pred is None:
            error_counter["MissingPrediction"] += 1
            for role in ROLES:
                gold_value = _normalize_text(gold_roles.get(role, ""))
                if gold_value:
                    role_stats[role]["fn"] += 1
                    error_counter[f"MissingRole:{role}"] += 1
            continue

        pred_roles = pred.get("roles", {})
        if not isinstance(pred_roles, dict):
            pred_roles = {}

        gold_predicate = _normalize_text(gold.get("predicate", ""))
        pred_predicate = _normalize_text(pred.get("predicate", ""))
        if gold_predicate == pred_predicate:
            predicate_correct += 1
        else:
            error_counter["PredicateMismatch"] += 1

        frame_roles_exact = True
        for role in ROLES:
            gold_value = _normalize_text(gold_roles.get(role, ""))
            pred_value = _normalize_text(pred_roles.get(role, ""))

            if gold_value and pred_value:
                if gold_value == pred_value:
                    role_stats[role]["tp"] += 1
                else:
                    role_stats[role]["fp"] += 1
                    role_stats[role]["fn"] += 1
                    error_counter[f"WrongRoleSpan:{role}"] += 1
                    frame_roles_exact = False
            elif gold_value and not pred_value:
                role_stats[role]["fn"] += 1
                error_counter[f"MissingRole:{role}"] += 1
                frame_roles_exact = False
            elif pred_value and not gold_value:
                role_stats[role]["fp"] += 1
                error_counter[f"SpuriousRole:{role}"] += 1
                frame_roles_exact = False

        if frame_roles_exact:
            full_frame_exact += 1

    predicate_accuracy = _safe_divide(predicate_correct, total)
    full_frame_rate = _safe_divide(full_frame_exact, total)

    print(
        f"[INFO] evaluate_srl: gold_frames={len(gold_frames)}, "
        f"pred_frames_filtered={len(filtered_pred_frames)}, aligned={total}"
    )
    print(f"Predicate identification accuracy: {predicate_accuracy:.4f} ({predicate_correct}/{total})")

    print("\nPer-role exact-span metrics:")
    print("Role\tPrecision\tRecall\tF1\tTP\tFP\tFN")
    for role in ROLES:
        tp = role_stats[role]["tp"]
        fp = role_stats[role]["fp"]
        fn = role_stats[role]["fn"]
        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2 * precision * recall, precision + recall) if (precision + recall) else 0.0
        print(f"{role}\t{precision:.4f}\t{recall:.4f}\t{f1:.4f}\t{tp}\t{fp}\t{fn}")

    print(f"\nFull frame exact match rate: {full_frame_rate:.4f} ({full_frame_exact}/{total})")

    print("\nTop-4 common error types:")
    if not error_counter:
        fallback = [
            ("PredicateMismatch", 0),
            ("MissingRole", 0),
            ("WrongRoleSpan", 0),
            ("SpuriousRole", 0),
        ]
        for idx, (error_name, count) in enumerate(fallback, start=1):
            print(f"{idx}. {error_name}: {count} ({_safe_divide(count, total):.4f})")
    else:
        for idx, (error_name, count) in enumerate(error_counter.most_common(4), start=1):
            print(f"{idx}. {error_name}: {count} ({_safe_divide(count, total):.4f})")

    return True


def main() -> int:
    return 0 if evaluate() else 1


if __name__ == "__main__":
    raise SystemExit(main())
