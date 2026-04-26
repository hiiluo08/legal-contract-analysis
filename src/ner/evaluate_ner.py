from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.ner.baseline_ner import DATE_PATTERNS, MONEY_PATTERN, RATE_PATTERN, VALID_LABELS


EVAL_LABELS = ("PARTY", "MONEY", "DATE", "RATE")
ERROR_LABELS = ("PARTY", "MONEY")
KNOWN_PARTY_STRINGS = (
    "Bên A",
    "Bên B",
    "Người lao động",
    "Người sử dụng lao động",
)
BOUNDARY_CLASS = r"\s,.;:!?()\[\]{}\"'“”‘’"
LEFT_BOUNDARY = rf"(?:(?<=^)|(?<=[{BOUNDARY_CLASS}]))"
RIGHT_BOUNDARY = rf"(?=$|(?=[{BOUNDARY_CLASS}]))"
HEADER_MARKER_PATTERN = re.compile(r"\(\s*BÊN\s+[A-ZĐ]\s*\)", flags=re.IGNORECASE)
HEADER_NAME_CAPTURE = re.compile(
    r"([^\n:;]{3,180}?)\s*\(\s*BÊN\s+[A-ZĐ]\s*\)",
    flags=re.IGNORECASE,
)
KNOWN_PARTY_PATTERNS = tuple(
    re.compile(
        rf"{LEFT_BOUNDARY}(?:{re.escape(item)}){RIGHT_BOUNDARY}",
        flags=re.IGNORECASE,
    )
    for item in KNOWN_PARTY_STRINGS
)
GENERIC_BEN_PATTERN = re.compile(
    rf"{LEFT_BOUNDARY}(?:Bên\s+[A-ZĐ]){RIGHT_BOUNDARY}",
    flags=re.IGNORECASE,
)


def _safe_print(text: str) -> None:
    encoding = sys.stdout.encoding or "utf-8"
    print(text.encode(encoding, errors="replace").decode(encoding, errors="replace"))


def _load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path.as_posix()}")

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


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalize_key(text: str) -> str:
    return _normalize_space(text).casefold()


def _safe_divide(num: int, den: int) -> float:
    return (num / den) if den else 0.0


def _load_intent_clause_ids(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing intent annotation file: {path.as_posix()}")

    clause_ids: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            clause_id = str(row.get("clause_id", "")).strip()
            if clause_id:
                clause_ids.append(clause_id)
    if not clause_ids:
        raise ValueError("No valid clause_id rows found in intent_gold.csv")
    return clause_ids


def _load_ner_predictions(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing NER output: {path.as_posix()}")

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("output/ner_results.json must be a JSON array.")

    mapped: dict[str, dict[str, Any]] = {}
    for row in data:
        if not isinstance(row, dict):
            continue
        clause_id = str(row.get("clause_id", "")).strip()
        if clause_id:
            mapped[clause_id] = row
    return mapped


def _spans_to_counter(spans: list[str]) -> tuple[Counter[str], dict[str, str]]:
    counter: Counter[str] = Counter()
    display_map: dict[str, str] = {}
    for span in spans:
        display = _normalize_space(str(span))
        key = _normalize_key(display)
        if not key:
            continue
        counter[key] += 1
        display_map.setdefault(key, display)
    return counter, display_map


def _collect_matches(text: str, pattern: re.Pattern[str]) -> list[str]:
    spans: list[str] = []
    for match in pattern.finditer(text):
        start, end = match.span()
        candidate = _normalize_space(text[start:end])
        if candidate:
            spans.append(candidate)
    return spans


def _collect_regex_entities(text: str) -> dict[str, list[str]]:
    date_spans: list[str] = []
    for pattern in DATE_PATTERNS:
        date_spans.extend(_collect_matches(text, pattern))

    return {
        "MONEY": _collect_matches(text, MONEY_PATTERN),
        "DATE": date_spans,
        "RATE": _collect_matches(text, RATE_PATTERN),
    }


def _cleanup_header_name(text: str) -> str:
    cleaned = _normalize_space(text)
    cleaned = cleaned.strip(" -,:;.")
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if len(cleaned) < 4:
        return ""
    return cleaned


def _extract_header_party_names(text: str) -> list[str]:
    names: list[str] = []
    if not HEADER_MARKER_PATTERN.search(text):
        return names

    for match in HEADER_NAME_CAPTURE.finditer(text):
        raw = str(match.group(1))
        cleaned = _cleanup_header_name(raw)
        if cleaned:
            names.append(cleaned)
    return names


def _build_header_party_patterns(texts: list[str]) -> dict[str, re.Pattern[str]]:
    all_names: dict[str, str] = {}
    for text in texts:
        for name in _extract_header_party_names(text):
            key = _normalize_key(name)
            if key:
                all_names.setdefault(key, name)

    patterns: dict[str, re.Pattern[str]] = {}
    for key, name in all_names.items():
        patterns[key] = re.compile(
            rf"{LEFT_BOUNDARY}(?:{re.escape(name)}){RIGHT_BOUNDARY}",
            flags=re.IGNORECASE,
        )
    return patterns


def _collect_party_gold(text: str, header_name_patterns: dict[str, re.Pattern[str]]) -> list[str]:
    spans: list[str] = []

    for pattern in KNOWN_PARTY_PATTERNS:
        spans.extend(_collect_matches(text, pattern))
    spans.extend(_collect_matches(text, GENERIC_BEN_PATTERN))

    for pattern in header_name_patterns.values():
        spans.extend(_collect_matches(text, pattern))

    return spans


def _collect_predicted_spans_by_label(entities: list[dict[str, Any]]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {label: [] for label in VALID_LABELS}
    for entity in entities:
        if not isinstance(entity, dict):
            continue
        label = str(entity.get("label", "")).strip()
        text = str(entity.get("text", "")).strip()
        if label in grouped and text:
            grouped[label].append(text)
    return grouped


def _build_heuristic_gold_spans(
    text: str,
    header_name_patterns: dict[str, re.Pattern[str]],
) -> dict[str, list[str]]:
    regex_spans = _collect_regex_entities(text)
    spans: dict[str, list[str]] = {label: [] for label in VALID_LABELS}
    spans["PARTY"] = _collect_party_gold(text, header_name_patterns)
    spans["MONEY"] = regex_spans["MONEY"]
    spans["DATE"] = regex_spans["DATE"]
    spans["RATE"] = regex_spans["RATE"]
    return spans


def _update_error_store(
    label: str,
    clause_id: str,
    clause_text: str,
    pred_counter: Counter[str],
    gold_counter: Counter[str],
    pred_display: dict[str, str],
    gold_display: dict[str, str],
    store: dict[str, dict[str, Counter[str]]],
    store_examples: dict[str, dict[str, dict[str, tuple[str, str]]]],
    display_store: dict[str, dict[str, str]],
) -> None:
    for key in set(pred_counter) | set(gold_counter):
        pred_count = pred_counter.get(key, 0)
        gold_count = gold_counter.get(key, 0)

        if pred_count > gold_count:
            diff = pred_count - gold_count
            store[label]["fp"][key] += diff
            store_examples[label]["fp"].setdefault(key, (clause_id, clause_text))
            display_store[label].setdefault(key, pred_display.get(key, key))

        if gold_count > pred_count:
            diff = gold_count - pred_count
            store[label]["fn"][key] += diff
            store_examples[label]["fn"].setdefault(key, (clause_id, clause_text))
            display_store[label].setdefault(key, gold_display.get(key, key))


def _print_top_errors(
    label: str,
    error_type: str,
    counts: Counter[str],
    examples: dict[str, tuple[str, str]],
    display_map: dict[str, str],
    top_k: int = 5,
) -> None:
    _safe_print(f"\nTop-{top_k} {error_type} for {label}:")
    if not counts:
        _safe_print("  (none)")
        return

    for rank, (key, count) in enumerate(counts.most_common(top_k), start=1):
        clause_id, clause_text = examples.get(key, ("", ""))
        display = display_map.get(key, key)
        snippet = _normalize_space(clause_text)
        if len(snippet) > 120:
            snippet = snippet[:117] + "..."
        _safe_print(
            f"{rank}. count={count} | span='{display}' | clause_id={clause_id} | text='{snippet}'"
        )


def evaluate(config_path: str | Path = "config.yaml") -> bool:
    config = _load_config(config_path)
    output_dir = Path(str(config.get("output_dir", "output/")))

    intent_gold_path = Path("data/annotations/intent_gold.csv")
    ner_output_path = output_dir / "ner_results.json"

    clause_ids = _load_intent_clause_ids(intent_gold_path)
    pred_by_clause = _load_ner_predictions(ner_output_path)

    eval_clause_ids: list[str] = []
    missing_clause_ids: list[str] = []
    eval_texts: list[str] = []
    for clause_id in clause_ids:
        row = pred_by_clause.get(clause_id)
        if row is None:
            missing_clause_ids.append(clause_id)
            continue
        eval_clause_ids.append(clause_id)
        eval_texts.append(str(row.get("text", "")))

    if not eval_clause_ids:
        raise ValueError("No overlapping clause_id between intent_gold.csv and ner_results.json.")

    header_party_patterns = _build_header_party_patterns(eval_texts)

    metric_counts: dict[str, dict[str, int]] = {
        label: {"tp": 0, "fp": 0, "fn": 0, "pred_total": 0, "gold_total": 0}
        for label in VALID_LABELS
    }

    error_store: dict[str, dict[str, Counter[str]]] = {
        label: {"fp": Counter(), "fn": Counter()} for label in ERROR_LABELS
    }
    error_examples: dict[str, dict[str, dict[str, tuple[str, str]]]] = {
        label: {"fp": {}, "fn": {}} for label in ERROR_LABELS
    }
    display_store: dict[str, dict[str, str]] = {label: {} for label in ERROR_LABELS}

    for clause_id in eval_clause_ids:
        row = pred_by_clause[clause_id]
        text = str(row.get("text", ""))
        entities = row.get("entities", [])
        if not isinstance(entities, list):
            entities = []

        pred_spans_by_label = _collect_predicted_spans_by_label(entities)
        gold_spans_by_label = _build_heuristic_gold_spans(text, header_party_patterns)

        for label in VALID_LABELS:
            pred_counter, pred_display = _spans_to_counter(pred_spans_by_label.get(label, []))

            if label in EVAL_LABELS:
                gold_counter, gold_display = _spans_to_counter(gold_spans_by_label.get(label, []))
            else:
                gold_counter, gold_display = Counter(), {}

            tp = sum(
                min(pred_counter[item], gold_counter[item])
                for item in set(pred_counter) | set(gold_counter)
            )
            fp = sum(pred_counter.values()) - tp
            fn = sum(gold_counter.values()) - tp

            metric_counts[label]["tp"] += tp
            metric_counts[label]["fp"] += fp
            metric_counts[label]["fn"] += fn
            metric_counts[label]["pred_total"] += sum(pred_counter.values())
            metric_counts[label]["gold_total"] += sum(gold_counter.values())

            if label in ERROR_LABELS:
                _update_error_store(
                    label=label,
                    clause_id=clause_id,
                    clause_text=text,
                    pred_counter=pred_counter,
                    gold_counter=gold_counter,
                    pred_display=pred_display,
                    gold_display=gold_display,
                    store=error_store,
                    store_examples=error_examples,
                    display_store=display_store,
                )

    _safe_print(
        f"[INFO] evaluate_ner: intent clauses={len(clause_ids)}, "
        f"matched={len(eval_clause_ids)}, missing={len(missing_clause_ids)}"
    )
    if missing_clause_ids:
        _safe_print(
            "[WARN] evaluate_ner: first missing clause_ids: "
            + ", ".join(missing_clause_ids[:10])
        )

    _safe_print(
        f"[INFO] evaluate_ner: header-party names detected={len(header_party_patterns)}"
    )
    _safe_print(
        "[INFO] evaluate_ner: heuristic gold is available for PARTY/MONEY/DATE/RATE; "
        "LAW/PENALTY have no heuristic gold in this evaluator."
    )

    _safe_print("\nPer-label entity-level metrics (exact match):")
    _safe_print("Label\tPrecision\tRecall\tF1\tTP\tFP\tFN")
    for label in VALID_LABELS:
        tp = metric_counts[label]["tp"]
        fp = metric_counts[label]["fp"]
        fn = metric_counts[label]["fn"]
        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2 * precision * recall, precision + recall) if (precision + recall) else 0.0
        _safe_print(
            f"{label}\t{precision:.4f}\t{recall:.4f}\t{f1:.4f}\t{tp}\t{fp}\t{fn}"
        )

    _safe_print("\nTotal entity count per label:")
    for label in VALID_LABELS:
        _safe_print(
            f"{label}: predicted={metric_counts[label]['pred_total']} "
            f"| heuristic_gold={metric_counts[label]['gold_total']}"
        )

    for label in ERROR_LABELS:
        _print_top_errors(
            label=label,
            error_type="false positives",
            counts=error_store[label]["fp"],
            examples=error_examples[label]["fp"],
            display_map=display_store[label],
            top_k=5,
        )
        _print_top_errors(
            label=label,
            error_type="false negatives",
            counts=error_store[label]["fn"],
            examples=error_examples[label]["fn"],
            display_map=display_store[label],
            top_k=5,
        )

    return True


def main(config_path: str | Path = "config.yaml") -> int:
    return 0 if evaluate(config_path=config_path) else 1


if __name__ == "__main__":
    raise SystemExit(main())
