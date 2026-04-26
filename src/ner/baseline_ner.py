from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.utils import load_clauses, save_json


VALID_LABELS = ("PARTY", "MONEY", "DATE", "RATE", "PENALTY", "LAW")
GAZETTEER_PARTY = (
    "Bên A",
    "Bên B",
    "Người lao động",
    "Người sử dụng lao động",
)
PENALTY_KEYWORDS = ("mức phạt", "phạt vi phạm", "bồi thường", "phạt")
STRONG_PENALTY_KEYWORDS = {"phạt vi phạm", "bồi thường"}

BOUNDARY_CLASS = r"\s,.;:!?()\[\]{}\"'“”‘’"
LEFT_BOUNDARY = rf"(?:(?<=^)|(?<=[{BOUNDARY_CLASS}]))"
RIGHT_BOUNDARY = rf"(?=$|(?=[{BOUNDARY_CLASS}]))"


def _with_token_boundaries(pattern: str) -> str:
    return rf"{LEFT_BOUNDARY}(?:{pattern}){RIGHT_BOUNDARY}"


VI_WORD = r"[\wÀ-ỹĐđ]+"
LAW_TITLE_PATTERN = rf"{VI_WORD}(?:\s+{VI_WORD}){{0,6}}"

MONEY_PATTERN = re.compile(
    _with_token_boundaries(r"\d[\d.,]*\s*(?:VNĐ|đồng|USD|triệu|tỷ)"),
    flags=re.IGNORECASE,
)
DATE_PATTERNS = (
    re.compile(
        _with_token_boundaries(r"ngày\s+\d{1,2}[/\-]\d{1,2}(?:[/\-]\d{4})?"),
        flags=re.IGNORECASE,
    ),
    re.compile(
        _with_token_boundaries(r"(?:trước|sau|trong vòng)\s+\d+\s+ngày"),
        flags=re.IGNORECASE,
    ),
)
RATE_PATTERN = re.compile(
    _with_token_boundaries(r"\d+(?:[.,]\d+)?%(?:/(?:năm|tháng|ngày))?"),
    flags=re.IGNORECASE,
)
PARTY_REGEX_PATTERN = re.compile(_with_token_boundaries(r"Bên\s+[A-ZĐ]"), flags=re.IGNORECASE)
PARTY_GAZETTEER_PATTERNS = tuple(
    re.compile(_with_token_boundaries(re.escape(item)), flags=re.IGNORECASE) for item in GAZETTEER_PARTY
)
LAW_PATTERNS = (
    re.compile(
        _with_token_boundaries(
            rf"(?:Điều|Khoản)\s+\d+(?:\s+(?:Luật|Bộ luật)\s+{LAW_TITLE_PATTERN})?"
        ),
        flags=re.IGNORECASE,
    ),
    re.compile(_with_token_boundaries(rf"Luật\s+{LAW_TITLE_PATTERN}(?:\s+\d{{4}})?"), flags=re.IGNORECASE),
    re.compile(_with_token_boundaries(rf"Bộ luật\s+{LAW_TITLE_PATTERN}(?:\s+\d{{4}})?"), flags=re.IGNORECASE),
)
PENALTY_KEYWORD_PATTERN = re.compile(
    "|".join(
        _with_token_boundaries(re.escape(item))
        for item in sorted(PENALTY_KEYWORDS, key=len, reverse=True)
    ),
    flags=re.IGNORECASE,
)
TOKEN_PATTERN = re.compile(r"\S+")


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


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _collect_regex_entities(text: str, label: str, pattern: re.Pattern[str]) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    for match in pattern.finditer(text):
        start, end = match.span()
        value = _normalize_space(text[start:end])
        if not value:
            continue
        entities.append({"start": start, "end": end, "text": value, "label": label})
    return entities


def _collect_party_entities(text: str) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []

    for pattern in PARTY_GAZETTEER_PATTERNS:
        entities.extend(_collect_regex_entities(text, "PARTY", pattern))

    entities.extend(_collect_regex_entities(text, "PARTY", PARTY_REGEX_PATTERN))
    return entities


def _token_spans(text: str) -> list[tuple[int, int]]:
    return [match.span() for match in TOKEN_PATTERN.finditer(text)]


def _char_to_token_index(spans: list[tuple[int, int]], char_pos: int) -> int:
    for idx, (start, end) in enumerate(spans):
        if start <= char_pos < end:
            return idx
    return len(spans) - 1


def _collect_penalty_entities(text: str) -> list[dict[str, Any]]:
    spans = _token_spans(text)
    if not spans:
        return []

    matches: list[dict[str, Any]] = []
    for match in PENALTY_KEYWORD_PATTERN.finditer(text):
        start_char, end_char = match.span()
        start_token = _char_to_token_index(spans, start_char)
        end_token = _char_to_token_index(spans, max(start_char, end_char - 1))
        value = _normalize_space(text[start_char:end_char])
        if not value:
            continue
        matches.append(
            {
                "start": start_char,
                "end": end_char,
                "text": value,
                "token_start": start_token,
                "token_end": end_token,
            }
        )

    if not matches:
        return []

    entities: list[dict[str, Any]] = []
    for idx, item in enumerate(matches):
        keyword_text = str(item["text"]).lower()
        is_strong = keyword_text in STRONG_PENALTY_KEYWORDS
        has_neighbor_in_window = any(
            idx != j and abs(int(other["token_start"]) - int(item["token_start"])) <= 10
            for j, other in enumerate(matches)
        )
        if is_strong or has_neighbor_in_window:
            entities.append(
                {
                    "start": int(item["start"]),
                    "end": int(item["end"]),
                    "text": str(item["text"]),
                    "label": "PENALTY",
                }
            )
    return entities


def _suppress_same_label_overlaps(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entity in entities:
        grouped.setdefault(str(entity["label"]), []).append(entity)

    kept: list[dict[str, Any]] = []
    for items in grouped.values():
        chosen: list[dict[str, Any]] = []
        for entity in sorted(items, key=lambda item: (-(item["end"] - item["start"]), item["start"], item["end"])):
            has_overlap = any(
                entity["start"] < existing["end"] and existing["start"] < entity["end"]
                for existing in chosen
            )
            if not has_overlap:
                chosen.append(entity)
        kept.extend(chosen)
    return sorted(kept, key=lambda item: (item["start"], item["end"], item["label"]))


def _deduplicate_entities(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, int, int, str]] = set()
    deduped: list[dict[str, Any]] = []
    for entity in sorted(entities, key=lambda item: (item["start"], item["end"], item["label"])):
        key = (entity["label"], entity["start"], entity["end"], entity["text"].lower())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(entity)
    return deduped


def _extract_entities(text: str) -> list[dict[str, str]]:
    entities: list[dict[str, Any]] = []

    entities.extend(_collect_regex_entities(text, "MONEY", MONEY_PATTERN))
    for pattern in DATE_PATTERNS:
        entities.extend(_collect_regex_entities(text, "DATE", pattern))
    entities.extend(_collect_regex_entities(text, "RATE", RATE_PATTERN))
    entities.extend(_collect_party_entities(text))
    for pattern in LAW_PATTERNS:
        entities.extend(_collect_regex_entities(text, "LAW", pattern))
    entities.extend(_collect_penalty_entities(text))

    deduped = _deduplicate_entities(_suppress_same_label_overlaps(entities))
    return [{"text": item["text"], "label": item["label"]} for item in deduped]


def run_span_regression_test() -> bool:
    test_cases = [
        (
            "Bên A phải trả 10.000.000 VNĐ trước ngày 05/01/2026.",
            [
                {"text": "Bên A", "label": "PARTY"},
                {"text": "10.000.000 VNĐ", "label": "MONEY"},
                {"text": "ngày 05/01/2026", "label": "DATE"},
            ],
        ),
        (
            "Nếu Bên B vi phạm, mức phạt 5% áp dụng theo Điều 7 Luật Thương mại.",
            [
                {"text": "Bên B", "label": "PARTY"},
                {"text": "5%", "label": "RATE"},
                {"text": "Điều 7 Luật Thương mại", "label": "LAW"},
            ],
        ),
        (
            "Bên A không được chuyển nhượng hợp đồng.",
            [{"text": "Bên A", "label": "PARTY"}],
        ),
    ]

    all_passed = True
    for idx, (text, expected) in enumerate(test_cases, start=1):
        actual = _extract_entities(text)
        if actual != expected:
            all_passed = False
            print(f"[TEST][FAIL] case={idx}")
            print(f"  text     : {text}")
            print(f"  expected : {expected}")
            print(f"  actual   : {actual}")

    if all_passed:
        print("[TEST][PASS] ner span regression (3/3)")
    return all_passed


def run_baseline_ner(config_path: str | Path = "config.yaml") -> tuple[list[dict[str, Any]], Counter[str]]:
    config = _load_config(config_path)
    output_dir = Path(str(config.get("output_dir", "output/")))
    clauses_path = output_dir / "clauses.txt"
    ner_output_path = output_dir / "ner_results.json"

    clauses = load_clauses(clauses_path)
    results: list[dict[str, Any]] = []
    label_counter: Counter[str] = Counter()

    for clause in clauses:
        clause_id = str(clause.get("clause_id", ""))
        text = str(clause.get("text", ""))
        entities = _extract_entities(text)
        for entity in entities:
            label_counter[entity["label"]] += 1

        results.append(
            {
                "clause_id": clause_id,
                "text": text,
                "entities": entities,
            }
        )

    save_json(results, ner_output_path)
    return results, label_counter


def main(config_path: str | Path = "config.yaml") -> bool:
    results, label_counter = run_baseline_ner(config_path=config_path)
    print(f"[INFO] ner: clauses={len(results)}")
    print("[INFO] ner: entity count per label:")
    for label in VALID_LABELS:
        print(f"  {label}: {label_counter.get(label, 0)}")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
