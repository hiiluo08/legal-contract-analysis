from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any


CONDITIONAL_MARKERS = ("nếu", "trường hợp", "khi", "trừ khi", "miễn là")
COORD_CONJUNCTIONS = ("và", "hoặc", "nhưng", "tuy nhiên")
VERB_HINTS = {
    "bàn",
    "bảo",
    "báo",
    "bồi",
    "cam",
    "cấm",
    "cần",
    "có",
    "chịu",
    "chấm",
    "chuyển",
    "cung",
    "đảm",
    "được",
    "giao",
    "giải",
    "gia",
    "hết",
    "hủy",
    "kết",
    "kê",
    "ký",
    "là",
    "nộp",
    "nhận",
    "phải",
    "quyết",
    "sẽ",
    "thanh",
    "thỏa",
    "thực",
    "trả",
    "trừ",
    "vi",
}
VERB_BIGRAMS = {
    ("bàn", "giao"),
    ("bảo", "hiểm"),
    ("bồi", "thường"),
    ("cam", "kết"),
    ("chấm", "dứt"),
    ("cung", "cấp"),
    ("gia", "hạn"),
    ("giải", "quyết"),
    ("hủy", "bỏ"),
    ("kê", "khai"),
    ("ký", "kết"),
    ("thanh", "toán"),
    ("thỏa", "thuận"),
    ("thực", "hiện"),
}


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


def _read_text_file(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="latin-1")


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _token_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _extract_contract_sections(full_text: str) -> list[dict[str, Any]]:
    marker_pattern = re.compile(r"^=== CONTRACT: (?P<name>.+?) ===\s*$", re.MULTILINE)
    matches = list(marker_pattern.finditer(full_text))

    if not matches:
        return [
            {
                "source_file": "unknown.txt",
                "start": 0,
                "end": len(full_text),
                "text": full_text,
            }
        ]

    sections: list[dict[str, Any]] = []
    for idx, match in enumerate(matches):
        content_start = match.end()
        content_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(full_text)
        sections.append(
            {
                "source_file": match.group("name").strip(),
                "start": content_start,
                "end": content_end,
                "text": full_text[content_start:content_end],
            }
        )
    return sections


def _rule1_list_boundaries(text: str) -> list[int]:
    split_points: set[int] = set()
    patterns = (
        r"\n\s*[a-z]\)",
        r"\n\s*\d+\.\d*\s",
        r"\n\s*\d+(?:\.\d+)*\.\s",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            point = match.start() + 1  # split after newline
            if 0 < point < len(text):
                split_points.add(point)
    return sorted(split_points)


def _looks_like_clause_start(next_text: str) -> bool:
    chunk = next_text.lstrip()
    if not chunk:
        return False

    lower = chunk.lower()
    if any(lower.startswith(marker) for marker in CONDITIONAL_MARKERS + COORD_CONJUNCTIONS):
        return True

    if re.match(r"^[a-z]\)", chunk, flags=re.IGNORECASE):
        return True
    if re.match(r"^\d+\.\d*\s", chunk):
        return True
    if re.match(r"^\d+(?:\.\d+)*\.\s", chunk):
        return True

    return chunk[0].isupper()


def _rule2_punctuation_boundaries(text: str) -> list[int]:
    split_points: set[int] = set()

    for match in re.finditer(r"[.;:]", text):
        punct = match.group(0)
        start = match.start()
        end = match.end()

        prev_char = text[start - 1] if start > 0 else ""
        next_char = text[end] if end < len(text) else ""
        if punct == "." and prev_char.isdigit() and next_char.isdigit():
            continue

        tail = text[end:]
        if _looks_like_clause_start(tail):
            split_points.add(end)

    return sorted(split_points)


def _rule3_conditional_boundaries(text: str) -> list[int]:
    split_points: set[int] = set()

    pattern = re.compile(
        r"(?<!\w)(nếu|trường hợp|khi|trừ khi|miễn là)(?=\W|$)",
        flags=re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        point = match.start()
        if point <= 0:
            continue
        if text[:point].strip():
            split_points.add(point)

    return sorted(split_points)


def _is_likely_verb_before(tokens: list[str]) -> bool:
    if not tokens:
        return False
    if len(tokens) >= 2 and (tokens[-2].lower(), tokens[-1].lower()) in VERB_BIGRAMS:
        return True
    return tokens[-1].lower() in VERB_HINTS


def _rule4_coord_boundaries(text: str) -> list[int]:
    split_points: set[int] = set()

    pattern = re.compile(
        r"(?<!\w)(và|hoặc|nhưng|tuy nhiên)(?=\W|$)",
        flags=re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        point = match.start()
        if point <= 0:
            continue

        left = text[:point]
        tokens = re.findall(r"[0-9A-Za-zÀ-ỹĐđ_]+", left, flags=re.UNICODE)
        if _is_likely_verb_before(tokens):
            split_points.add(point)

    return sorted(split_points)


def _apply_rule(
    spans: list[tuple[int, int]],
    text: str,
    finder: callable,
) -> list[tuple[int, int]]:
    updated: list[tuple[int, int]] = []
    for start, end in spans:
        chunk = text[start:end]
        points = [point for point in finder(chunk) if 0 < point < len(chunk)]
        if not points:
            updated.append((start, end))
            continue

        boundaries = [0, *sorted(set(points)), len(chunk)]
        for idx in range(len(boundaries) - 1):
            left = start + boundaries[idx]
            right = start + boundaries[idx + 1]
            if right > left:
                updated.append((left, right))
    return updated


def _starts_with_conditional(text: str) -> bool:
    return (
        re.match(r"^(nếu|trường hợp|khi|trừ khi|miễn là)\b", text, flags=re.IGNORECASE)
        is not None
    )


def _is_if_then_pair(left_clause: str, right_clause: str) -> bool:
    if not _starts_with_conditional(left_clause):
        return False

    right_lower = right_clause.lower()
    if re.match(r"^thì\b", right_lower):
        return True

    first_tokens = " ".join(right_lower.split()[:6])
    return " thì " in f" {first_tokens} "


def _merge_short_clauses(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        start, end = _trim_span(text, start, end)
        if start >= end:
            continue

        clause_text = _normalize_text(text[start:end])
        if merged and _token_count(clause_text) < 5:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _merge_if_then_pairs(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    idx = 0
    while idx < len(spans):
        if idx + 1 < len(spans):
            left = spans[idx]
            right = spans[idx + 1]
            left_text = _normalize_text(text[left[0] : left[1]])
            right_text = _normalize_text(text[right[0] : right[1]])
            if _is_if_then_pair(left_text, right_text):
                if _token_count(left_text) < 10 or _token_count(right_text) < 10:
                    merged.append((left[0], right[1]))
                    idx += 2
                    continue

        merged.append(spans[idx])
        idx += 1
    return merged


def _split_contract(contract_text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = [(0, len(contract_text))]
    spans = _apply_rule(spans, contract_text, _rule1_list_boundaries)
    spans = _apply_rule(spans, contract_text, _rule2_punctuation_boundaries)
    spans = _apply_rule(spans, contract_text, _rule3_conditional_boundaries)
    spans = _apply_rule(spans, contract_text, _rule4_coord_boundaries)

    spans = [_trim_span(contract_text, start, end) for start, end in spans]
    spans = [(start, end) for start, end in spans if start < end]

    spans = _merge_short_clauses(contract_text, spans)
    spans = _merge_if_then_pairs(contract_text, spans)
    spans = _merge_short_clauses(contract_text, spans)
    return spans


def split_and_write(config_path: str | Path = "config.yaml") -> tuple[int, list[str]]:
    config = _load_config(config_path)
    input_path = Path(str(config.get("input_file", "input/raw_contracts.txt")))
    output_dir = Path(str(config.get("output_dir", "output/")))
    output_dir.mkdir(parents=True, exist_ok=True)

    clauses_path = output_dir / "clauses.txt"
    meta_path = output_dir / "clauses_meta.jsonl"

    full_text = _read_text_file(input_path)
    sections = _extract_contract_sections(full_text)

    clause_texts: list[str] = []
    meta_rows: list[dict[str, Any]] = []
    clause_index = 1

    for section in sections:
        source_file = str(section["source_file"])
        base_offset = int(section["start"])
        contract_text = str(section["text"])

        spans = _split_contract(contract_text)
        for start, end in spans:
            clause_text = _normalize_text(contract_text[start:end])
            if not clause_text:
                continue

            clause_id = f"c{clause_index:03d}"
            clause_index += 1
            global_start = base_offset + start
            global_end = base_offset + end

            clause_texts.append(clause_text)
            meta_rows.append(
                {
                    "clause_id": clause_id,
                    "source_file": source_file,
                    "char_start": global_start,
                    "char_end": global_end,
                }
            )

    clauses_path.write_text("\n".join(clause_texts) + ("\n" if clause_texts else ""), encoding="utf-8")
    with meta_path.open("w", encoding="utf-8") as meta_file:
        for row in meta_rows:
            meta_file.write(json.dumps(row, ensure_ascii=False) + "\n")

    return len(clause_texts), clause_texts[:5]


def main(config_path: str | Path = "config.yaml") -> bool:
    total, first_five = split_and_write(config_path=config_path)
    print(f"[INFO] clause_split: total clauses={total}")
    print("[INFO] clause_split: first 5 clauses:")
    encoding = sys.stdout.encoding or "utf-8"
    for idx, clause in enumerate(first_five, start=1):
        safe_clause = clause.encode(encoding, errors="replace").decode(encoding, errors="replace")
        print(f"  {idx}. {safe_clause}")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
