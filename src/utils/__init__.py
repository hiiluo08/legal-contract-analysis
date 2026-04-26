from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_clauses(path: str | Path) -> list[dict]:
    """Load clause text and metadata from clauses.txt + clauses_meta.jsonl."""
    clauses_path = Path(path)
    meta_path = clauses_path.with_name("clauses_meta.jsonl")

    if not clauses_path.exists():
        raise FileNotFoundError(f"Missing clauses file: {clauses_path}")

    clauses = [
        line.strip()
        for line in clauses_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    meta_rows: list[dict[str, Any]] = []
    if meta_path.exists():
        for raw_line in meta_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            meta_rows.append(json.loads(line))

    results: list[dict[str, Any]] = []
    for idx, text in enumerate(clauses, start=1):
        row: dict[str, Any] = {}
        if idx - 1 < len(meta_rows):
            row.update(meta_rows[idx - 1])
        row.setdefault("clause_id", f"c{idx:03d}")
        row["text"] = text
        results.append(row)

    return results


def save_json(data: Any, path: str | Path) -> None:
    """Save JSON data with UTF-8 and stable formatting."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")
