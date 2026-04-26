from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

from src.qa._console import enable_utf8_stdout


enable_utf8_stdout()


ROLE_KEYS = ("Agent", "Theme", "Recipient", "Time", "Condition")


def _normalize_nfc(value: Any) -> str:
    return unicodedata.normalize("NFC", str(value or ""))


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


def _require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path.as_posix()}")
    return path


def _read_non_empty_lines(path: Path) -> list[str]:
    return [_normalize_nfc(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_json_array(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array: {path.as_posix()}")
    return [item for item in data if isinstance(item, dict)]


def _read_intent_labels(path: Path) -> list[str]:
    labels: list[str] = []
    for line in _read_non_empty_lines(path):
        if "\t" in line:
            _, label = line.rsplit("\t", 1)
            labels.append(_normalize_nfc(label.strip()))
        else:
            labels.append("")
    return labels


def _read_source_contracts(meta_path: Path) -> list[str]:
    if not meta_path.exists():
        return []

    contracts: list[str] = []
    for raw_line in meta_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            contracts.append("unknown")
            continue
        source_file = _normalize_nfc(str(row.get("source_file", "")).strip())
        contracts.append(source_file if source_file else "unknown")
    return contracts


def _normalize_entities(entities: Any) -> list[dict[str, str]]:
    if not isinstance(entities, list):
        return []
    normalized: list[dict[str, str]] = []
    for item in entities:
        if not isinstance(item, dict):
            continue
        text = _normalize_nfc(str(item.get("text", "")).strip())
        label = _normalize_nfc(str(item.get("label", "")).strip())
        if not text or not label:
            continue
        normalized.append({"text": text, "label": label})
    return normalized


def _normalize_srl(srl_row: Any) -> dict[str, Any]:
    if not isinstance(srl_row, dict):
        return {"predicate": "", "roles": {}}

    predicate = _normalize_nfc(str(srl_row.get("predicate", "")).strip())
    raw_roles = srl_row.get("roles", {})
    roles: dict[str, str] = {}
    if isinstance(raw_roles, dict):
        for key in ROLE_KEYS:
            value = _normalize_nfc(str(raw_roles.get(key, "")).strip())
            if value:
                roles[key] = value
    return {"predicate": predicate, "roles": roles}


def load_knowledge_base(config_path: str | Path = "config.yaml") -> list[dict]:
    config = _load_config(config_path)
    output_dir = Path(str(config.get("output_dir", "output/")))

    clauses_path = _require_file(output_dir / "clauses.txt")
    srl_path = _require_file(output_dir / "srl_results.json")
    ner_path = _require_file(output_dir / "ner_results.json")
    intent_path = _require_file(output_dir / "intent_classification.txt")
    meta_path = output_dir / "clauses_meta.jsonl"

    clauses = _read_non_empty_lines(clauses_path)
    srl_rows = _read_json_array(srl_path)
    ner_rows = _read_json_array(ner_path)
    intent_labels = _read_intent_labels(intent_path)
    source_contracts = _read_source_contracts(meta_path)

    kb: list[dict[str, Any]] = []
    for idx, clause_text in enumerate(clauses):
        intent = intent_labels[idx] if idx < len(intent_labels) else ""

        ner_entities = []
        if idx < len(ner_rows):
            ner_entities = _normalize_entities(ner_rows[idx].get("entities", []))

        srl = {"predicate": "", "roles": {}}
        if idx < len(srl_rows):
            srl = _normalize_srl(srl_rows[idx])

        source_contract = "unknown"
        if idx < len(source_contracts):
            value = _normalize_nfc(source_contracts[idx]).strip()
            source_contract = value if value else "unknown"

        kb.append(
            {
                "clause_id": idx,
                "text": clause_text,
                "intent": intent,
                "entities": ner_entities,
                "srl": srl,
                "source_contract": source_contract,
            }
        )

    return kb


def save_knowledge_base(kb: list[dict], path: str | Path = "output/qa_knowledge_base.json") -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(kb, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main() -> int:
    kb = load_knowledge_base()
    save_knowledge_base(kb, "output/qa_knowledge_base.json")
    print(f"[INFO] knowledge_base: entries={len(kb)}")
    print("[INFO] knowledge_base: saved output/qa_knowledge_base.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
