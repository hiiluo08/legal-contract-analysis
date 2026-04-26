from __future__ import annotations

import json
from pathlib import Path
from typing import Any


NER_LABELS = {"PARTY", "MONEY", "DATE", "RATE", "PENALTY", "LAW"}
SRL_ROLES = {"Agent", "Predicate", "Theme", "Recipient", "Time", "Condition"}
INTENT_LABELS = {"Obligation", "Prohibition", "Right", "Termination Condition"}
CHUNK_LABELS = {"B-NP", "I-NP", "O"}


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


def _validate_clauses(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing file"

    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return False, "empty file"

    non_empty = 0
    prev_blank = False
    for idx, line in enumerate(lines, start=1):
        is_blank = (line.strip() == "")
        if not is_blank:
            non_empty += 1
        if is_blank and prev_blank:
            return False, f"consecutive blank lines at line {idx}"
        prev_blank = is_blank

    if non_empty == 0:
        return False, "no clause lines"

    return True, "ok"


def _validate_chunks(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing file"

    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return False, "empty file"

    token_count = 0
    clause_token_count = 0
    prev_label = ""

    for idx, line in enumerate(lines, start=1):
        if line.strip() == "":
            if clause_token_count == 0:
                return False, f"blank line not between clauses at line {idx}"
            clause_token_count = 0
            prev_label = ""
            continue

        if "\t" not in line:
            return False, f"missing tab separator at line {idx}"

        token, label = line.rsplit("\t", 1)
        token = token.strip()
        label = label.strip()

        if not token:
            return False, f"empty token at line {idx}"
        if label not in CHUNK_LABELS:
            return False, f"invalid IOB label '{label}' at line {idx}"
        if label == "I-NP" and prev_label not in {"B-NP", "I-NP"}:
            return False, f"I-NP without preceding B/I at line {idx}"

        token_count += 1
        clause_token_count += 1
        prev_label = label

    if token_count == 0:
        return False, "no chunk tokens"

    return True, "ok"


def _validate_dependency(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing file"

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid JSON ({exc})"

    if not isinstance(payload, list):
        return False, "root must be JSON array"

    required = {"id", "token", "head", "dep_rel"}
    for idx, clause in enumerate(payload, start=1):
        tokens = clause.get("tokens")
        if not isinstance(tokens, list):
            return False, f"clause #{idx} has non-list tokens"
        for token_idx, token in enumerate(tokens, start=1):
            if not isinstance(token, dict):
                return False, f"clause #{idx} token #{token_idx} is not object"
            missing = required - set(token.keys())
            if missing:
                return False, f"clause #{idx} token #{token_idx} missing keys {sorted(missing)}"

    return True, "ok"


def _validate_ner(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing file"

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid JSON ({exc})"

    if not isinstance(payload, list):
        return False, "root must be JSON array"

    for idx, clause in enumerate(payload, start=1):
        entities = clause.get("entities", [])
        if not isinstance(entities, list):
            return False, f"clause #{idx} has non-list entities"
        for ent_idx, entity in enumerate(entities, start=1):
            label = str(entity.get("label", "")).strip()
            if label not in NER_LABELS:
                return False, f"clause #{idx} entity #{ent_idx} invalid label '{label}'"

    return True, "ok"


def _validate_srl(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing file"

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid JSON ({exc})"

    if not isinstance(payload, list):
        return False, "root must be JSON array"

    for idx, frame in enumerate(payload, start=1):
        roles = frame.get("roles", {})
        if not isinstance(roles, dict):
            return False, f"frame #{idx} has non-object roles"
        for role in roles.keys():
            if role not in SRL_ROLES:
                return False, f"frame #{idx} invalid role '{role}'"

    return True, "ok"


def _validate_intent(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing file"

    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return False, "empty file"

    non_empty = 0
    for idx, line in enumerate(lines, start=1):
        if line.strip() == "":
            continue
        non_empty += 1
        if "\t" not in line:
            return False, f"missing tab separator at line {idx}"
        _, label = line.rsplit("\t", 1)
        if label.strip() not in INTENT_LABELS:
            return False, f"invalid label '{label.strip()}' at line {idx}"

    if non_empty == 0:
        return False, "no classification rows"

    return True, "ok"


def run_validation(config_path: str | Path = "config.yaml") -> bool:
    config = _load_config(config_path)
    output_dir = Path(str(config.get("output_dir", "output/")))

    checks = [
        ("clauses.txt", _validate_clauses, output_dir / "clauses.txt"),
        ("chunks.txt", _validate_chunks, output_dir / "chunks.txt"),
        ("dependency.json", _validate_dependency, output_dir / "dependency.json"),
        ("ner_results.json", _validate_ner, output_dir / "ner_results.json"),
        ("srl_results.json", _validate_srl, output_dir / "srl_results.json"),
        (
            "intent_classification.txt",
            _validate_intent,
            output_dir / "intent_classification.txt",
        ),
    ]

    all_ok = True
    for name, fn, path in checks:
        ok, reason = fn(path)
        if ok:
            print(f"{name}: PASS")
        else:
            all_ok = False
            print(f"{name}: FAIL {reason}")

    return all_ok


def main(config_path: str | Path = "config.yaml") -> bool:
    return run_validation(config_path=config_path)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
