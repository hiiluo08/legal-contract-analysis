from __future__ import annotations

import json
from pathlib import Path
from typing import Any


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


def validate_dependency_file(config_path: str | Path = "config.yaml") -> bool:
    config = _load_config(config_path)
    dep_path = Path(str(config.get("output_dir", "output/"))) / "dependency.json"

    if not dep_path.exists():
        print(f"[FAIL] Missing file: {dep_path}")
        return False

    payload = json.loads(dep_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        print("[FAIL] dependency.json must be a JSON array.")
        return False

    all_ok = True
    for clause in payload:
        clause_id = str(clause.get("clause_id", "unknown"))
        tokens = clause.get("tokens", [])
        if not isinstance(tokens, list):
            print(f"[FAIL] {clause_id}: tokens must be a list.")
            all_ok = False
            continue

        token_count = len(tokens)
        roots = 0
        for token in tokens:
            dep_rel = str(token.get("dep_rel", ""))
            if dep_rel == "root":
                roots += 1

            head = token.get("head")
            try:
                head_int = int(head)
            except Exception:
                print(f"[FAIL] {clause_id}: head is not an integer ({head}).")
                all_ok = False
                continue

            if head_int != 0 and not (1 <= head_int <= token_count):
                print(
                    f"[FAIL] {clause_id}: invalid head index {head_int} "
                    f"for token range 1..{token_count}."
                )
                all_ok = False

        if roots != 1:
            print(f"[FAIL] {clause_id}: expected 1 root, found {roots}.")
            all_ok = False

    if all_ok:
        print("[PASS] dependency.json is valid.")
    return all_ok


def main(config_path: str | Path = "config.yaml") -> int:
    return 0 if validate_dependency_file(config_path=config_path) else 1


if __name__ == "__main__":
    raise SystemExit(main())
