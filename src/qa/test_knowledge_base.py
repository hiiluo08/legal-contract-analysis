from __future__ import annotations

import json
from pathlib import Path

from src.qa._console import enable_utf8_stdout
from src.qa.knowledge_base import load_knowledge_base


enable_utf8_stdout()


VALID_INTENTS = {"Obligation", "Prohibition", "Right", "Termination Condition"}
REQUIRED_FIELDS = {"clause_id", "text", "intent", "entities", "srl", "source_contract"}


def _count_clauses(path: Path) -> int:
    return len([line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])


def main() -> int:
    kb = load_knowledge_base()

    clauses_path = Path("output/clauses.txt")
    expected_len = _count_clauses(clauses_path)
    assert len(kb) == expected_len, (
        f"len(kb) mismatch: got {len(kb)}, expected {expected_len} from {clauses_path.as_posix()}"
    )

    for idx, entry in enumerate(kb):
        missing = REQUIRED_FIELDS - set(entry.keys())
        assert not missing, f"entry[{idx}] missing fields: {sorted(missing)}"

        assert isinstance(entry["clause_id"], int), f"entry[{idx}] clause_id must be int"
        assert isinstance(entry["text"], str), f"entry[{idx}] text must be str"
        assert isinstance(entry["intent"], str), f"entry[{idx}] intent must be str"
        assert isinstance(entry["entities"], list), f"entry[{idx}] entities must be list"
        assert isinstance(entry["srl"], dict), f"entry[{idx}] srl must be dict"
        assert isinstance(entry["source_contract"], str), f"entry[{idx}] source_contract must be str"

        assert "predicate" in entry["srl"], f"entry[{idx}] srl missing predicate"
        assert "roles" in entry["srl"], f"entry[{idx}] srl missing roles"
        assert isinstance(entry["srl"]["predicate"], str), f"entry[{idx}] srl.predicate must be str"
        assert isinstance(entry["srl"]["roles"], dict), f"entry[{idx}] srl.roles must be dict"

    total = len(kb) if kb else 1
    valid_intent_count = sum(1 for item in kb if item.get("intent") in VALID_INTENTS)
    valid_srl_count = sum(1 for item in kb if str(item.get("srl", {}).get("predicate", "")).strip())

    intent_valid_pct = 100.0 * valid_intent_count / total
    srl_valid_pct = 100.0 * valid_srl_count / total

    assert intent_valid_pct >= 90.0, (
        f"intent valid rate too low: {intent_valid_pct:.2f}% (required >= 90%)"
    )
    assert srl_valid_pct >= 50.0, (
        f"srl predicate non-empty rate too low: {srl_valid_pct:.2f}% (required >= 50%)"
    )

    print("[INFO] First 3 KB entries:")
    for idx, entry in enumerate(kb[:3], start=1):
        print(f"--- entry {idx} ---")
        print(json.dumps(entry, ensure_ascii=False, indent=2))

    print(f"[INFO] len(kb)={len(kb)}")
    print(f"[INFO] intent_valid_pct={intent_valid_pct:.2f}%")
    print(f"[INFO] srl_valid_pct={srl_valid_pct:.2f}%")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
