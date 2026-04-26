from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.srl.predicate_id import collect_predicates
from src.utils import save_json


CONDITION_PREFIXES = ("nếu", "trường hợp", "khi", "trừ khi")
AGENT_RELS = {"nsubj", "sub"}  # include "sub" for VnCoreNLP compatibility
THEME_RELS = {"obj", "dob"}  # include "dob" for VnCoreNLP compatibility
RECIPIENT_DIRECT_RELS = {"iobj", "iob"}  # include "iob" for VnCoreNLP compatibility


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


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _overlaps(span_text: str, entity_text: str) -> bool:
    a = _norm(span_text)
    b = _norm(entity_text)
    if not a or not b:
        return False
    if a in b or b in a:
        return True

    a_tokens = set(a.split())
    b_tokens = set(b.split())
    if not a_tokens or not b_tokens:
        return False
    return a_tokens.issubset(b_tokens) or b_tokens.issubset(a_tokens)


def _extract_entities_by_label(entities: list[dict[str, Any]]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for entity in entities:
        label = str(entity.get("label", "")).strip()
        text = str(entity.get("text", "")).strip()
        if label and text:
            grouped[label].append(text)
    return grouped


def _build_children_map(tokens: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    children: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for token in tokens:
        head = _safe_int(token.get("head"), default=0)
        children[head].append(token)
    return children


def _build_id_map(tokens: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {_safe_int(token.get("id"), default=-1): token for token in tokens}


def _collect_descendant_ids(
    root_id: int,
    children_by_head: dict[int, list[dict[str, Any]]],
) -> set[int]:
    if root_id <= 0:
        return set()

    seen: set[int] = set()
    stack = [root_id]
    while stack:
        node_id = stack.pop()
        if node_id in seen:
            continue
        seen.add(node_id)

        for child in children_by_head.get(node_id, []):
            child_id = _safe_int(child.get("id"), default=-1)
            if child_id > 0 and child_id not in seen:
                stack.append(child_id)
    return seen


def _is_punctuation_token(token: dict[str, Any]) -> bool:
    text = str(token.get("token", "")).strip()
    pos = str(token.get("pos", "")).strip().upper()
    if not text:
        return True
    if pos in {"CH", "PUNCT", "PU"}:
        return True
    return all(char in ".,;:!?()[]{}\"'“”‘’/\\-" for char in text)


def _subtree_text(
    token_id: int,
    children_by_head: dict[int, list[dict[str, Any]]],
    token_by_id: dict[int, dict[str, Any]],
) -> str:
    descendant_ids = _collect_descendant_ids(token_id, children_by_head)
    if not descendant_ids:
        return ""

    pieces: list[str] = []
    for desc_id in sorted(descendant_ids):
        token = token_by_id.get(desc_id)
        if not token or _is_punctuation_token(token):
            continue
        value = str(token.get("token", "")).strip()
        if value:
            pieces.append(value)
    return " ".join(pieces).strip()


def _starts_with_condition(text: str) -> bool:
    lowered = _norm(text)
    return any(lowered.startswith(prefix) for prefix in CONDITION_PREFIXES)


def _extract_condition_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if "," in cleaned:
        left = cleaned.split(",", 1)[0].strip()
        if left:
            return left
    return cleaned


def _is_case_cho(token: dict[str, Any]) -> bool:
    dep_rel = str(token.get("dep_rel", "")).strip().lower()
    word = str(token.get("token", "")).strip().lower()
    return dep_rel == "case" and word == "cho"


def _map_roles_for_predicate(
    clause_text: str,
    tokens: list[dict[str, Any]],
    predicate: dict[str, Any],
    entities_by_label: dict[str, list[str]],
    children_by_head: dict[int, list[dict[str, Any]]],
    token_by_id: dict[int, dict[str, Any]],
) -> tuple[dict[str, str], dict[str, bool]]:
    roles: dict[str, str] = {}
    flags = {
        "agent_high_conf": False,
        "time_high_conf": False,
        "financial_obligation": False,
    }

    predicate_id = _safe_int(predicate.get("id"), default=-1)

    # Restrict role mapping to the subtree of the identified predicate.
    predicate_subtree_ids = _collect_descendant_ids(predicate_id, children_by_head)
    subtree_tokens: list[dict[str, Any]] = [
        token_by_id[token_id]
        for token_id in sorted(predicate_subtree_ids)
        if token_id in token_by_id
    ]
    candidate_tokens = [
        token for token in subtree_tokens if _safe_int(token.get("id"), default=-1) != predicate_id
    ]

    for token in candidate_tokens:
        dep_rel = str(token.get("dep_rel", "")).strip()
        token_id = _safe_int(token.get("id"), default=-1)
        if token_id <= 0:
            continue

        role_text = _subtree_text(token_id, children_by_head, token_by_id) or str(token.get("token", "")).strip()
        if not role_text:
            continue

        if dep_rel in AGENT_RELS and "Agent" not in roles:
            roles["Agent"] = role_text
            continue

        if dep_rel in THEME_RELS and "Theme" not in roles:
            roles["Theme"] = role_text
            continue

        if dep_rel in RECIPIENT_DIRECT_RELS and "Recipient" not in roles:
            roles["Recipient"] = role_text
            continue

        if dep_rel == "obl" and "Recipient" not in roles:
            children = children_by_head.get(token_id, [])
            if any(_is_case_cho(child) for child in children):
                roles["Recipient"] = role_text
                continue

    # Compatibility case: recipient as pob of preposition token "cho" in predicate subtree.
    if "Recipient" not in roles:
        for token in candidate_tokens:
            dep_rel = str(token.get("dep_rel", "")).strip()
            if dep_rel != "pob":
                continue
            head_id = _safe_int(token.get("head"), default=-1)
            if head_id not in predicate_subtree_ids:
                continue
            head_token = token_by_id.get(head_id)
            if not head_token:
                continue
            head_word = str(head_token.get("token", "")).strip().lower()
            if head_word == "cho":
                recipient_text = _subtree_text(
                    _safe_int(token.get("id"), default=-1),
                    children_by_head,
                    token_by_id,
                ) or str(token.get("token", "")).strip()
                if recipient_text:
                    roles["Recipient"] = recipient_text
                    break

    # Time role via DATE overlap constrained to predicate subtree.
    date_entities = entities_by_label.get("DATE", [])
    subtree_surface = " ".join(
        str(token.get("token", "")).strip() for token in subtree_tokens if str(token.get("token", "")).strip()
    ).strip()
    for date_text in date_entities:
        if _overlaps(subtree_surface, date_text) or any(
            _overlaps(str(token.get("token", "")), date_text) for token in subtree_tokens
        ):
            roles.setdefault("Time", date_text)
            flags["time_high_conf"] = True
            break

    # Condition role from clause prefix.
    if _starts_with_condition(clause_text):
        roles["Condition"] = _extract_condition_text(clause_text)

    # Cross-reference confidence / financial flag.
    party_entities = entities_by_label.get("PARTY", [])
    if "Agent" in roles and any(_overlaps(roles["Agent"], party) for party in party_entities):
        flags["agent_high_conf"] = True

    if "Theme" in roles:
        for label in ("MONEY", "PENALTY"):
            if any(_overlaps(roles["Theme"], ent) for ent in entities_by_label.get(label, [])):
                flags["financial_obligation"] = True
                break

    return roles, flags


def run_srl(config_path: str | Path = "config.yaml") -> tuple[list[dict[str, Any]], Counter[str]]:
    config = _load_config(config_path)
    output_dir = Path(str(config.get("output_dir", "output/")))

    dependency_path = output_dir / "dependency.json"
    ner_path = output_dir / "ner_results.json"
    srl_path = output_dir / "srl_results.json"

    if not dependency_path.exists():
        raise FileNotFoundError(
            f"Missing required input for SRL: {dependency_path.as_posix()} (run dep_parse first)."
        )
    if not ner_path.exists():
        raise FileNotFoundError(
            f"Missing required input for SRL: {ner_path.as_posix()} (run ner first)."
        )

    dependency_data = json.loads(dependency_path.read_text(encoding="utf-8"))
    ner_data = json.loads(ner_path.read_text(encoding="utf-8"))

    ner_by_clause: dict[str, list[dict[str, Any]]] = {}
    for row in ner_data:
        clause_id = str(row.get("clause_id", "")).strip()
        if clause_id:
            entities = row.get("entities", [])
            ner_by_clause[clause_id] = entities if isinstance(entities, list) else []

    srl_frames: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()

    for clause in dependency_data:
        clause_id = str(clause.get("clause_id", "")).strip()
        text = str(clause.get("text", "")).strip()
        tokens = clause.get("tokens", [])
        if not clause_id or not isinstance(tokens, list):
            continue

        predicates = collect_predicates(tokens)
        stats["predicate_count"] += len(predicates)

        entities = ner_by_clause.get(clause_id, [])
        entities_by_label = _extract_entities_by_label(entities)
        children_by_head = _build_children_map(tokens)
        token_by_id = _build_id_map(tokens)

        for predicate in predicates:
            predicate_text = str(predicate.get("token", "")).strip()
            if not predicate_text:
                continue

            roles, flags = _map_roles_for_predicate(
                clause_text=text,
                tokens=tokens,
                predicate=predicate,
                entities_by_label=entities_by_label,
                children_by_head=children_by_head,
                token_by_id=token_by_id,
            )

            if flags["agent_high_conf"]:
                stats["agent_high_conf"] += 1
            if flags["time_high_conf"]:
                stats["time_high_conf"] += 1
            if flags["financial_obligation"]:
                stats["financial_obligation"] += 1

            srl_frames.append(
                {
                    "clause_id": clause_id,
                    "text": text,
                    "predicate": predicate_text,
                    "roles": roles,
                }
            )

    save_json(srl_frames, srl_path)
    return srl_frames, stats


def _safe_print(text: str) -> None:
    encoding = sys.stdout.encoding or "utf-8"
    print(text.encode(encoding, errors="replace").decode(encoding, errors="replace"))


def main(config_path: str | Path = "config.yaml") -> bool:
    frames, stats = run_srl(config_path=config_path)
    _safe_print(f"[INFO] srl: predicate count={stats.get('predicate_count', 0)}")
    _safe_print("[INFO] srl: sample 3 frames:")
    for idx, frame in enumerate(frames[:3], start=1):
        payload = json.dumps(frame, ensure_ascii=False)
        _safe_print(f"  {idx}. {payload}")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
