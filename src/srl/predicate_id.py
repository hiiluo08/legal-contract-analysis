from __future__ import annotations

from typing import Any


ADDITIONAL_PREDICATE_RELS = {"conj", "xcomp", "advcl"}


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _token_id(token: dict[str, Any]) -> int:
    return _safe_int(token.get("id"), default=-1)


def _dep_rel(token: dict[str, Any]) -> str:
    return str(token.get("dep_rel", "")).strip().lower()


def _pos(token: dict[str, Any]) -> str:
    return str(token.get("pos", "")).strip()


def _is_verb(token: dict[str, Any]) -> bool:
    return _pos(token).startswith("V")


def collect_predicates(tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect predicate candidates while preferring verbal heads."""
    roots = sorted((token for token in tokens if _dep_rel(token) == "root"), key=_token_id)
    if not roots:
        return []

    relation_candidates = sorted(
        (
            token
            for token in tokens
            if _dep_rel(token) == "root" or _dep_rel(token) in ADDITIONAL_PREDICATE_RELS
        ),
        key=_token_id,
    )
    relation_verbs = [token for token in relation_candidates if _is_verb(token)]
    all_verbs = sorted((token for token in tokens if _is_verb(token)), key=_token_id)

    if relation_verbs:
        main_predicate = next((token for token in roots if _is_verb(token)), relation_verbs[0])
    elif all_verbs:
        main_predicate = all_verbs[0]
    else:
        # Nominal/header lines can be parsed without explicit verb tokens.
        # Use an implied copula to avoid noun-only predicate outputs.
        fallback_root = roots[0]
        main_predicate = {
            "id": _token_id(fallback_root),
            "token": "là",
            "dep_rel": "root",
            "head": 0,
            "pos": "V",
        }

    predicates: list[dict[str, Any]] = [main_predicate]
    seen_keys: set[tuple[int, str]] = {(_token_id(main_predicate), str(main_predicate.get("token", "")))}

    for token in relation_verbs:
        token_id = _token_id(token)
        token_text = str(token.get("token", ""))
        key = (token_id, token_text)
        if token_id > 0 and key not in seen_keys:
            predicates.append(token)
            seen_keys.add(key)

    return [predicates[0]] + sorted(predicates[1:], key=_token_id)
