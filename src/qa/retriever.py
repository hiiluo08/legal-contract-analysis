from __future__ import annotations

import unicodedata
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _normalize_text(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFC", str(value or "")).casefold().split())


def _normalized_keywords(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        token = _normalize_text(value)
        if not token or token in seen:
            continue
        seen.add(token)
        output.append(token)
    return output


def _compute_fallback_scores(question_normalized: str, texts: list[str]) -> list[float]:
    if not question_normalized.strip() or not texts:
        return [0.0 for _ in texts]

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), lowercase=True)
    matrix = vectorizer.fit_transform([question_normalized, *texts])
    question_vec = matrix[0]
    text_vecs = matrix[1:]
    cosine = cosine_similarity(question_vec, text_vecs).reshape(-1)
    return (cosine * 2.0).astype(float).tolist()


def retrieve(parsed_q: dict, kb: list[dict], top_k: int = 5) -> list[dict]:
    if not kb:
        return []

    question_normalized = _normalize_text(parsed_q.get("normalized") or parsed_q.get("raw", ""))
    parsed_intent = str(parsed_q.get("intent", "")).strip()
    parsed_agent = _normalize_text(parsed_q.get("agent", ""))
    is_time_query = bool(parsed_q.get("time_query", False))
    contract_filter = str(parsed_q.get("contract_filter", "") or "").strip()

    predicate_keywords = _normalized_keywords(parsed_q.get("predicate_keywords", []))
    theme_keywords = _normalized_keywords(parsed_q.get("theme_keywords", []))

    normalized_texts = [_normalize_text(entry.get("text", "")) for entry in kb]
    fallback_scores = _compute_fallback_scores(question_normalized, normalized_texts)

    scored: list[dict[str, Any]] = []
    for idx, entry in enumerate(kb):
        score = 0.0
        reasons: list[str] = []

        entry_intent = str(entry.get("intent", "")).strip()
        entry_text = str(entry.get("text", ""))
        entry_text_norm = normalized_texts[idx]

        srl = entry.get("srl", {})
        if not isinstance(srl, dict):
            srl = {}
        roles = srl.get("roles", {})
        if not isinstance(roles, dict):
            roles = {}
        role_agent_norm = _normalize_text(roles.get("Agent", ""))
        role_time = str(roles.get("Time", "")).strip()
        predicate_norm = _normalize_text(srl.get("predicate", ""))

        entry_contract = str(entry.get("source_contract", ""))
        if contract_filter and contract_filter in entry_contract:
            score += 2.5
            reasons.append(f"contract={contract_filter}")

        if parsed_intent and entry_intent == parsed_intent:
            score += 3.0
            reasons.append(f"intent={parsed_intent}")

        if parsed_agent and (parsed_agent in role_agent_norm or parsed_agent in entry_text_norm):
            score += 2.0
            reasons.append(f"agent={parsed_q.get('agent')}")

        if is_time_query and role_time:
            score += 1.5
            reasons.append("time_role")

        for keyword in predicate_keywords:
            if keyword in predicate_norm or keyword in entry_text_norm:
                score += 1.0
                reasons.append(f"keyword={keyword}")

        for keyword in theme_keywords:
            if keyword in entry_text_norm:
                score += 0.5
                reasons.append(f"theme={keyword}")

        if score < 1.0:
            tfidf_score = float(fallback_scores[idx])
            if tfidf_score > 0.0:
                score += tfidf_score
                reasons.append(f"tfidf={tfidf_score:.3f}")

        if score == 0.0:
            continue

        scored.append(
            {
                "clause_id": int(entry.get("clause_id", idx)),
                "text": entry_text,
                "score": float(score),
                "match_reasons": reasons,
                "source_contract": str(entry.get("source_contract", "unknown")),
                "srl": {
                    "predicate": str(srl.get("predicate", "")),
                    "roles": roles,
                },
                "intent": entry_intent,
            }
        )

    scored.sort(key=lambda item: (-item["score"], item["clause_id"]))
    if top_k <= 0:
        return scored
    return scored[:top_k]
