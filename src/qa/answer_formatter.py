from __future__ import annotations

from typing import Any


NOT_FOUND_MESSAGE = (
    "Xin lỗi, tôi không tìm thấy thông tin phù hợp trong các hợp đồng đã xử lý. "
    "Vui lòng thử diễn đạt lại câu hỏi."
)


def _truncate_text(text: str, limit: int = 100) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "..."


def _normalize_confidence(score: float, max_score: float = 10.0) -> float:
    if max_score <= 0:
        return 0.0
    value = float(score) / max_score
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def format_answer(parsed_q: dict, results: list[dict]) -> str:
    if not results:
        return NOT_FOUND_MESSAGE

    top = results[0]
    top_score = float(top.get("score", 0.0))

    lines: list[str] = []
    lines.append("Câu trả lời:")
    lines.append(str(top.get("text", "")))
    lines.append("")
    lines.append(
        f"(Nguồn: clause #{top.get('clause_id')}, "
        f"hợp đồng: {top.get('source_contract', 'unknown')}, "
        f"intent: {top.get('intent', '')})"
    )
    lines.append("")
    reasons = top.get("match_reasons", [])
    if not isinstance(reasons, list):
        reasons = []
    reason_text = ", ".join(str(item) for item in reasons) if reasons else "không có"
    lines.append(f"Lý do khớp: {reason_text}")

    supporting: list[str] = []
    for candidate in results[1:]:
        score = float(candidate.get("score", 0.0))
        if score < (top_score * 0.5):
            continue
        cid = candidate.get("clause_id")
        snippet = _truncate_text(str(candidate.get("text", "")), 100)
        supporting.append(f"- [clause #{cid}]: {snippet}")
        if len(supporting) >= 3:
            break

    if supporting:
        lines.append("")
        lines.append("Các clause liên quan khác:")
        lines.extend(supporting)

    return "\n".join(lines)


def format_answer_json(parsed_q: dict, results: list[dict]) -> dict[str, Any]:
    parsed_fields = {
        "agent": parsed_q.get("agent"),
        "intent": parsed_q.get("intent"),
        "time_query": bool(parsed_q.get("time_query", False)),
        "question_type": parsed_q.get("question_type"),
    }

    if not results:
        return {
            "question": parsed_q.get("raw", ""),
            "parsed_fields": parsed_fields,
            "answer": NOT_FOUND_MESSAGE,
            "source": {
                "clause_id": None,
                "contract": None,
                "intent": None,
                "srl_predicate": None,
            },
            "supporting_clauses": [],
            "confidence": 0.0,
            "match_reasons": [],
        }

    top = results[0]
    top_score = float(top.get("score", 0.0))
    srl = top.get("srl", {})
    if not isinstance(srl, dict):
        srl = {}

    supporting_clauses: list[dict[str, Any]] = []
    for candidate in results[1:]:
        score = float(candidate.get("score", 0.0))
        if score < (top_score * 0.5):
            continue
        supporting_clauses.append(
            {
                "clause_id": candidate.get("clause_id"),
                "text": str(candidate.get("text", "")),
                "score": score,
            }
        )
        if len(supporting_clauses) >= 3:
            break

    return {
        "question": parsed_q.get("raw", ""),
        "parsed_fields": parsed_fields,
        "answer": str(top.get("text", "")),
        "source": {
            "clause_id": top.get("clause_id"),
            "contract": top.get("source_contract"),
            "intent": top.get("intent"),
            "srl_predicate": srl.get("predicate"),
        },
        "supporting_clauses": supporting_clauses,
        "confidence": _normalize_confidence(top_score),
        "match_reasons": list(top.get("match_reasons", []))
        if isinstance(top.get("match_reasons", []), list)
        else [],
    }
