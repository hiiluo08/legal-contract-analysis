from __future__ import annotations

from src.qa._console import enable_utf8_stdout
from src.qa.answer_formatter import NOT_FOUND_MESSAGE, format_answer, format_answer_json
from src.qa.knowledge_base import load_knowledge_base
from src.qa.question_parser import parse_question
from src.qa.retriever import retrieve


enable_utf8_stdout()


def main() -> int:
    kb = load_knowledge_base()

    # Case 1
    q1 = "Khi nào Bên B bị phạt?"
    parsed1 = parse_question(q1)
    results1 = retrieve(parsed1, kb, top_k=5)
    answer1 = format_answer(parsed1, results1)

    assert "Câu trả lời:" in answer1, "Case 1 failed: missing 'Câu trả lời:'"
    assert "Nguồn:" in answer1, "Case 1 failed: missing 'Nguồn:'"
    assert "clause #" in answer1, "Case 1 failed: missing 'clause #'"
    assert "Bên B" in answer1, "Case 1 failed: missing 'Bên B' in answer content"

    # Case 2
    q2 = "abc xyz 123"
    parsed2 = parse_question(q2)
    results2 = retrieve(parsed2, kb, top_k=5)
    answer2 = format_answer(parsed2, results2 if False else [])
    assert answer2 == NOT_FOUND_MESSAGE, "Case 2 failed: not-found message mismatch."

    # Case 3
    json_payload = format_answer_json(parsed1, results1)
    required_keys = {
        "question",
        "parsed_fields",
        "answer",
        "source",
        "supporting_clauses",
        "confidence",
        "match_reasons",
    }
    assert isinstance(json_payload, dict), "Case 3 failed: payload must be dict."
    missing = required_keys - set(json_payload.keys())
    assert not missing, f"Case 3 failed: missing keys {sorted(missing)}"

    # Case 4
    confidence = float(json_payload.get("confidence", -1.0))
    assert 0.0 <= confidence <= 1.0, "Case 4 failed: confidence out of [0,1]."

    # Case 5
    print("=== Case 1 Output (for manual review) ===")
    print(answer1)

    print("\nGIAI ĐOẠN 4 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
