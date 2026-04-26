from __future__ import annotations

from src.qa._console import enable_utf8_stdout
from src.qa.knowledge_base import load_knowledge_base
from src.qa.question_parser import parse_question
from src.qa.retriever import retrieve


enable_utf8_stdout()


def _norm(text: str) -> str:
    return " ".join(str(text or "").casefold().split())


def _print_results(title: str, results: list[dict]) -> None:
    print(f"\n=== {title} ===")
    if not results:
        print("(no results)")
        return
    for idx, row in enumerate(results, start=1):
        print(
            f"{idx}. clause_id={row['clause_id']} | score={row['score']:.4f} "
            f"| intent={row['intent']} | source={row['source_contract']}"
        )
        print(f"   reasons={row['match_reasons']}")
        print(f"   text={row['text']}")


def main() -> int:
    kb = load_knowledge_base()
    print(f"[INFO] KB size={len(kb)}")

    # Test 1
    q1 = "Khi nào Bên B bị phạt?"
    parsed1 = parse_question(q1)
    results1 = retrieve(parsed1, kb, top_k=5)
    _print_results("Test 1: Khi nào Bên B bị phạt?", results1)
    assert len(results1) >= 1, "Test 1 failed: no retrieval results."
    top3 = results1[:3]
    found_relevant = any(
        ("bên b" in _norm(item["text"])) and (
            ("phạt" in _norm(item["text"])) or ("vi phạm" in _norm(item["text"]))
        )
        for item in top3
    )
    assert found_relevant, (
        "Test 1 failed: no top-3 result contains both 'Bên B' and 'phạt/vi phạm'."
    )

    # Test 2
    q2 = "Bên A có quyền gì?"
    parsed2 = parse_question(q2)
    results2 = retrieve(parsed2, kb, top_k=5)
    _print_results("Test 2: Bên A có quyền gì?", results2)
    assert results2, "Test 2 failed: no retrieval results."
    top1_q2 = results2[0]
    assert top1_q2["intent"] == "Right", (
        f"Test 2 failed: top-1 intent expected Right, got {top1_q2['intent']!r}"
    )
    assert "bên a" in _norm(top1_q2["text"]), "Test 2 failed: top-1 text does not contain 'Bên A'."

    # Test 3
    q3 = "Hợp đồng chấm dứt khi nào?"
    parsed3 = parse_question(q3)
    results3 = retrieve(parsed3, kb, top_k=5)
    _print_results("Test 3: Hợp đồng chấm dứt khi nào?", results3)
    assert results3, "Test 3 failed: no retrieval results."
    top1_q3 = results3[0]
    assert top1_q3["intent"] == "Termination Condition", (
        "Test 3 failed: top-1 intent expected Termination Condition, "
        f"got {top1_q3['intent']!r}"
    )

    # Test 4
    q4 = "abc xyz 123"
    parsed4 = parse_question(q4)
    results4 = retrieve(parsed4, kb, top_k=5)
    _print_results("Test 4: abc xyz 123", results4)
    assert (results4 == []) or all(float(item["score"]) < 1.0 for item in results4), (
        "Test 4 failed: expected empty results or all scores < 1.0."
    )

    print("\nGIAI ĐOẠN 3 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
