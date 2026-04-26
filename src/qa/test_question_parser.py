from __future__ import annotations

from src.qa._console import enable_utf8_stdout
from src.qa.question_parser import parse_question


enable_utf8_stdout()


TEST_CASES = [
    (
        "Khi nào Bên B bị phạt?",
        {"agent": "Bên B", "time_query": True, "question_type": "when"},
    ),
    (
        "Bên A có quyền gì?",
        {"agent": "Bên A", "intent": "Right", "question_type": "what"},
    ),
    (
        "Bên B phải làm gì?",
        {"agent": "Bên B", "intent": "Obligation", "question_type": "must"},
    ),
    (
        "Điều gì xảy ra khi chấm dứt hợp đồng?",
        {"intent": "Termination Condition"},
    ),
    (
        "Bên B có được phép cho thuê lại không?",
        {"agent": "Bên B", "intent": "Right"},
    ),
    (
        "Thời hạn thanh toán là bao lâu?",
        {"time_query": True},
    ),
    (
        "Ai phải nộp phí bảo hiểm?",
        {"intent": "Obligation", "question_type": "who"},
    ),
    (
        "Bên A không được làm gì?",
        {"agent": "Bên A", "intent": "Prohibition"},
    ),
    (
        "Hợp đồng chấm dứt khi nào?",
        {"intent": "Termination Condition", "time_query": True},
    ),
    (
        "Mức phạt vi phạm là bao nhiêu?",
        {"predicate_keywords_contains": "phạt"},
    ),
]


def _validate_case(question: str, expected: dict[str, object]) -> tuple[bool, str]:
    parsed = parse_question(question)
    try:
        for key, expected_value in expected.items():
            if key == "predicate_keywords_contains":
                keyword = str(expected_value)
                assert any(keyword == item or keyword in item for item in parsed["predicate_keywords"]), (
                    f"predicate_keywords does not contain '{keyword}', "
                    f"got={parsed['predicate_keywords']}"
                )
                continue
            actual = parsed.get(key)
            assert actual == expected_value, f"key={key}, expected={expected_value}, got={actual}"
        return True, "PASS"
    except AssertionError as exc:
        return False, str(exc)


def main() -> int:
    passed = 0
    total = len(TEST_CASES)

    print("Idx | Result | Question")
    print("-" * 72)
    for idx, (question, expected) in enumerate(TEST_CASES, start=1):
        ok, detail = _validate_case(question, expected)
        if ok:
            passed += 1
            print(f"{idx:>3} | PASS   | {question}")
        else:
            print(f"{idx:>3} | FAIL   | {question}")
            print(f"      detail: {detail}")

    print("-" * 72)
    print(f"Passed {passed}/{total}")

    assert passed == total, f"{total - passed} test case(s) failed."
    print("GIAI ĐOẠN 2 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
