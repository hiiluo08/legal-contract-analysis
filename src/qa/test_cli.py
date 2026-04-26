from __future__ import annotations

from src.qa._console import enable_utf8_stdout
from src.qa.answer_formatter import NOT_FOUND_MESSAGE
from src.qa.cli import load_or_build_kb, process_question


enable_utf8_stdout()


TEST_QUESTIONS = [
    "Khi nào Bên B bị phạt?",
    "Bên A có quyền gì?",
    "Bên B phải làm gì khi chấm dứt hợp đồng?",
    "Thời hạn thanh toán là bao lâu?",
    "Ai chịu trách nhiệm bảo mật thông tin?",
    "Mức phạt vi phạm hợp đồng là bao nhiêu?",
    "Bên B có được cho thuê lại thiết bị không?",
    "xyz abc 123",
]


def main() -> int:
    kb = load_or_build_kb()
    qa_outputs: list[tuple[str, str]] = []

    first_seven_non_sorry = 0
    for idx, question in enumerate(TEST_QUESTIONS, start=1):
        answer = process_question(question, kb)
        qa_outputs.append((question, answer))
        if idx <= 7 and answer != NOT_FOUND_MESSAGE:
            first_seven_non_sorry += 1

    print("=== 8 Q&A outputs ===")
    for idx, (question, answer) in enumerate(qa_outputs, start=1):
        print(f"\n[{idx}] Q: {question}")
        print(f"A: {answer}")

    assert first_seven_non_sorry == 7, (
        "Validation failed: expected 7/7 first questions to return non-'Xin lỗi' answers, "
        f"got {first_seven_non_sorry}/7."
    )

    invalid_answer = qa_outputs[7][1]
    assert invalid_answer == NOT_FOUND_MESSAGE, (
        "Validation failed: expected question 8 to return not-found 'Xin lỗi' message."
    )

    print("\nGIAI ĐOẠN 5 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
