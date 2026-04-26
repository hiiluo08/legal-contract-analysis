from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.qa._console import enable_utf8_stdout
from src.qa.answer_formatter import NOT_FOUND_MESSAGE, format_answer
from src.qa.knowledge_base import load_knowledge_base, save_knowledge_base
from src.qa.question_parser import parse_question
from src.qa.retriever import retrieve


enable_utf8_stdout()


KB_JSON_PATH = Path("output/qa_knowledge_base.json")
MIN_ACCEPTED_SCORE = 1.0
SAMPLE_QUESTIONS = [
    "Khi nào Bên B bị phạt?",
    "Bên nào có quyền chấm dứt hợp đồng?",
    "Điều gì xảy ra nếu chậm thanh toán?",
    "Mức phạt vi phạm hợp đồng là bao nhiêu?",
    "Thời hạn thanh toán là bao lâu?",
]


def _safe_load_kb_json(path: Path) -> list[dict[str, Any]] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    return [item for item in data if isinstance(item, dict)]


def load_or_build_kb() -> list[dict]:
    cached = _safe_load_kb_json(KB_JSON_PATH)
    if cached is not None and cached:
        print(f"[INFO] Loaded KB from {KB_JSON_PATH.as_posix()} ({len(cached)} clauses).")
        return cached

    kb = load_knowledge_base()
    save_knowledge_base(kb, KB_JSON_PATH)
    print(f"[INFO] Built KB and saved to {KB_JSON_PATH.as_posix()} ({len(kb)} clauses).")
    return kb


def process_question(question: str, kb: list[dict]) -> str:
    parsed_q = parse_question(question)
    results = retrieve(parsed_q, kb, top_k=5)
    if not results:
        return format_answer(parsed_q, [])

    top_score = float(results[0].get("score", 0.0))
    if top_score < MIN_ACCEPTED_SCORE:
        return format_answer(parsed_q, [])

    return format_answer(parsed_q, results)


def _debug_question(question: str, kb: list[dict]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    parsed_q = parse_question(question)
    results = retrieve(parsed_q, kb, top_k=5)
    return parsed_q, results


def _print_help() -> None:
    print("Lệnh hỗ trợ:")
    print("- :help      Hiển thị hướng dẫn và câu hỏi mẫu")
    print("- :examples  Chạy 5 câu hỏi mẫu và in câu trả lời")
    print("- :stats     Thống kê số clause và phân bố intent")
    print("- :debug <question>  In parsed question + top-5 raw results")
    print("- :quit / :exit      Thoát chương trình")
    print("")
    print("5 câu hỏi mẫu:")
    for idx, question in enumerate(SAMPLE_QUESTIONS, start=1):
        print(f"{idx}. {question}")


def _print_examples(kb: list[dict]) -> None:
    print("=== Ví dụ Q&A ===")
    for idx, question in enumerate(SAMPLE_QUESTIONS, start=1):
        print(f"\n[{idx}] Q: {question}")
        print(process_question(question, kb))


def _print_stats(kb: list[dict]) -> None:
    counter = Counter(str(item.get("intent", "")) for item in kb if str(item.get("intent", "")).strip())
    print(f"Số clause: {len(kb)}")
    print("Intent distribution:")
    ordered = ["Obligation", "Prohibition", "Right", "Termination Condition"]
    for label in ordered:
        print(f"- {label}: {counter.get(label, 0)}")
    for label in sorted(counter.keys()):
        if label not in ordered:
            print(f"- {label}: {counter[label]}")


def run_repl() -> int:
    print("Legal Contract QA System (Rule-based)")
    kb = load_or_build_kb()
    print("Nhập câu hỏi bằng tiếng Việt. Gõ :help để xem lệnh, :quit để thoát.")

    while True:
        try:
            raw = input("\n>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt.")
            return 0

        if not raw:
            continue

        lowered = raw.casefold()
        if lowered in {":quit", ":exit"}:
            print("Tạm biệt.")
            return 0
        if lowered == ":help":
            _print_help()
            continue
        if lowered == ":examples":
            _print_examples(kb)
            continue
        if lowered == ":stats":
            _print_stats(kb)
            continue
        if lowered.startswith(":debug"):
            question = raw[len(":debug") :].strip()
            if not question:
                print("Cú pháp: :debug <question>")
                continue
            parsed_q, results = _debug_question(question, kb)
            print("parsed_q:")
            print(json.dumps(parsed_q, ensure_ascii=False, indent=2))
            print("top-5 results:")
            if not results:
                print("(none)")
                continue
            for idx, row in enumerate(results[:5], start=1):
                print(
                    f"{idx}. clause_id={row.get('clause_id')} | score={row.get('score'):.4f} "
                    f"| intent={row.get('intent')} | source={row.get('source_contract')}"
                )
                print(f"   reasons={row.get('match_reasons')}")
                print(f"   text={row.get('text')}")
            continue

        answer = process_question(raw, kb)
        if answer == NOT_FOUND_MESSAGE:
            print(NOT_FOUND_MESSAGE)
        else:
            print(answer)


def main() -> int:
    return run_repl()


if __name__ == "__main__":
    raise SystemExit(main())
