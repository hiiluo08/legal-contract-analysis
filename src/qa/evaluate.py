from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

from src.qa._console import enable_utf8_stdout
from src.qa.answer_formatter import format_answer
from src.qa.knowledge_base import load_knowledge_base, save_knowledge_base
from src.qa.question_parser import parse_question
from src.qa.retriever import retrieve


enable_utf8_stdout()


TESTSET_PATH = Path("data/annotations/qa_testset.jsonl")
KB_PATH = Path("output/qa_knowledge_base.json")
REPORT_PATH = Path("output/qa_eval_report.json")

PARSE_THRESHOLD = 75.0
HIT1_THRESHOLD = 50.0
HIT3_THRESHOLD = 70.0
MRR_THRESHOLD = 0.55


def _normalize_text(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFC", str(value or "")).casefold().split())


def _load_testset(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing test set: {path.as_posix()}")

    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            continue
        rows.append(row)
    if not rows:
        raise ValueError("qa_testset.jsonl is empty.")
    return rows


def _load_or_build_kb(path: Path = KB_PATH) -> list[dict]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict)]
        except json.JSONDecodeError:
            pass

    kb = load_knowledge_base()
    save_knowledge_base(kb, path)
    return kb


def _keyword_match_ratio(text: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 0.0
    text_norm = _normalize_text(text)
    matched = 0
    for keyword in expected_keywords:
        keyword_norm = _normalize_text(keyword)
        if keyword_norm and keyword_norm in text_norm:
            matched += 1
    return matched / len(expected_keywords)


def _is_clause_match(text: str, expected_keywords: list[str]) -> bool:
    return _keyword_match_ratio(text, expected_keywords) >= 0.5


def evaluate() -> int:
    testset = _load_testset(TESTSET_PATH)
    kb = _load_or_build_kb(KB_PATH)

    parse_correct = 0
    hit1_count = 0
    hit3_count = 0
    mrr_total = 0.0

    parse_fail_qids: list[int] = []
    hit1_fail_qids: list[int] = []
    hit3_fail_qids: list[int] = []

    details: list[dict[str, Any]] = []

    for row in testset:
        qid = int(row.get("qid"))
        question = str(row.get("question", ""))
        expected_intent = row.get("expected_intent")
        expected_agent = row.get("expected_agent")
        expected_time_query = bool(row.get("expected_time_query", False))
        expected_keywords = [str(item) for item in row.get("expected_clause_keywords", []) if str(item).strip()]

        parsed = parse_question(question)
        results = retrieve(parsed, kb, top_k=10)
        _ = format_answer(parsed, results)

        parse_ok = (
            parsed.get("intent") == expected_intent
            and parsed.get("agent") == expected_agent
            and bool(parsed.get("time_query", False)) == expected_time_query
        )
        if parse_ok:
            parse_correct += 1
        else:
            parse_fail_qids.append(qid)

        top1 = results[0] if results else None
        hit1 = False
        if top1 is not None:
            hit1 = _is_clause_match(str(top1.get("text", "")), expected_keywords)
        if hit1:
            hit1_count += 1
        else:
            hit1_fail_qids.append(qid)

        top3 = results[:3]
        hit3 = any(_is_clause_match(str(item.get("text", "")), expected_keywords) for item in top3)
        if hit3:
            hit3_count += 1
        else:
            hit3_fail_qids.append(qid)

        rank: int | None = None
        for idx, item in enumerate(results, start=1):
            if _is_clause_match(str(item.get("text", "")), expected_keywords):
                rank = idx
                break
        if rank is not None:
            mrr_total += 1.0 / rank

        details.append(
            {
                "qid": qid,
                "question": question,
                "parsed": {
                    "agent": parsed.get("agent"),
                    "intent": parsed.get("intent"),
                    "time_query": bool(parsed.get("time_query", False)),
                    "question_type": parsed.get("question_type"),
                    "predicate_keywords": list(parsed.get("predicate_keywords", [])),
                    "theme_keywords": list(parsed.get("theme_keywords", [])),
                },
                "top1_clause": (
                    {
                        "clause_id": top1.get("clause_id"),
                        "text": top1.get("text"),
                        "score": float(top1.get("score", 0.0)),
                    }
                    if top1 is not None
                    else None
                ),
                "expected_keywords": expected_keywords,
                "hit@1": hit1,
                "hit@3": hit3,
                "rank": rank,
            }
        )

    total = len(testset)
    parse_accuracy = (parse_correct / total) * 100.0
    hit1 = (hit1_count / total) * 100.0
    hit3 = (hit3_count / total) * 100.0
    mrr = mrr_total / total

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== QA Evaluation Summary ===")
    print(f"Parse accuracy: {parse_accuracy:.2f}%")
    print(f"Hit@1: {hit1:.2f}% | Hit@3: {hit3:.2f}%")
    print(f"MRR: {mrr:.4f}")
    print(f"Saved detailed report: {REPORT_PATH.as_posix()}")

    pass_all = (
        parse_accuracy >= PARSE_THRESHOLD
        and hit1 >= HIT1_THRESHOLD
        and hit3 >= HIT3_THRESHOLD
        and mrr >= MRR_THRESHOLD
    )

    if pass_all:
        print("GIAI ĐOẠN 6 PASS")
        return 0

    print("GIAI ĐOẠN 6 FAIL")
    if parse_accuracy < PARSE_THRESHOLD:
        print(f"- Parse accuracy below threshold ({PARSE_THRESHOLD:.2f}%): qids={parse_fail_qids}")
    if hit1 < HIT1_THRESHOLD:
        print(f"- Hit@1 below threshold ({HIT1_THRESHOLD:.2f}%): qids={hit1_fail_qids}")
    if hit3 < HIT3_THRESHOLD:
        print(f"- Hit@3 below threshold ({HIT3_THRESHOLD:.2f}%): qids={hit3_fail_qids}")
    if mrr < MRR_THRESHOLD:
        print(f"- MRR below threshold ({MRR_THRESHOLD:.2f}): check low-rank matches in report.")
    return 1


def main() -> int:
    return evaluate()


if __name__ == "__main__":
    raise SystemExit(main())
