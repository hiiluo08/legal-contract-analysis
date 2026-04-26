from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from src.intent import baseline_tfidf
from src.ner import baseline_ner
from src.parsing import clause_splitter
from src.parsing import dep_parser
from src.parsing import np_chunker
from src.pipeline import preprocess
from src.pipeline import validate_outputs
from src.qa import knowledge_base as qa_knowledge_base
from src.srl import rule_mapper


def _skip(step: str) -> bool:
    print(f"[SKIP] {step}: not yet implemented")
    return True


def preprocess_step() -> bool:
    return preprocess.main()


def clause_split_step() -> bool:
    return clause_splitter.main()


def np_chunk_step() -> bool:
    return np_chunker.main()


def dep_parse_step() -> bool:
    return dep_parser.main()


def ner_step() -> bool:
    return baseline_ner.main()


def srl_step() -> bool:
    return rule_mapper.main()


def intent_step() -> bool:
    return baseline_tfidf.main()


def validate_step() -> bool:
    return validate_outputs.main()


def qa_build_kb_step() -> bool:
    config = _load_config("config.yaml")
    qa_cfg = config.get("qa", {}) if isinstance(config.get("qa", {}), dict) else {}
    kb_path = Path(str(qa_cfg.get("knowledge_base_path", "output/qa_knowledge_base.json")))
    kb = qa_knowledge_base.load_knowledge_base("config.yaml")
    qa_knowledge_base.save_knowledge_base(kb, kb_path)
    print(f"[INFO] qa_build_kb: entries={len(kb)}")
    print(f"[INFO] qa_build_kb: saved {kb_path.as_posix()}")
    return True


STEP_ORDER = [
    "preprocess",
    "clause_split",
    "np_chunk",
    "dep_parse",
    "ner",
    "srl",
    "intent",
    "validate",
]
STEP_SELECTION_ORDER = STEP_ORDER + ["qa_build_kb"]

STEPS: dict[str, Callable[[], bool]] = {
    "preprocess": preprocess_step,
    "clause_split": clause_split_step,
    "np_chunk": np_chunk_step,
    "dep_parse": dep_parse_step,
    "ner": ner_step,
    "srl": srl_step,
    "intent": intent_step,
    "validate": validate_step,
    "qa_build_kb": qa_build_kb_step,
}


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Legal contract NLP pipeline runner.")
    parser.add_argument("--input", default="input/raw_contracts.txt")
    parser.add_argument(
        "--steps",
        default="all",
        help='Comma-separated list of step names, or "all".',
    )
    parser.add_argument("--from-step", dest="from_step", default=None)
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run only the validate step.",
    )
    return parser.parse_args()


def _read_json_array(path: Path) -> list[Any]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    return payload if isinstance(payload, list) else []


def _count_nonempty_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _count_chunks_clauses(path: Path) -> int:
    if not path.exists():
        return 0

    lines = path.read_text(encoding="utf-8").splitlines()
    clauses = 0
    has_token = False

    for line in lines:
        if line.strip():
            has_token = True
        else:
            if has_token:
                clauses += 1
                has_token = False
    if has_token:
        clauses += 1
    return clauses


def _count_contract_markers(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(
        1
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("=== CONTRACT: ") and line.endswith(" ===")
    )


def _compute_clause_count(step: str, config: dict[str, Any]) -> int | None:
    output_dir = Path(str(config.get("output_dir", "output/")))
    input_path = Path(str(config.get("input_file", "input/raw_contracts.txt")))

    if step == "preprocess":
        return _count_contract_markers(input_path)
    if step == "clause_split":
        return _count_nonempty_lines(output_dir / "clauses.txt")
    if step == "np_chunk":
        return _count_chunks_clauses(output_dir / "chunks.txt")
    if step == "dep_parse":
        return len(_read_json_array(output_dir / "dependency.json"))
    if step == "ner":
        return len(_read_json_array(output_dir / "ner_results.json"))
    if step == "srl":
        frames = _read_json_array(output_dir / "srl_results.json")
        return len({str(frame.get("clause_id", "")) for frame in frames if str(frame.get("clause_id", "")).strip()})
    if step == "intent":
        return _count_nonempty_lines(output_dir / "intent_classification.txt")
    if step == "validate":
        return _count_nonempty_lines(output_dir / "clauses.txt")
    if step == "qa_build_kb":
        qa_cfg = config.get("qa", {}) if isinstance(config.get("qa", {}), dict) else {}
        kb_path = Path(str(qa_cfg.get("knowledge_base_path", "output/qa_knowledge_base.json")))
        return len(_read_json_array(kb_path))
    return None


def _extract_clause_id(error_text: str) -> str | None:
    match = re.search(r"\bc\d{3,}\b", error_text, flags=re.IGNORECASE)
    return match.group(0) if match else None


def resolve_steps(args: argparse.Namespace) -> list[str]:
    if args.validate:
        return ["validate"]

    if args.steps.strip().lower() == "all":
        requested = STEP_ORDER.copy()
    else:
        requested = [item.strip() for item in args.steps.split(",") if item.strip()]

    unknown = [step for step in requested if step not in STEPS]
    if unknown:
        raise ValueError(f"Unknown step(s): {', '.join(unknown)}")

    ordered = [step for step in STEP_SELECTION_ORDER if step in set(requested)]

    if args.from_step:
        if args.from_step not in STEP_SELECTION_ORDER:
            raise ValueError(f"Unknown --from-step: {args.from_step}")
        start_index = STEP_SELECTION_ORDER.index(args.from_step)
        ordered = [step for step in ordered if STEP_SELECTION_ORDER.index(step) >= start_index]

    if not ordered:
        raise ValueError("No pipeline steps selected.")

    return ordered


def write_summary(
    log_path: Path,
    run_start: datetime,
    run_end: datetime,
    input_path: str,
    selected_steps: list[str],
    records: list[dict[str, Any]],
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    total_duration = (run_end - run_start).total_seconds()

    lines = [
        "=" * 72,
        "Pipeline Run Summary",
        f"Start time: {run_start.isoformat(timespec='seconds')}",
        f"End time:   {run_end.isoformat(timespec='seconds')}",
        f"Total duration: {total_duration:.3f}s",
        f"Input: {input_path}",
        f"Steps: {', '.join(selected_steps)}",
        "-" * 72,
    ]
    for record in records:
        lines.append(
            f"- {record['step']}: {record['status']} | "
            f"clauses={record['clause_count']} | "
            f"start={record['start']} | end={record['end']} | "
            f"duration={record['duration_sec']}s"
        )
    lines.append("")

    with log_path.open("a", encoding="utf-8") as file:
        file.write("\n".join(lines))


def main() -> int:
    args = parse_args()
    config = _load_config("config.yaml")
    log_path = Path(str(config.get("log_file", "output/pipeline_log.txt")))
    run_start = datetime.now()

    try:
        selected_steps = resolve_steps(args)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 1

    print(f"[INFO] Input: {args.input}")
    print(f"[INFO] Running steps: {', '.join(selected_steps)}")

    records: list[dict[str, Any]] = []
    all_ok = True

    for step in selected_steps:
        step_start = datetime.now()
        print(f"[START] {step} @ {step_start.isoformat(timespec='seconds')}")

        status = "OK"
        clause_count: int | None = None
        try:
            ok = STEPS[step]()
            if not ok:
                status = "FAILED"
                print(f"[ERROR] {step}: returned failure status.")
        except Exception as exc:
            status = "FAILED"
            clause_id = getattr(exc, "clause_id", None) or _extract_clause_id(str(exc))
            if clause_id:
                print(f"[ERROR] {step}: {exc} | clause_id={clause_id}")
            else:
                print(f"[ERROR] {step}: {exc}")

        try:
            clause_count = _compute_clause_count(step, config)
        except Exception:
            clause_count = None

        step_end = datetime.now()
        duration = f"{(step_end - step_start).total_seconds():.3f}"
        clause_count_text = str(clause_count) if clause_count is not None else "-"
        print(
            f"[END] {step} @ {step_end.isoformat(timespec='seconds')} "
            f"(status={status}, clauses={clause_count_text}, duration={duration}s)"
        )

        records.append(
            {
                "step": step,
                "status": status,
                "clause_count": clause_count_text,
                "start": step_start.isoformat(timespec="seconds"),
                "end": step_end.isoformat(timespec="seconds"),
                "duration_sec": duration,
            }
        )

        if status != "OK":
            all_ok = False
            break

    run_end = datetime.now()
    write_summary(log_path, run_start, run_end, args.input, selected_steps, records)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
