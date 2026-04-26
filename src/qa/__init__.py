from __future__ import annotations

from importlib import import_module
from typing import Any


__all__ = [
    "load_knowledge_base",
    "save_knowledge_base",
    "parse_question",
    "retrieve",
    "format_answer",
    "format_answer_json",
    "process_question",
]


_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "load_knowledge_base": ("src.qa.knowledge_base", "load_knowledge_base"),
    "save_knowledge_base": ("src.qa.knowledge_base", "save_knowledge_base"),
    "parse_question": ("src.qa.question_parser", "parse_question"),
    "retrieve": ("src.qa.retriever", "retrieve"),
    "format_answer": ("src.qa.answer_formatter", "format_answer"),
    "format_answer_json": ("src.qa.answer_formatter", "format_answer_json"),
    "process_question": ("src.qa.cli", "process_question"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORT_MAP.get(name)
    if target is None:
        raise AttributeError(f"module 'src.qa' has no attribute {name!r}")
    module_name, attr_name = target
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
