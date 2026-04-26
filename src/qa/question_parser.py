from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any


STOPWORDS = {
    "là",
    "của",
    "và",
    "với",
    "trong",
    "khi",
    "nếu",
    "thì",
    "lại",
    "ra",
    "làm",
    "gì",
    "bao",
    "nào",
    "ai",
    "điều",
    "cái",
    "được",
    "có",
    "không",
    "như",
    "là",
}

INTENT_KEYWORDS = {
    "Obligation": ("phải", "nghĩa vụ", "bắt buộc"),
    "Prohibition": ("không được", "cấm"),
    "Right": ("có quyền", "được phép", "những quyền", "quyền gì", "quyền lợi"),
    "Termination Condition": ("chấm dứt", "hết hiệu lực", "thanh lý"),
}

TIME_MARKERS = ("khi nào", "bao giờ", "thời hạn", "trong bao lâu", "bao lâu", "đến ngày")

CONTRACT_TYPE_MAP = {
    "mua bán": "hop_dong_mua_ban",
    "lao động": "hop_dong_lao_dong",
    "dịch vụ": "hop_dong_dich_vu",
    "thuê nhà": "hop_dong_thue_nha",
    "vận chuyển": "hop_dong_van_chuyen",
    "hợp tác": "hop_dong_hop_tac",
    "tư vấn": "hop_dong_tu_van",
    "xây dựng": "hop_dong_xay_dung",
    "thuê văn phòng": "hop_dong_thue_van_phong",
    "đại lý": "hop_dong_dai_ly",
    "cho vay": "hop_dong_cho_vay",
    "nhượng quyền": "hop_dong_nhuong_quyen",
    "gia công": "hop_dong_gia_cong",
    "thuê thiết bị": "hop_dong_thue_thiet_bi",
    "bảo hiểm": "hop_dong_bao_hiem",
    "chuyển nhượng": "hop_dong_chuyen_nhuong",
    "quảng cáo": "hop_dong_quang_cao",
}

QUESTION_TYPE_PATTERNS = {
    "when": ("khi nào", "bao giờ"),
    "who": ("ai", "bên nào"),
    "what": ("cái gì", "điều gì", "là gì", "gì"),
    "can": ("có thể", "có được"),
    "must": ("có phải", "phải"),
}

PREDICATE_PHRASES = (
    "chấm dứt",
    "thanh toán",
    "cho thuê",
    "nộp phí",
    "bồi thường",
    "hủy bỏ",
    "hủy",
    "nộp",
    "trả",
    "phạt",
    "vi phạm",
    "địa chỉ",
    "mã số thuế",
    "đại diện",
    "điện thoại",
    "tên công ty",
)
VERB_UNIGRAMS = {
    "nộp",
    "trả",
    "phạt",
    "thanh",
    "toán",
    "chấm",
    "dứt",
    "thuê",
    "hủy",
    "làm",
}


def _normalize_nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value or "")


def _normalize_for_match(value: str) -> str:
    return " ".join(_normalize_nfc(value).casefold().split())


def _load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        return {"output_dir": "output/"}

    try:
        import yaml  # type: ignore

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except ImportError:
        pass

    data: dict[str, Any] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        data[key.strip()] = value.strip()
    return data


@lru_cache(maxsize=1)
def _load_party_gazetteer() -> tuple[str, ...]:
    config = _load_config("config.yaml")
    output_dir = Path(str(config.get("output_dir", "output/")))
    ner_path = output_dir / "ner_results.json"
    if not ner_path.exists():
        return ()

    try:
        data = json.loads(ner_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return ()
    if not isinstance(data, list):
        return ()

    dedup: dict[str, str] = {}
    for row in data:
        if not isinstance(row, dict):
            continue
        entities = row.get("entities", [])
        if not isinstance(entities, list):
            continue
        for entity in entities:
            if not isinstance(entity, dict):
                continue
            if str(entity.get("label", "")).strip() != "PARTY":
                continue
            text = _normalize_nfc(str(entity.get("text", "")).strip())
            if not text:
                continue
            key = _normalize_for_match(text)
            if key and key not in dedup:
                dedup[key] = text

    return tuple(
        dedup[key]
        for key in sorted(dedup.keys(), key=lambda item: len(item), reverse=True)
    )


def _extract_agent(normalized: str) -> str | None:
    match = re.search(r"(?<!\w)bên\s*([ab])(?!\w)", normalized)
    if match:
        return f"Bên {match.group(1).upper()}"

    for party in _load_party_gazetteer():
        party_norm = _normalize_for_match(party)
        if not party_norm:
            continue
        if party_norm in normalized:
            m = re.fullmatch(r"bên\s*([ab])", party_norm)
            if m:
                return f"Bên {m.group(1).upper()}"
            return party
    return None


def _extract_intent(normalized: str) -> str | None:
    for label in ("Termination Condition", "Prohibition", "Right", "Obligation"):
        if any(keyword in normalized for keyword in INTENT_KEYWORDS[label]):
            return label
    return None


def _is_time_query(normalized: str) -> bool:
    return any(marker in normalized for marker in TIME_MARKERS)


def _detect_question_type(normalized: str) -> str:
    if any(marker in normalized for marker in QUESTION_TYPE_PATTERNS["when"]):
        return "when"
    if re.search(r"(?<!\w)(ai|bên nào)(?!\w)", normalized):
        return "who"
    if any(marker in normalized for marker in QUESTION_TYPE_PATTERNS["can"]):
        return "can"
    if any(marker in normalized for marker in QUESTION_TYPE_PATTERNS["must"]):
        return "must"
    if any(marker in normalized for marker in QUESTION_TYPE_PATTERNS["what"]):
        return "what"
    return "other"


def _tokenize(normalized: str) -> list[str]:
    return re.findall(r"[0-9a-zA-ZÀ-ỹđ]+", normalized)


def _extract_predicate_keywords(normalized: str, tokens: list[str]) -> list[str]:
    found: list[str] = []
    for phrase in PREDICATE_PHRASES:
        if phrase in normalized and phrase not in found:
            found.append(phrase)

    for token in tokens:
        if token in VERB_UNIGRAMS and token not in found:
            found.append(token)

    return found


def _extract_contract_filter(normalized: str) -> tuple[str | None, set[str]]:
    for contract_type, filename in CONTRACT_TYPE_MAP.items():
        if contract_type in normalized:
            return filename, set(_tokenize(contract_type))
    return None, set()


def _extract_theme_keywords(
    tokens: list[str],
    predicate_keywords: list[str],
    agent: str | None,
    contract_type_tokens: set[str] | None = None,
) -> list[str]:
    predicate_token_set: set[str] = set()
    for item in predicate_keywords:
        predicate_token_set.update(_tokenize(item))

    agent_tokens = set(_tokenize(_normalize_for_match(agent or "")))
    exclude = (contract_type_tokens or set()) | {"hợp", "đồng"}
    themes: list[str] = []
    seen: set[str] = set()

    for token in tokens:
        if token in STOPWORDS:
            continue
        if token in predicate_token_set:
            continue
        if token in agent_tokens:
            continue
        if token in exclude:
            continue
        if len(token) <= 1:
            continue
        if token not in seen:
            seen.add(token)
            themes.append(token)
    return themes


def parse_question(question: str) -> dict[str, Any]:
    raw = _normalize_nfc(question)
    normalized = _normalize_for_match(raw)
    agent = _extract_agent(normalized)
    intent = _extract_intent(normalized)
    time_query = _is_time_query(normalized)
    question_type = _detect_question_type(normalized)
    contract_filter, contract_type_tokens = _extract_contract_filter(normalized)

    tokens = _tokenize(normalized)
    predicate_keywords = _extract_predicate_keywords(normalized, tokens)
    theme_keywords = _extract_theme_keywords(tokens, predicate_keywords, agent, contract_type_tokens)

    return {
        "raw": raw,
        "normalized": normalized,
        "agent": agent,
        "intent": intent,
        "time_query": time_query,
        "predicate_keywords": predicate_keywords,
        "theme_keywords": theme_keywords,
        "question_type": question_type,
        "contract_filter": contract_filter,
    }
