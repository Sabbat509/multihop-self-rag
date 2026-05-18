from __future__ import annotations

import json
import re
from typing import Any

REFLECTION_KEYS = {
    "retrieval": "[Retrieval]",
    "no_retrieval": "[No Retrieval]",
    "relevant": "[Relevant]",
    "irrelevant": "[Irrelevant]",
    "fully_supported": "[Fully supported]",
    "partially_supported": "[Partially supported]",
    "no_support": "[No support]",
}


def strip_reflection_tokens(text: str) -> str:
    text = str(text)
    text = re.sub(r"\[(?:No )?Retrieval\]", " ", text)
    text = re.sub(r"\[(?:Irrelevant|Relevant)\]", " ", text)
    text = re.sub(r"\[(?:Fully supported|Partially supported|No support)\]", " ", text)
    text = re.sub(r"\[Utility:\s*[1-5]\]", " ", text)
    text = re.sub(r"</?s>", " ", text)
    return " ".join(text.split()).strip()


def parse_json_object(text: str) -> dict[str, Any]:
    raw = str(text).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {}


def _reflection_label(value: Any, mapping: dict[str, str], default: str) -> str:
    normalized = str(value or "").strip().lower()
    normalized = normalized.strip("[]")
    normalized = re.sub(r"\s+", " ", normalized)
    return mapping.get(normalized, default)


def normalize_reflection_payload(payload: dict[str, Any], fallback_answer: str) -> dict[str, Any]:
    answer = str(payload.get("answer") or fallback_answer).strip()
    retrieval = _reflection_label(
        payload.get("retrieval"),
        {"retrieval": "[Retrieval]", "retrieve": "[Retrieval]", "no retrieval": "[No Retrieval]", "no_retrieval": "[No Retrieval]"},
        "[Retrieval]",
    )
    support = _reflection_label(
        payload.get("support"),
        {
            "fully supported": "[Fully supported]",
            "fully_supported": "[Fully supported]",
            "partially supported": "[Partially supported]",
            "partially_supported": "[Partially supported]",
            "no support": "[No support]",
            "no_support": "[No support]",
        },
        "[Partially supported]",
    )
    try:
        utility = int(payload.get("utility", 3))
    except (TypeError, ValueError):
        utility = 3
    utility = max(1, min(5, utility))
    doc_judgments = payload.get("doc_judgments")
    if not isinstance(doc_judgments, list):
        doc_judgments = []
    normalized_docs = []
    for item in doc_judgments:
        if not isinstance(item, dict):
            continue
        try:
            rank = int(item.get("rank"))
        except (TypeError, ValueError):
            continue
        relevance = _reflection_label(
            item.get("relevance"),
            {"relevant": "[Relevant]", "irrelevant": "[Irrelevant]", "not relevant": "[Irrelevant]"},
            "[Irrelevant]",
        )
        normalized_docs.append({"rank": rank, "relevance": relevance})
    return {
        "answer": answer,
        "retrieval": retrieval,
        "support": support,
        "utility": utility,
        "doc_judgments": normalized_docs,
    }


def self_rag_output_text(payload: dict[str, Any]) -> str:
    return " ".join(
        [
            str(payload.get("retrieval", "[Retrieval]")),
            str(payload.get("answer", "")).strip(),
            str(payload.get("support", "[Partially supported]")),
            f"[Utility:{int(payload.get('utility', 3))}]",
        ]
    ).strip()
