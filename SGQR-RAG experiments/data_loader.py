"""Data loading utilities for the RAQR experiment."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class QueryItem:
    query_id: int
    query: str
    conversation_history: List[str]
    gold_document_id: int
    gold_answer: str


@dataclass
class DocumentItem:
    doc_id: int
    text: str
    title: str = ""
    context: str = ""


def _load_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def default_data_paths() -> Tuple[Path, Path]:
    """Return default data paths under current workspace root.

    Expected layout:
    - <workspace>/manual.json
    - <workspace>/manual_QAs.json
    - <workspace>/raqr_experiment/
    """
    base_dir = Path(__file__).resolve().parents[1]
    manual_path = base_dir / "manual.json"
    qa_path = base_dir / "manual_QAs.json"
    return manual_path, qa_path


def load_queries(path: str | Path) -> List[QueryItem]:
    raw = _load_json(path)
    items: List[QueryItem] = []
    for row in raw:
        items.append(
            QueryItem(
                query_id=int(row["query_id"]),
                query=str(row["query"]),
                conversation_history=list(row.get("conversation_history", [])),
                gold_document_id=int(row["gold_document_id"]),
                gold_answer=str(row.get("gold_answer", "")),
            )
        )
    return items


def load_documents(path: str | Path) -> List[DocumentItem]:
    raw = _load_json(path)
    items: List[DocumentItem] = []
    for row in raw:
        items.append(
            DocumentItem(
                doc_id=int(row["doc_id"]),
                text=str(row["text"]),
                title=str(row.get("title", "")),
                context=str(row.get("context", "")),
            )
        )
    return items


def _remove_context_heading_line(context: str) -> str:
    """Remove heading line before first newline in manual context blocks."""
    c = (context or "").strip()
    if "\n" not in c:
        return c
    return c.split("\n", 1)[1].strip()


def load_documents_from_manual(path: str | Path | None = None) -> List[DocumentItem]:
    """Load document corpus from manual.json.

    Each entry in manual.json is converted to a document, and list index is used as doc_id
    to align with Context_ids in manual_QAs.json.
    """
    manual_path, _ = default_data_paths()
    target = Path(path) if path else manual_path
    raw = _load_json(target)

    if not isinstance(raw, list):
        raise ValueError(f"manual.json format error: expected list, got {type(raw)}")

    items: List[DocumentItem] = []
    for idx, row in enumerate(raw):
        title = str(row.get("title", "")).strip()
        context = _remove_context_heading_line(str(row.get("context", "")))
        page = str(row.get("page", "")).strip()

        text_parts = []
        if title:
            text_parts.append(title)
        if context:
            text_parts.append(context)
        if page:
            text_parts.append(f"[PAGE] {page}")
        text = "\n".join(text_parts).strip()

        items.append(DocumentItem(doc_id=idx, text=text, title=title, context=context))
    return items


def load_queries_from_manual_qas(path: str | Path | None = None) -> List[QueryItem]:
    """Load multi-turn queries from manual_QAs.json.

    Builds one training/evaluation sample for each user query turn.
    Conversation history is constructed from previous turns in the same dialogue group:
    - User: previous query
    - Assistant: previous answer
    """
    _, qa_path = default_data_paths()
    target = Path(path) if path else qa_path
    raw = _load_json(target)

    if not isinstance(raw, dict):
        raise ValueError(f"manual_QAs.json format error: expected dict, got {type(raw)}")

    items: List[QueryItem] = []
    next_query_id = 0

    for _, sessions in raw.items():
        if not isinstance(sessions, list):
            continue

        for session in sessions:
            if not isinstance(session, dict):
                continue

            queries = session.get("Queries", [])
            answers = session.get("Answers", [])
            context_ids = session.get("Context_ids", [])

            if not isinstance(queries, list) or not isinstance(context_ids, list):
                continue

            turn_count = min(len(queries), len(context_ids))
            history: List[str] = []

            for i in range(turn_count):
                q = str(queries[i]).strip()
                if not q:
                    continue

                try:
                    gold_doc_id = int(context_ids[i])
                except Exception:
                    continue

                items.append(
                    QueryItem(
                        query_id=next_query_id,
                        query=q,
                        conversation_history=history.copy(),
                        gold_document_id=gold_doc_id,
                        gold_answer=(str(answers[i]).strip() if i < len(answers) else ""),
                    )
                )
                next_query_id += 1

                history.append(f"User: {q}")
                if i < len(answers):
                    ans = str(answers[i]).strip()
                    if ans:
                        history.append(f"Assistant: {ans}")

    return items
