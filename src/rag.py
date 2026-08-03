"""RAG retrieval — loads the knowledge base and returns relevant documents for a user query."""

import json
import os
from typing import List, Dict


_KB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base.json")


def _load_kb(path: str = _KB_PATH) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["documents"]


def retrieve(genre: str, mood: str, top_k: int = 3, kb_path: str = _KB_PATH) -> List[Dict]:
    """Returns the top_k most relevant knowledge-base documents for the given genre and mood.

    Relevance is scored by tag overlap: exact genre/mood matches score highest,
    combined genre+mood documents score a bonus.
    """
    docs = _load_kb(kb_path)
    targets = {genre.lower(), mood.lower()}

    ranked = []
    for doc in docs:
        tags = {t.lower() for t in doc.get("tags", [])}
        overlap = len(tags & targets)
        if overlap > 0:
            ranked.append((overlap, doc))

    ranked.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in ranked[:top_k]]


def format_context(docs: List[Dict]) -> str:
    """Joins retrieved documents into a single context string for injection into prompts."""
    if not docs:
        return "No specific genre or mood context found."
    return "\n\n".join(
        f"[{doc['id']}] {doc['content']}"
        for doc in docs
    )
