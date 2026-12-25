"""Knowledge-base search tool (Feature 5). Thin wrapper around app.agent.rag
so the tool-dispatch layer has one place per brief-listed tool category.
"""
from __future__ import annotations

from sqlalchemy.orm import Session  # SQLAlchemy: type of one DB connection/transaction

from app.agent.rag import search_policies
from app.tools._failure import ToolFailure, should_fail

TOOL_NAME = "search_knowledge_base"


def search_knowledge_base(session: Session, user_id: str, query: str, top_k: int = 3) -> dict:
    """Looks up the most relevant company-policy excerpts for this user's
    question. All of the real work (turning text into embeddings, scoring,
    active-vs-superseded filtering) happens in app/agent/rag.py -- this
    function just adapts that into the same {"status"/"results": ...}-style
    dict shape every other tool returns, and adds the simulated-failure hook.
    """
    if should_fail(session, TOOL_NAME):
        raise ToolFailure(TOOL_NAME, "Simulated failure: knowledge base unavailable.")

    results = search_policies(session, user_id, query, top_k=top_k)
    if not results:
        return {"results": [], "note": "No matching policy documents found for this user."}
    return {
        "results": [
            {
                "source_file": r.source_file,
                "version": r.version,
                "status": r.status,
                "text": r.text,
                "relevance_score": round(r.score, 4),
            }
            for r in results
        ]
    }
