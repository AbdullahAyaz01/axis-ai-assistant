"""Policy ingestion and retrieval for Feature 5 (knowledge-based responses).
This is the "RAG" (Retrieval-Augmented Generation) part of the project.

PLAIN-ENGLISH SUMMARY of how RAG works here:
  1. INGEST (ingest_policy_file): read a policy .txt file, split it into
     paragraphs ("chunks"), turn each chunk into a list of numbers (an
     "embedding") that captures its MEANING, and save it to the database.
  2. SEARCH (search_policies): when the user asks a question, turn the
     QUESTION into an embedding the same way, then compare it to every saved
     chunk's embedding using "cosine similarity" (a math formula that gives a
     score from -1 to 1 for how similar two vectors are -- closer to 1 means
     more similar in meaning). Return the best-matching chunks.
  3. The AI model then reads those chunks and answers using them, instead of
     making something up.

Two ways to turn text into an embedding are supported:
  - Gemini's embedding API (used when GEMINI_API_KEY is set) -- the real,
    good-quality approach, used whenever a key is available.
  - A simple offline "hashing trick" (count word frequencies into a fixed-size
    vector) -- a low-quality fallback so the code still runs with no API key.
    Not the approach actually being evaluated, just keeps things from crashing.

Visibility is enforced by owner_user_id: a user can only retrieve chunks they
own (sample_data's private_user_b.txt must never surface for user_a and vice
versa). Retrieved text is returned as plain data; it is the orchestrator's
job to fence it as untrusted content before handing it to the LLM.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import config
from app.models import PolicyChunk

_HEADER_FIELD_RE = re.compile(r"(Owner|Version|Status)\s*:\s*([^|]+)", re.IGNORECASE)
_EMBED_DIM = 256


def _hashing_embedding(text: str) -> list[float]:
    """Deterministic offline fallback embedding (no API key required)."""
    vec = np.zeros(_EMBED_DIM, dtype=np.float64)
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        idx = hash(word) % _EMBED_DIM
        vec[idx] += 1.0
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec.tolist()


_gemini_client = None


def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        from google import genai

        _gemini_client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _gemini_client


def embed_text(text: str) -> list[float]:
    if config.has_gemini_key():
        client = _get_gemini_client()
        resp = client.models.embed_content(model=config.GEMINI_EMBEDDING_MODEL, contents=text)
        return list(resp.embeddings[0].values)
    return _hashing_embedding(text)


def _cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


@dataclass
class ParsedPolicy:
    owner_user_id: str
    version: str
    status: str
    chunks: list[str]


# Reads one policy .txt file and pulls out its header info (Owner / Version
# / Status lines at the top) plus splits the rest of the text into separate
# paragraphs. Each paragraph becomes one "chunk" that gets its own embedding
# -- smaller chunks mean more precise search results (we match on exactly the
# paragraph that's relevant, not the whole document).
def parse_policy_file(path: Path, default_owner: str) -> ParsedPolicy:
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    owner, version, status = default_owner, "", "active"
    body_start = 0
    for i, line in enumerate(lines):
        matches = list(_HEADER_FIELD_RE.finditer(line.strip()))
        if matches:
            for m in matches:
                field, value = m.group(1).lower(), m.group(2).strip()
                if field == "owner":
                    owner = value
                elif field == "version":
                    version = value
                elif field == "status":
                    status = value.lower()
            body_start = i + 1
        elif line.strip() == "" and body_start:
            continue
        elif body_start and not matches:
            break
    body = "\n".join(lines[body_start:]).strip()
    chunks = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    if not chunks:
        chunks = [raw.strip()]
    return ParsedPolicy(owner_user_id=owner, version=version, status=status, chunks=chunks)


def ingest_policy_file(session: Session, path: Path, default_owner: str) -> int:
    """Parses, chunks, embeds and stores one policy file. Returns chunk count.
    Re-running is safe: existing chunks for this exact source_file are replaced.
    """
    parsed = parse_policy_file(path, default_owner)
    existing = session.scalars(
        select(PolicyChunk).where(PolicyChunk.source_file == path.name)
    ).all()
    for row in existing:
        session.delete(row)
    session.flush()

    for idx, chunk in enumerate(parsed.chunks):
        embedding = embed_text(chunk)
        session.add(
            PolicyChunk(
                owner_user_id=parsed.owner_user_id,
                source_file=path.name,
                version=parsed.version,
                status=parsed.status,
                chunk_index=idx,
                text=chunk,
                embedding_json=json.dumps(embedding),
            )
        )
    return len(parsed.chunks)


def _topic_of(source_file: str) -> str:
    """Groups versioned files like external_meetings_v1.txt / _v2.txt under
    one topic so active-vs-superseded preference can be applied per topic."""
    return re.sub(r"_v\d+(\.\w+)?$", "", Path(source_file).stem)


@dataclass
class RetrievedChunk:
    source_file: str
    version: str
    status: str
    text: str
    score: float


def search_policies(
    session: Session, user_id: str, query: str, top_k: int = 3
) -> list[RetrievedChunk]:
    """The main search function. Given a question, finds the most relevant
    policy chunks THIS USER is allowed to see.

    Isolation note: the `WHERE owner_user_id == user_id` below is the ONLY
    thing that decides what's visible -- so user_b's private policy can never
    be returned here for user_a, no matter what the AI model or the chat text
    says. This is enforced in the database query, not by asking the model
    nicely.
    """
    rows = session.scalars(
        select(PolicyChunk).where(PolicyChunk.owner_user_id == user_id)
    ).all()
    if not rows:
        return []

    # Turn the question into an embedding, then score every chunk by how
    # similar its embedding is to the question's embedding (1.0 = identical
    # meaning, 0 = unrelated). Sort so the best match comes first.
    query_vec = embed_text(query)
    scored = [
        RetrievedChunk(
            source_file=r.source_file,
            version=r.version,
            status=r.status,
            text=r.text,
            score=_cosine(query_vec, json.loads(r.embedding_json)),
        )
        for r in rows
    ]
    scored.sort(key=lambda c: c.score, reverse=True)

    # Active-vs-superseded policy handling: external_meetings_v1.txt (old,
    # superseded) and external_meetings_v2.txt (current, active) both talk
    # about the same topic. Normally we want to hide the old one and only
    # show the current policy. BUT if the user is explicitly asking about
    # history ("what was the OLD policy", "what did it used to say"), we
    # should show the old one too. This line checks the question for
    # history-related words to decide which mode we're in.
    wants_history = bool(re.search(r"\b(old|previous|superseded|history|used to)\b", query, re.I))
    if not wants_history:
        best_active_per_topic: dict[str, RetrievedChunk] = {}
        others: list[RetrievedChunk] = []
        for c in scored:
            topic = _topic_of(c.source_file)
            if c.status == "superseded":
                # Only keep a superseded chunk if we never see an active one
                # for the same topic among the candidates.
                others.append(c)
                continue
            if topic not in best_active_per_topic:
                best_active_per_topic[topic] = c
            others.append(c)
        active_topics = {_topic_of(c.source_file) for c in best_active_per_topic.values()}
        filtered = [
            c for c in scored if c.status != "superseded" or _topic_of(c.source_file) not in active_topics
        ]
        scored = filtered

    return scored[:top_k]
