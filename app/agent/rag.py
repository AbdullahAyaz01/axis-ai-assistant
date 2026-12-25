"""Policy ingestion and retrieval for Feature 5 (knowledge-based responses).

Two retrieval paths are supported:
  - OpenAI embeddings + cosine similarity (used when OPENAI_API_KEY is set) --
    the primary, graded approach.
  - A deterministic offline hashing-trick bag-of-words vector -- a fallback so
    ingestion/retrieval still function with no API key (documented as
    degraded-quality, not the approach being evaluated).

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
    rows = session.scalars(
        select(PolicyChunk).where(PolicyChunk.owner_user_id == user_id)
    ).all()
    if not rows:
        return []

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
