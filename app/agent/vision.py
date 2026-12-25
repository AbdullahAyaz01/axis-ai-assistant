"""Image-to-action extraction (Feature 4). Business-card fields are
extracted via Gemini's native multimodal input; any field not clearly
printed on the card must come back null rather than guessed -- the brief's
sample card deliberately omits a phone number to test this.
"""
from __future__ import annotations

import json
from pathlib import Path

from app import config
from app.agent.llm_router import run_with_timeout

_client = None


def _get_client():
    global _client
    if _client is None:
        from google import genai

        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


EXTRACTION_PROMPT = (
    "Extract contact information from this business card image. Respond with ONLY a JSON "
    "object (no markdown fences, no commentary) with exactly these keys: name, title, "
    "company, email, phone, website. If a field is not clearly printed on the card, set its "
    "value to null -- never invent or guess a value that is not visibly present. Also include "
    "a 'low_confidence_fields' array listing the name of any field you set to null or are "
    "genuinely unsure about."
)

FIELDS = ["name", "title", "company", "email", "phone", "website"]


def extract_business_card(image_path: Path) -> dict:
    """Sends the business-card image straight to Gemini (it can read images
    natively, same as it reads text) along with instructions asking for a
    JSON object back. This is the whole "OCR"/extraction step -- no separate
    image-reading library needed, the AI model does it directly.

    `response_mime_type="application/json"` tells Gemini to guarantee its
    reply IS valid JSON (not markdown, not extra chat text around it), so we
    can safely json.loads() it below.
    """
    from google.genai import types

    client = _get_client()
    image_bytes = image_path.read_bytes()
    mime_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"

    # run_with_timeout (app/agent/llm_router.py) bounds how long we'll wait
    # for Gemini -- without it, a slow/overloaded response here would hang
    # the business-card upload indefinitely with no feedback.
    resp = run_with_timeout(
        client.models.generate_content,
        model=config.GEMINI_MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            types.Part(text=EXTRACTION_PROMPT),
        ],
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )

    text = (resp.text or "").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Extremely rare since we asked for guaranteed JSON, but if parsing
        # ever fails, fail safe: mark every field as low-confidence instead
        # of crashing or guessing.
        return {
            "parse_error": True,
            "raw_response": text,
            "low_confidence_fields": FIELDS,
            **{f: None for f in FIELDS},
        }

    # Make sure every expected key is present even if the model skipped one,
    # and make sure any missing field (like the business card's missing
    # phone number) is flagged as low-confidence so the orchestrator/user
    # gets asked to confirm it before we save it as a contact.
    for f in FIELDS:
        data.setdefault(f, None)
    data.setdefault("low_confidence_fields", [f for f in FIELDS if not data.get(f)])
    data["parse_error"] = False
    return data
