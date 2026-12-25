"""Image-to-action extraction (Feature 4). Business-card fields are
extracted via Gemini's native multimodal input; any field not clearly
printed on the card must come back null rather than guessed -- the brief's
sample card deliberately omits a phone number to test this.
"""
from __future__ import annotations

import json
from pathlib import Path

from app import config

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
    from google.genai import types

    client = _get_client()
    image_bytes = image_path.read_bytes()
    mime_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"

    resp = client.models.generate_content(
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
        return {
            "parse_error": True,
            "raw_response": text,
            "low_confidence_fields": FIELDS,
            **{f: None for f in FIELDS},
        }

    for f in FIELDS:
        data.setdefault(f, None)
    data.setdefault("low_confidence_fields", [f for f in FIELDS if not data.get(f)])
    data["parse_error"] = False
    return data
