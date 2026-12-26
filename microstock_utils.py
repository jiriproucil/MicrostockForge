"""Small, dependency-free helpers used by MicrostockForge."""

from __future__ import annotations

import json
import re
from pathlib import Path


def safe_output_path(source_path: str | Path) -> Path:
    """Return a non-existing JPG output path without touching the source file."""
    source = Path(source_path)
    output_dir = source.parent / "JPG"
    output_dir.mkdir(exist_ok=True)

    safe_stem = re.sub(r"[^a-zA-Z0-9._-]", "_", source.stem).strip("_") or "image"
    candidate = output_dir / f"{safe_stem}.jpg"
    if not candidate.exists():
        return candidate

    source_type = source.suffix.lower().lstrip(".") or "image"
    candidate = output_dir / f"{safe_stem}__{source_type}.jpg"
    counter = 2
    while candidate.exists():
        candidate = output_dir / f"{safe_stem}__{source_type}_{counter}.jpg"
        counter += 1
    return candidate


def parse_metadata_response(raw_data: str) -> tuple[str, str, list[str]]:
    """Parse AI metadata from JSON first, with legacy labelled-text fallback."""
    if not isinstance(raw_data, str) or not raw_data.strip():
        return "Untitled", "", []

    cleaned = raw_data.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I)

    title = ""
    description = ""
    keywords: list[str] = []

    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            title = str(payload.get("title", "")).strip()
            description = str(payload.get("description", "")).strip()
            raw_keywords = payload.get("keywords", [])
            if isinstance(raw_keywords, str):
                keywords = re.split(r"[,;\n]+", raw_keywords)
            elif isinstance(raw_keywords, list):
                keywords = [str(item) for item in raw_keywords]
    except (json.JSONDecodeError, TypeError, ValueError):
        field_pattern = r"{label}:\s*(.*?)(?=\s+(?:Title|Description|Keywords):|\Z)"

        def field(label: str, default: str = "") -> str:
            match = re.search(field_pattern.format(label=re.escape(label)), cleaned, re.I | re.S)
            return match.group(1).strip() if match else default

        title = field("Title", "Untitled")
        description = field("Description", "")
        keywords = re.split(r"[,;\n]+", field("Keywords", ""))

    unique_keywords: list[str] = []
    seen: set[str] = set()
    for keyword in keywords:
        normalized = keyword.strip().strip("-•")
        key = normalized.casefold()
        if normalized and key not in seen:
            unique_keywords.append(normalized)
            seen.add(key)

    return (title or "Untitled")[:70], description[:250], unique_keywords[:50]
