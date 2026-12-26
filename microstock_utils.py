"""Small, dependency-free helpers used by MicrostockForge."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Callable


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


def _image_data_factory(factory: Callable[[bytes], object] | None = None):
    if factory is not None:
        return factory
    import pyexiv2

    return pyexiv2.ImageData


def _close_image_data(image) -> None:
    close = getattr(image, "close", None)
    if callable(close):
        close()


def read_embedded_metadata(
    image_path: str | Path,
    *,
    image_data_factory: Callable[[bytes], object] | None = None,
) -> tuple[dict, dict, dict]:
    """Read metadata from bytes so Windows Unicode paths never reach Exiv2."""
    payload = Path(image_path).read_bytes()
    image = _image_data_factory(image_data_factory)(payload)
    try:
        return image.read_exif(), image.read_iptc(), image.read_xmp()
    finally:
        _close_image_data(image)


def write_embedded_metadata(
    image_path: str | Path,
    *,
    exif_data: dict | None = None,
    iptc_data: dict | None = None,
    xmp_data: dict | None = None,
    image_data_factory: Callable[[bytes], object] | None = None,
) -> None:
    """Modify metadata in memory and atomically replace the original image.

    Python handles the filesystem path, including accents and other Unicode
    characters. Exiv2 receives only image bytes, avoiding its Windows path
    encoding failures. The original file stays untouched if metadata writing
    fails before the replacement is complete.
    """
    target = Path(image_path)
    image = _image_data_factory(image_data_factory)(target.read_bytes())
    try:
        if exif_data:
            image.modify_exif(exif_data)
        if iptc_data:
            image.modify_iptc(iptc_data)
        if xmp_data:
            image.modify_xmp(xmp_data)
        updated_payload = image.get_bytes()
    finally:
        _close_image_data(image)

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=".metadata.tmp",
            delete=False,
        ) as temporary:
            temporary.write(updated_payload)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, target)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _find_json_object(text: str) -> dict | None:
    """Find the first valid JSON object even when a model adds surrounding text."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            payload, _end = decoder.raw_decode(text[match.start():])
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if isinstance(payload, dict):
            return payload
    return None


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

    payload = _find_json_object(cleaned)
    if payload is not None:
        title = str(payload.get("title", "")).strip()
        description = str(payload.get("description", "")).strip()
        raw_keywords = payload.get("keywords", [])
        if isinstance(raw_keywords, str):
            keywords = re.split(r"[,;\n]+", raw_keywords)
        elif isinstance(raw_keywords, list):
            keywords = [str(item) for item in raw_keywords]
    else:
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
