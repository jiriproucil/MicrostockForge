"""Small, dependency-free helpers used by MicrostockForge."""

from __future__ import annotations

import errno
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Callable

from embedded_metadata import (ImageLimitError, JPEG_RESOLUTION, has_heif_transform, limit_jpeg_bytes,
                               read_embedded_metadata, sanitize_converted_metadata, transfer_metadata,
                               write_embedded_metadata)

RAW_EXTENSIONS = {
    ".cr2", ".nef", ".arw", ".dng", ".orf", ".rw2", ".pef", ".raf", ".crw",
    ".erf", ".kdc", ".mrw", ".sr2", ".srf",
}


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp",
    ".heic", ".heif",
} | RAW_EXTENSIONS


def library_image_files(folder, extensions=IMAGE_EXTENSIONS, *, external_links=None, scan_errors=None):
    folder = Path(folder).resolve()
    sources = {}
    for entry in folder.iterdir():
        if entry.suffix.lower() not in extensions:
            continue
        try:
            source = entry
            if entry.is_symlink():
                try:
                    source = entry.resolve()
                except (OSError, RuntimeError):
                    source = None
                if source is None or source.parent != folder or not source.is_file():
                    if external_links is not None:
                        external_links[entry] = source
                    continue
            elif not source.is_file():
                continue
            sources[str(source)] = source
        except OSError as exc:
            if scan_errors is not None:
                scan_errors.append((entry.name, str(exc)))
    return sorted(sources.values(), key=lambda p: p.name.casefold())


def interruptible_request(stop_event, request, *args, **kwargs):
    """Let the caller stop waiting for a submitted HTTP request."""
    if stop_event is None:
        return request(*args, **kwargs)
    import threading
    from concurrent.futures import Future, wait

    if stop_event.is_set():
        raise InterruptedError("Stopped")
    result = Future()

    def send():
        try:
            result.set_result(request(*args, **kwargs))
        except Exception as exc:
            result.set_exception(exc)

    threading.Thread(target=send, daemon=True).start()
    while not result.done():
        wait((result,), timeout=0.15)
        if stop_event.is_set() and not result.done():
            raise InterruptedError("Stopped")
    return result.result()


def release_accelerator_memory() -> None:
    """Collect released models before returning unused CUDA/MPS memory."""
    import gc
    import sys

    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and cuda.is_available():
        cuda.empty_cache()
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        torch.mps.empty_cache()


def safe_output_path(source_path: str | Path, *, reserved=()) -> Path:
    """Return a non-existing JPG output path without touching the source file."""
    source = Path(source_path)
    output_dir = source.parent / "JPG-v3"
    if output_dir.resolve() != source.parent.resolve() / "JPG-v3":
        raise ValueError("Invalid JPG-v3 directory. / Neplatný cílový adresář JPG-v3.")
    output_dir.mkdir(exist_ok=True)

    safe_stem = re.sub(r"[^a-zA-Z0-9._-]", "_", source.stem).strip("_") or "image"
    candidate = output_dir / f"{safe_stem}.jpg"
    if candidate not in reserved and not os.path.lexists(candidate):
        return candidate

    source_type = source.suffix.lower().lstrip(".") or "image"
    candidate = output_dir / f"{safe_stem}__{source_type}.jpg"
    counter = 2
    while candidate in reserved or os.path.lexists(candidate):
        candidate = output_dir / f"{safe_stem}__{source_type}_{counter}.jpg"
        counter += 1
    return candidate


def publish_new_file(staged: Path, target: Path) -> None:
    """Publish a complete file in the same directory without replacing someone else's file."""
    if os.name == "nt":
        os.rename(staged, target)  # Windows refuses to replace an existing name.
        return
    try:
        os.link(staged, target)
    except FileExistsError:
        if not staged.samefile(target):
            raise
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
            raise
        # FAT and some network volumes do not support hard links. Claim the
        # name exclusively before replacing our own empty file.
        target.touch(exist_ok=False)
        try:
            os.replace(staged, target)
        except OSError:
            target.unlink(missing_ok=True)
            raise
        return
    staged.unlink()


def publish_unique(staged: Path, target: Path) -> Path:
    """Claim the name at publication time, including on concurrent exports."""
    candidate = target
    counter = 2
    while True:
        try:
            publish_new_file(staged, candidate)
            return candidate
        except FileExistsError:
            candidate = target.with_name(f"{target.stem}_{counter}{target.suffix}")
            counter += 1


try:
    from pi_heif import register_heif_opener
    register_heif_opener()
except (ImportError, OSError) as exc:
    _HEIF_ERROR = str(exc)
else:
    _HEIF_ERROR = None


def open_stock_image(path):
    from PIL import Image

    if Path(path).suffix.lower() in {".heic", ".heif"} and _HEIF_ERROR:
        raise OSError("HEIC decoder unavailable. Run Start again. / Chybí dekodér HEIC. "
                      "Spusťte aplikaci přes Start. " + _HEIF_ERROR)
    return Image.open(path)


def can_copy_rgb_jpeg(path):
    if Path(path).suffix.lower() not in {".jpg", ".jpeg"}:
        return False
    with open_stock_image(path) as image:
        return image.format == "JPEG" and image.mode == "RGB"


def _open_export_image(source):
    if Path(source).suffix.lower() not in RAW_EXTENSIONS:
        return open_stock_image(source)
    # Match the GUI's full RAW conversion, even if Pillow can read a TIFF preview.
    from PIL import Image
    try:
        import rawpy
    except ImportError as exc:
        raise RuntimeError("RAW export requires rawpy. / Pro export RAW je potřeba rawpy.") from exc
    with rawpy.imread(str(source)) as raw:
        return Image.fromarray(raw.postprocess(use_camera_wb=True))


def write_rgb_jpeg_copy(source, destination):
    import shutil
    if can_copy_rgb_jpeg(source):
        shutil.copyfile(source, destination)
    else:
        with _open_export_image(source) as image:
            rgb = profiled_rgb(upright_image(image))
            save_stock_jpeg(rgb, destination)
        transfer_metadata(source, destination, rgb.size)


def upright_image(image):
    """Respect decoder rotation, including HEIF files carrying only EXIF orientation."""
    from PIL import ImageOps

    original = image.info.get("original_orientation")
    if image.format == "HEIF" and original and original != 1 and not has_heif_transform(image.filename):
        image.getexif()[274] = original
    return ImageOps.exif_transpose(image)


def metadata_preview(path, size=1024):
    with open_stock_image(path) as source:
        source.draft("RGB", (size, size))
        image = upright_image(source)
        image.thumbnail((size, size))
        return profiled_rgb(image, to_srgb=True)


def profiled_rgb(image, *, to_srgb=False):
    """Return RGB pixels with a matching ICC profile for JPEG encoding."""
    from io import BytesIO
    from PIL import ImageCms

    profile = image.info.get("icc_profile")
    if image.mode in {"I;16", "I;16L", "I;16B", "I;16N"}:
        # Direct 16-bit -> RGB conversion clips every sample above 255.
        image = image.convert("I").point(lambda x: x * (1 / 257) + 0.5).convert("L")
    if image.mode in ("RGBA", "RGBa", "LA", "La", "PA") or "transparency" in image.info:
        from PIL import Image

        mode = "L" if image.mode in ("LA", "La", "L") else "RGB"
        rgba = image.convert("LA").convert("RGBA") if image.mode == "La" else image.convert("RGBA")
        image = Image.new(mode, rgba.size, "white")
        image.paste(rgba.convert(mode), mask=rgba.getchannel("A"))
    if profile:
        try:
            source = ImageCms.ImageCmsProfile(BytesIO(profile))
            if to_srgb or source.profile.xcolor_space.strip() != "RGB":
                srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
                pixels = image.convert("RGB") if image.mode in ("P", "RGBA") else image
                return ImageCms.profileToProfile(pixels, source, srgb, outputMode="RGB")
        except (OSError, ValueError, ImageCms.PyCMSError):
            profile = None
    rgb = image.convert("RGB")
    rgb.info["icc_profile"] = profile
    return rgb


MAX_JPEG_BYTES = 46 * 1024 * 1024


def save_stock_jpeg(image, destination, *, icc_profile=None):
    from PIL import Image

    exif = Image.Exif()
    exif[282], exif[283], exif[296] = 300, 300, 2
    image.save(destination, "JPEG", quality=100, subsampling=0, dpi=(300, 300),
               exif=exif, icc_profile=icc_profile or image.info.get("icc_profile"))


def write_json_atomic(path: str | Path, data, *, indent: int = 2) -> None:
    """Write JSON so that the target is either the old or the new complete file.

    The data is serialized first and written to a temporary file in the same
    folder, which then replaces the target in one step. A crash, a full disk or
    a value that cannot be serialized therefore never leaves a half-written
    settings file behind.
    """
    target = Path(path)
    payload = json.dumps(data, indent=indent)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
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
        return "", "", []

    # Some templates supply the opening tag in the prompt, outside decoded output.
    cleaned = raw_data.rsplit("</think>", 1)[-1].split("<think>", 1)[0].strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I)

    title = ""
    description = ""
    keywords: list[str] = []

    payload = _find_json_object(cleaned)
    if payload is not None:
        title = payload.get("title", "")
        description = payload.get("description", "")
        if not isinstance(title, str) or not isinstance(description, str) or not title.strip():
            return "", "", []
        title, description = title.strip(), description.strip()
        raw_keywords = payload.get("keywords", [])
        if isinstance(raw_keywords, str):
            keywords = re.split(r"[,;\n]+", raw_keywords)
        elif isinstance(raw_keywords, list) and all(isinstance(item, str) for item in raw_keywords):
            keywords = raw_keywords
    else:
        # Leave whitespace after an empty field for the next label's boundary.
        field_pattern = r"(?<!\S){label}:(.*?)(?=\s+(?:Title|Description|Keywords):|\Z)"

        def field(label: str, default: str = "") -> str:
            match = re.search(field_pattern.format(label=re.escape(label)), cleaned, re.I | re.S)
            return match.group(1).strip() if match else default

        title = field("Title")
        description = field("Description", "")
        keywords = re.split(r"[,;\n]+", field("Keywords", ""))

    unique_keywords: list[str] = []
    seen: set[str] = set()
    for keyword in keywords:
        normalized = keyword.strip().strip("-•").strip()
        key = normalized.casefold()
        if normalized and key not in seen:
            unique_keywords.append(normalized)
            seen.add(key)

    if not title:
        return "", "", []
    return title[:70], description[:250], unique_keywords[:50]


# --- 2.2: API rate-limit helpers -------------------------------------------------


def gemini_answer(data):
    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts") or []
    return "".join(part["text"] for part in parts if isinstance(part, dict)
                   and not part.get("thought") and isinstance(part.get("text"), str))


def parse_retry_delay(response_text: str | None = None, headers=None, default: float = 20.0,
                      maximum: float = 300.0) -> float:
    """Return how many seconds to wait after an HTTP 429 response.

    Gemini sends ``RetryInfo.retryDelay`` (for example ``"17s"``) in the JSON body;
    OpenAI and others send ``retry-after`` / ``retry-after-ms`` headers. The result is
    clamped to ``1..maximum`` and falls back to ``default`` when nothing usable exists.
    """
    delay: float | None = None
    if headers:
        lowered = {str(k).lower(): v for k, v in dict(headers).items()}
        try:
            if "retry-after-ms" in lowered:
                delay = float(lowered["retry-after-ms"]) / 1000.0
            elif "retry-after" in lowered:
                delay = float(lowered["retry-after"])
        except (TypeError, ValueError):
            delay = None
    if delay is None and response_text:
        match = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', response_text)
        if match:
            delay = float(match.group(1))
    if delay is None:
        delay = default
    return max(1.0, min(float(delay), maximum))


class RequestPacer:
    """Keep a minimum interval between API calls so a free tier is not exceeded.

    ``wait`` returns ``False`` when ``stop_event`` was set while waiting.
    """

    def __init__(self, min_interval: float, clock: Callable[[], float] | None = None):
        import time as _time

        self.min_interval = max(0.0, float(min_interval))
        self._clock = clock or _time.monotonic
        import threading
        self._lock = threading.Lock()
        self._last: float | None = None

    def wait(self, stop_event=None, sleep: Callable[[float], object] | None = None) -> bool:
        import time as _time

        with self._lock:
            if stop_event is not None and stop_event.is_set():
                return False
            if self._last is not None:
                remaining = self.min_interval - (self._clock() - self._last)
                if remaining > 0:
                    if stop_event is not None:
                        if stop_event.wait(remaining):
                            return False
                    else:
                        (sleep or _time.sleep)(remaining)
            self._last = self._clock()
            return True


# --- 2.2: stock agency CSV export -----------------------------------------------

CSV_FORMATS = {
    "adobe_stock": ["Filename", "Title", "Keywords", "Category", "Releases"],
    "shutterstock": [
        "Filename", "Description", "Keywords", "Categories",
        "Editorial", "Mature content", "illustration",
    ],
}


# Adobe Stock rejects more than 49 keywords; Shutterstock accepts 50.
CSV_KEYWORD_LIMITS = {"adobe_stock": 49, "shutterstock": 50}


def _csv_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def stock_csv_rows(records, agency: str) -> list[list[str]]:
    """Build CSV rows (header first) for one agency from metadata records.

    Each record is a mapping with ``filename``, ``title``, ``description`` and
    ``keywords`` (list of strings).
    """
    if agency not in CSV_FORMATS:
        raise ValueError(f"Unknown CSV format: {agency}")
    rows = [list(CSV_FORMATS[agency])]
    for record in records:
        filename = Path(str(record["filename"])).name
        title = _csv_text(record.get("title"))
        description = _csv_text(record.get("description")) or title
        cleaned = (_csv_text(str(k).replace(",", " ")) for k in record.get("keywords", []))
        # Keywords are ordered by importance, so the limit drops the least important ones.
        keywords = ", ".join([k for k in cleaned if k][:CSV_KEYWORD_LIMITS[agency]])
        if agency == "adobe_stock":
            rows.append([filename, title[:200], keywords, "", ""])
        else:
            rows.append([filename, description[:200], keywords, "", "no", "no", "no"])
    return rows


def write_stock_csv_files(records, output_dir: str | Path, timestamp: str) -> list[Path]:
    """Write one CSV per agency into ``output_dir``; existing files are never overwritten."""
    import csv

    records = list(records)
    if not records:
        return []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    with tempfile.TemporaryDirectory(dir=output_dir, prefix=".csv-") as work:
        staged = []
        for agency in CSV_FORMATS:
            candidate = Path(work) / f"metadata_{agency}_{timestamp}.csv"
            with candidate.open("x", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerows(stock_csv_rows(records, agency))
                handle.flush()
                os.fsync(handle.fileno())
            staged.append(candidate)
        try:
            for candidate in staged:
                target = publish_unique(candidate, output_dir / candidate.name)
                written[target] = target.stat()
        except Exception:
            for target, original in written.items():
                try:
                    current = target.lstat()
                    if (os.path.samestat(current, original)
                            and current.st_mtime_ns == original.st_mtime_ns
                            and current.st_size == original.st_size):
                        target.unlink()
                except FileNotFoundError:
                    pass
            raise
    return list(written)


def _trend_rows_from_items(items) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        phrase = item.get("phrase") or item.get("keyword")
        platform = item.get("platform") or item.get("agency") or ""
        if not isinstance(phrase, str) or not phrase.strip() or not isinstance(platform, str):
            continue
        rows.append((platform.strip(), phrase.strip()))
    return rows


def parse_trend_rows(raw_data) -> list[tuple[str, str]]:
    """Extract (platform, phrase) rows from an AI answer about market ideas.

    Accepts a JSON array of objects, an object wrapping such an array, answers
    surrounded by markdown fences or explanatory text, and even a truncated
    array (complete objects are kept). Anything that is not a usable row is
    skipped, so a malformed answer never raises.
    """
    if not isinstance(raw_data, str) or not raw_data.strip():
        return []
    text = raw_data.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)

    decoder = json.JSONDecoder()
    position = 0
    loose_objects: list[dict] = []
    for match in re.finditer(r"[\[{]", text):
        if match.start() < position:
            continue
        try:
            candidate, length = decoder.raw_decode(text[match.start():])
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        position = match.start() + length
        if isinstance(candidate, list):
            rows = _trend_rows_from_items(candidate)
            if rows:
                return rows
        elif isinstance(candidate, dict):
            nested = [
                row
                for value in candidate.values()
                if isinstance(value, list)
                for row in _trend_rows_from_items(value)
            ]
            if nested:
                return nested
            loose_objects.append(candidate)
    return _trend_rows_from_items(loose_objects)


def blend_face_restoration(original, restored, weight: float):
    """Mix a GFPGAN result with the image it was computed from.

    ``weight`` 1.0 keeps the fully restored image and 0.0 keeps the original.
    GFPGAN v1.4 (clean architecture) accepts a ``weight`` argument but ignores
    it, so the "Face Fix Strength" slider has to be applied here. Both inputs
    are uint8 images of the same shape.
    """
    import numpy as np

    weight = min(max(float(weight), 0.0), 1.0)
    if restored is None:
        return original
    if getattr(restored, "shape", None) != getattr(original, "shape", None):
        return restored
    if weight >= 0.999:
        return restored
    if weight <= 0.0:
        return original
    mixed = original.astype(np.float32) * (1.0 - weight) + restored.astype(np.float32) * weight
    return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)


def canonical_compute_engine(value: str | None) -> str:
    """Return the English compute-engine label for either interface language.

    The Czech interface stores "Automaticky" for the automatic choice, while the
    processing code only recognises "Auto". Every other engine label is the same
    in both languages.
    """
    text = (value or "").strip()
    if text.casefold() in {"auto", "automaticky"}:
        return "Auto"
    return text or "Auto"
