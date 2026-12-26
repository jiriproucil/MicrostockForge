"""Small, dependency-free helpers used by MicrostockForge."""

from __future__ import annotations

import errno
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Callable

RAW_EXTENSIONS = {
    ".cr2", ".nef", ".arw", ".dng", ".orf", ".rw2", ".pef", ".raf", ".crw",
    ".erf", ".kdc", ".mrw", ".sr2", ".srf",
}


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp",
    ".heic", ".heif",
} | RAW_EXTENSIONS


def library_image_files(folder, extensions=IMAGE_EXTENSIONS, *, external_links=None):
    folder = Path(folder).resolve()
    sources = {}
    for entry in folder.iterdir():
        if entry.suffix.lower() not in extensions:
            continue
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
        if source.is_file():
            sources[str(source)] = source
    return sorted(sources.values(), key=lambda p: p.name.casefold())


def interruptible_request(stop_event, request, *args, **kwargs):
    """Let the caller stop waiting for a submitted HTTP request."""
    if stop_event is None:
        return request(*args, **kwargs)
    import threading
    from concurrent.futures import Future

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
        if stop_event.wait(0.15):
            raise InterruptedError("Stopped")
    if stop_event.is_set():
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


def safe_output_path(source_path: str | Path) -> Path:
    """Return a non-existing JPG output path without touching the source file."""
    source = Path(source_path)
    output_dir = source.parent / "JPG-v3"
    output_dir.mkdir(exist_ok=True)

    safe_stem = re.sub(r"[^a-zA-Z0-9._-]", "_", source.stem).strip("_") or "image"
    candidate = output_dir / f"{safe_stem}.jpg"
    if not os.path.lexists(candidate):
        return candidate

    source_type = source.suffix.lower().lstrip(".") or "image"
    candidate = output_dir / f"{safe_stem}__{source_type}.jpg"
    counter = 2
    while os.path.lexists(candidate):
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


def upright_image(image):
    """Respect decoder rotation, including HEIF files carrying only EXIF orientation."""
    from PIL import ImageOps

    if image.format == "HEIF" and image.info.get("original_orientation"):
        # libheif applies container transforms. pillow-heif clears EXIF even
        # when the file has no container rotation or mirror.
        heif = getattr(image, "_heif_file", None)
        if heif is not None:
            frame = getattr(heif[image.tell()], "_c_image", None)
            transforms = getattr(frame, "transformations", None)
            if transforms is not None and not any(t[0] in ("irot", "imir") for t in transforms):
                image.getexif()[274] = image.info["original_orientation"]
    return ImageOps.exif_transpose(image)


def metadata_preview(path, size=1024):
    from PIL import Image

    with Image.open(path) as source:
        source.draft("RGB", (size, size))
        image = upright_image(source)
        image.thumbnail((size, size))
        return profiled_rgb(image, to_srgb=True)


def profiled_rgb(image, *, to_srgb=False):
    """Return RGB pixels with a matching ICC profile for JPEG encoding."""
    from io import BytesIO
    from PIL import ImageCms

    profile = image.info.get("icc_profile")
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


class ImageLimitError(ValueError):
    retryable = False


JPEG_RESOLUTION = {"XResolution": "300/1", "YResolution": "300/1", "ResolutionUnit": "2"}

_NON_JPEG_TIFF_TAGS = {
    "BitsPerSample", "Compression", "PhotometricInterpretation", "SamplesPerPixel",
    "PlanarConfiguration", "StripOffsets", "RowsPerStrip", "StripByteCounts",
    "TileWidth", "TileLength", "TileOffsets", "TileByteCounts", "Predictor",
    "SampleFormat", "ExtraSamples", "FillOrder", "SubIFDs", "ColorMap",
    "TransferFunction", "InterColorProfile", "XMLPacket", "JPEGProc", "JPEGInterchangeFormat",
    "JPEGInterchangeFormatLength", "YCbCrCoefficients", "YCbCrSubSampling",
    "DNGVersion", "DNGBackwardVersion", "CFARepeatPatternDim", "CFAPattern",
    "LinearizationTable", "BlackLevelRepeatDim", "BlackLevel", "WhiteLevel",
    "DefaultScale", "DefaultCropOrigin", "DefaultCropSize", "ColorMatrix1",
    "ColorMatrix2", "CameraCalibration1", "CameraCalibration2", "AnalogBalance",
    "AsShotNeutral", "AsShotWhiteXY", "OpcodeList1", "OpcodeList2", "OpcodeList3",
    "RawDataUniqueID", "OriginalRawFileData", "MaskedAreas",
}


def sanitize_converted_metadata(
    exif_data: dict | None,
    xmp_data: dict | None,
    size: tuple[int, int],
) -> tuple[dict | None, dict | None]:
    """Strip stale container/thumbnail tags and update geometry & 300 DPI for a new JPEG."""
    width, height = size
    cleaned_exif = None
    if exif_data:
        cleaned_exif = {
            k: v for k, v in exif_data.items()
            if not k.startswith(("Exif.Thumbnail.", "Exif.SubImage", "Exif.SubThumb"))
            and not (k.startswith("Exif.Image.") and k[len("Exif.Image."):] in _NON_JPEG_TIFF_TAGS)
        }
        for key, value in (("Orientation", 1), ("ImageWidth", width), ("ImageLength", height),
                           *JPEG_RESOLUTION.items()):
            if "Exif.Image." + key in cleaned_exif:
                cleaned_exif["Exif.Image." + key] = str(value)
        for key, value in (("PixelXDimension", width), ("PixelYDimension", height)):
            if "Exif.Photo." + key in cleaned_exif:
                cleaned_exif["Exif.Photo." + key] = str(value)

    cleaned_xmp = None
    if xmp_data:
        cleaned_xmp = {
            k: v for k, v in xmp_data.items()
            if not (k.startswith("Xmp.tiff.") and k[len("Xmp.tiff."):] in _NON_JPEG_TIFF_TAGS)
        }
        for key, value in (("Orientation", 1), ("ImageWidth", width), ("ImageLength", height),
                           *JPEG_RESOLUTION.items()):
            if "Xmp.tiff." + key in cleaned_xmp:
                cleaned_xmp["Xmp.tiff." + key] = str(value)
        for key, value in (("PixelXDimension", width), ("PixelYDimension", height)):
            if "Xmp.exif." + key in cleaned_xmp:
                cleaned_xmp["Xmp.exif." + key] = str(value)

    return cleaned_exif or None, cleaned_xmp or None


def save_stock_jpeg(image, destination, *, icc_profile=None):
    from PIL import Image

    exif = Image.Exif()
    exif[282], exif[283], exif[296] = 300, 300, 2
    image.save(destination, "JPEG", quality=100, subsampling=0, dpi=(300, 300),
               exif=exif, icc_profile=icc_profile or image.info.get("icc_profile"))


def limit_jpeg_bytes(payload, limit):
    """Fit a JPEG, including its metadata, before publishing it atomically."""
    if not limit or len(payload) <= limit:
        return payload
    from io import BytesIO
    from PIL import Image
    import pyexiv2

    overhead = 0
    with Image.open(BytesIO(payload)) as pixels, pyexiv2.ImageData(payload) as metadata:
        xmp = metadata.read_xmp()
        resolution_xmp = {"Xmp.tiff." + key: value for key, value in JPEG_RESOLUTION.items()
                          if "Xmp.tiff." + key in xmp}
        for subsampling, qualities in ((0, range(99, 79, -1)), (2, range(95, 79, -1))):
            for quality in qualities:
                encoded = BytesIO()
                pixels.save(encoded, "JPEG", quality=quality, subsampling=subsampling,
                            dpi=(300, 300), icc_profile=pixels.info.get("icc_profile"))
                if encoded.tell() + overhead > limit:
                    continue
                with pyexiv2.ImageData(encoded.getvalue()) as candidate:
                    metadata.copy_to_another_image(candidate, icc=False)
                    candidate.modify_exif({"Exif.Image." + key: value for key, value in JPEG_RESOLUTION.items()})
                    if resolution_xmp:
                        candidate.modify_xmp(resolution_xmp)
                    result = candidate.get_bytes()
                if len(result) <= limit:
                    return result
                overhead = max(0, len(result) - encoded.tell())
    raise ImageLimitError("JPEG exceeds the size limit at quality 80. Reduce the scale or disable the size limit. / "
                          "JPG překračuje limit i při kvalitě 80. Zmenšete zvětšení nebo vypněte limit velikosti.")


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
    max_jpeg_bytes: int | None = None,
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

    updated_payload = limit_jpeg_bytes(updated_payload, max_jpeg_bytes)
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
        return "Untitled", "", []

    # Some templates supply the opening tag in the prompt, outside decoded output.
    cleaned = raw_data.rsplit("</think>", 1)[-1].split("<think>", 1)[0].strip()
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
    written: list[Path] = []
    for agency in CSV_FORMATS:
        target = output_dir / f"metadata_{agency}_{timestamp}.csv"
        counter = 2
        while target.exists():
            target = output_dir / f"metadata_{agency}_{timestamp}_{counter}.csv"
            counter += 1
        with open(target, "w", newline="", encoding="utf-8") as handle:
            csv.writer(handle, quoting=csv.QUOTE_MINIMAL).writerows(stock_csv_rows(records, agency))
        written.append(target)
    return written


def _trend_rows_from_items(items) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        phrase = str(item.get("phrase") or item.get("keyword") or "").strip()
        if not phrase:
            continue
        platform = str(item.get("platform") or item.get("agency") or "").strip()
        rows.append((platform, phrase))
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
