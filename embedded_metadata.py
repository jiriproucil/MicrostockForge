"""ExifTool CLI boundary. Keep binary metadata in the image during transfers."""
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from metadata_runtime import tool_command


def run_tool(args):
    # Windows argv uses the active code page inside Perl. ExifTool's UTF-8
    # argument file on stdin also works when the library path contains accents.
    command = [*tool_command(), "-config", "", "-charset", "filename=UTF8"]
    if os.name == "nt":
        if any("\n" in arg or "\r" in arg for arg in args):
            raise ValueError("Unexpected newline in ExifTool argument")
        command += ["-@", "-"]
        data = ("\n".join(args) + "\n").encode("utf-8")
    else:
        command += args
        data = b""
    try:
        proc = subprocess.run(command, input=data, capture_output=True, timeout=120,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("ExifTool timed out. / Čas pro zpracování metadat vypršel.") from exc
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip() or "ExifTool failed")
    return proc.stdout


_GROUPS = {"Exif.Image": "IFD0", "Exif.Photo": "ExifIFD", "Exif.Thumbnail": "IFD1",
           "Exif.GPSInfo": "GPS", "Iptc.Application2": "IPTC"}
_NAMES = {"Exif.Image.ImageLength": "ImageHeight", "Exif.Image.InterColorProfile": "ICC_Profile",
          "Exif.Photo.PixelXDimension": "ExifImageWidth", "Exif.Photo.PixelYDimension": "ExifImageHeight",
          "Xmp.tiff.ImageLength": "ImageHeight", "Xmp.exif.PixelXDimension": "ExifImageWidth",
          "Xmp.exif.PixelYDimension": "ExifImageHeight", "Iptc.Application2.Caption": "Caption-Abstract"}
_REVERSE_GROUPS = {value: key for key, value in _GROUPS.items()}


def _tag(key):
    group, name = key.rsplit(".", 1)
    if group.startswith("Xmp."):
        namespace = "XMP-" + group[4:]
        return namespace + ":" + _NAMES.get(key, name[0].upper() + name[1:])
    return _GROUPS[group] + ":" + _NAMES.get(key, name)


_REVERSE_NAMES = {_tag(key): key for key in _NAMES}


class AmbiguousIPTCError(ValueError):
    def __init__(self, raw):
        sample = next(line for line in raw.splitlines() if _ambiguous_octets(line))
        super().__init__("Zvolte kódování IPTC v editoru. / Choose the IPTC encoding in the editor.\n"
                         f"Windows-1250: {sample.decode('cp1250', 'replace')[:100]}\n"
                         f"Windows-1252: {sample.decode('cp1252', 'replace')[:100]}")


def _ambiguous_octets(raw):
    return raw.decode("cp1252", "replace") != raw.decode("cp1250", "replace")


def _iptc_octets(record):
    raw_values = []
    for tag, values in record.items():
        if not tag.startswith("IPTC:"):
            continue
        for value in (values if isinstance(values, list) else [values]):
            if isinstance(value, str) and not value.isascii():
                raw_values.append(b"".join(bytes([ord(ch)]) if 128 <= ord(ch) <= 159 else ch.encode("cp1252")
                                           for ch in value))
    return b"\n".join(raw_values)


def _legacy_iptc_charset(record, charset=None):
    if "IPTC:CodedCharacterSet" in record:
        return None
    raw = _iptc_octets(record)
    if not raw:
        return "Latin"
    try:
        raw.decode("utf-8")
        return "UTF8"
    except UnicodeDecodeError:
        pass
    if charset in {"cp1250", "cp1252"}:
        return "Latin2" if charset == "cp1250" else "Latin"
    western = raw.decode("cp1252", "replace")
    central = raw.decode("cp1250", "replace")
    if western == central or "\ufffd" in central:
        return "Latin"
    # A lone ø/ř or ò/ň is ambiguous. Look for characteristic Czech
    # spellings across all the fields before converting the whole dataset.
    lower = central.casefold()
    if "\ufffd" in western or (len(set(lower) & set("čďěňřťů")) >= 2
                              and re.search(r"pří|[řč]í|[bmpv]ě|ů[ňž]|oučk", lower)):
        return "Latin2"
    return "ambiguous"


def _read_record(path, tags, *, legacy_iptc=False, require_stock_charset=False, iptc_charset=None):
    args = ["-j", "-G1", "-n", "-a", "-struct", "-api", "StructFormat=JSONQ", *tags, str(path)]
    record, = json.loads(run_tool(args))
    encoding = _legacy_iptc_charset(record, iptc_charset)
    if encoding == "UTF8" or (encoding == "Latin2" and not legacy_iptc):
        record, = json.loads(run_tool(["-charset", "IPTC=" + encoding, *args]))
    elif encoding == "ambiguous" and require_stock_charset and not legacy_iptc:
        for field, preferred in (("ObjectName", "Title"), ("Caption-Abstract", "Description"), ("Keywords", "Subject")):
            xmp = "XMP-dc:" + preferred
            if any(value for k, value in record.items() if k == xmp or k.startswith(xmp + "-")):
                continue
            tag = "IPTC:" + field
            raw = _iptc_octets({tag: record.get(tag)})
            if _ambiguous_octets(raw):
                raise AmbiguousIPTCError(raw)
    return record


def read_embedded_metadata(image_path, *, legacy_iptc=False, require_stock_charset=False, iptc_charset=None):
    record = _read_record(Path(image_path).resolve(), ["-EXIF:all", "-IPTC:all", "-XMP:all"],
                          legacy_iptc=legacy_iptc, require_stock_charset=require_stock_charset, iptc_charset=iptc_charset)
    exif, iptc, xmp = {}, {}, {}
    for tag, value in record.items():
        group, _, name = tag.partition(":")
        if group.startswith("XMP-"):
            key = "Xmp." + group[4:] + "." + (name[:1].lower() + name[1:] if group == "XMP-dc" else name)
            key = _REVERSE_NAMES.get(tag, key)
            result = xmp
        elif group in _REVERSE_GROUPS:
            key = _REVERSE_NAMES.get(tag, _REVERSE_GROUPS[group] + "." + name)
            result = iptc if group == "IPTC" else exif
        else:
            continue
        if key.endswith((".XResolution", ".YResolution")):
            fraction = Fraction(str(value))
            value = f"{fraction.numerator}/{fraction.denominator}"
        result[key] = value
    for key in ("Xmp.dc.title", "Xmp.dc.description"):
        alternatives = {k[len(key) + 1:]: v for k, v in xmp.items() if k.startswith(key + "-")}
        if alternatives:
            xmp[key] = {"x-default": xmp.get(key, ""), **alternatives}
    return exif, iptc, xmp


def iptc_text(value):
    """Fit ObjectName or one keyword in 64 UTF-8 bytes at a character boundary."""
    return value.encode("utf-8")[:64].decode("utf-8", "ignore")


def stock_tags(title, description, keywords):
    """The nine user-facing tags written by both reviewed and AI exports."""
    return {
        "exif_data": {"Exif.Image.XPTitle": title, "Exif.Image.XPComment": description,
                      "Exif.Image.XPKeywords": ", ".join(keywords)},
        "iptc_data": {"Iptc.Application2.ObjectName": title[:64], "Iptc.Application2.Caption": description,
                      "Iptc.Application2.Keywords": keywords},
        "xmp_data": {"Xmp.dc.title": title, "Xmp.dc.description": description, "Xmp.dc.subject": keywords},
    }


def _prepare_iptc_update(staged, values, charset):
    original, = json.loads(run_tool(["-j", "-G1", "-IPTC:all", str(staged)]))
    utf8 = ["-IPTC:CodedCharacterSet=UTF8"]
    if original.get("IPTC:CodedCharacterSet") == "UTF8" or not any(k.startswith("IPTC:") for k in original):
        return utf8
    encoding = _legacy_iptc_charset(original, charset)
    if encoding == "ambiguous":
        untouched = _iptc_octets({k: v for k, v in original.items() if k not in values})
        if _ambiguous_octets(untouched):
            fields = [str(word) for k, field in values.items() if k.startswith("IPTC:")
                      for word in (field if isinstance(field, list) else [field])]
            try:
                if all(v.encode("cp1250") == v.encode("cp1252") for v in fields):
                    return ["-charset", "IPTC=Latin"]
            except UnicodeEncodeError:
                pass
            raise AmbiguousIPTCError(untouched)
        encoding = "Latin"
    # Convert the dataset before replacing stock fields, so ExifTool does
    # not append the original keywords to the incoming list.
    run_tool(["-overwrite_original", "-charset", "IPTC=" + (encoding or "Latin"),
              "-tagsFromFile", "@", "-IPTC:all", *utf8, str(staged)])
    return utf8


def write_embedded_metadata(image_path, *, exif_data=None, iptc_data=None,
                            xmp_data=None, max_jpeg_bytes=None, prepare_copy=shutil.copyfile, iptc_charset=None,
                            before_replace=None):
    """Update named fields on a private copy, then publish the complete file."""
    target = Path(image_path).resolve()
    values = {}
    verify_keywords = False
    for group in (exif_data, iptc_data, xmp_data):
        for key, value in (group or {}).items():
            tag = _tag(key)
            if tag in ("XMP-dc:Title", "XMP-dc:Description"):
                tag += "-x-default"
            if isinstance(value, dict):
                value = value["x-default"]
            if key.endswith((".XResolution", ".YResolution")):
                value = float(Fraction(str(value)))
            if key == "Iptc.Application2.ObjectName":
                value = iptc_text(value)
            if key == "Iptc.Application2.Keywords":
                words = [value] if isinstance(value, str) else list(value)
                value = [iptc_text(word) for word in words]
                verify_keywords = value != words
            values[tag] = value
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".metadata-") as work:
        staged = Path(work) / ("image" + target.suffix)
        prepare_copy(target, staged)
        if values:
            changes = Path(work) / "fields.json"
            changes.write_text(json.dumps([{"SourceFile": "*", **values}], ensure_ascii=False), encoding="utf-8")
            args = ["-overwrite_original", "-n"]
            if iptc_data:
                args += _prepare_iptc_update(staged, values, iptc_charset)
            run_tool([*args, "-json=" + str(changes), str(staged)])
        if max_jpeg_bytes and staged.stat().st_size > max_jpeg_bytes:
            staged.write_bytes(limit_jpeg_bytes(staged.read_bytes(), max_jpeg_bytes))
        if verify_keywords:
            written = _read_record(staged, ["-IPTC:CodedCharacterSet", "-IPTC:Keywords", "-XMP-dc:Subject"])
            for tag in ("IPTC:Keywords", "XMP-dc:Subject"):
                if tag in values:
                    actual = written.get(tag)
                    expected = values[tag]
                    expected = [expected] if isinstance(expected, str) else list(expected)
                    if (actual if isinstance(actual, list) else [actual]) != expected:
                        raise ValueError(f"{tag} · Chyba ověření klíčových slov. / Keyword verification failed.")
        if before_replace is not None:
            before_replace(target, staged)
        os.replace(staged, target)


def transfer_metadata(source, target, size):
    """Copy camera data directly, including opaque maker notes and XMP namespaces."""
    exif, iptc, xmp = read_embedded_metadata(source)
    if not (exif or iptc or xmp):
        return
    clean_exif, clean_xmp = sanitize_converted_metadata(exif, xmp, size)
    # Copy whole IPTC and XMP packets. Copy EXIF by tag so a RAW/TIFF's
    # image layout, thumbnail and input colour profile cannot replace JPEG's.
    args = ["-overwrite_original", "-tagsFromFile", str(Path(source).resolve()),
            "-EXIF:all", "-MakerNotes", "-IPTC", "-XMP",
            "--IFD1:all", "--SubIFD*:all", "--ICC_Profile"]
    for field in sorted(_NON_JPEG_TIFF_TAGS):
        args.append("--IFD0:" + _NAMES.get("Exif.Image." + field, field))
    dest = str(Path(target).resolve())
    run_tool([*args, dest])
    # ExifTool applies block copies after individual assignments. Normalize
    # the freshly copied packets in a second pass.
    args = ["-overwrite_original"]
    for key in xmp.keys() - (clean_xmp or {}).keys():
        args.append("-" + _tag(key) + "=")
    for values, group, fields in (
        (clean_exif, "Exif.Image", ("Orientation", "ImageWidth", "ImageLength", *JPEG_RESOLUTION)),
        (clean_exif, "Exif.Photo", ("PixelXDimension", "PixelYDimension")),
        (clean_xmp, "Xmp.tiff", ("Orientation", "ImageWidth", "ImageLength", *JPEG_RESOLUTION)),
        (clean_xmp, "Xmp.exif", ("PixelXDimension", "PixelYDimension")),
    ):
        for field in fields:
            key = group + "." + field
            if values and key in values:
                value = values[key]
                if field in ("XResolution", "YResolution"):
                    value = str(float(Fraction(value)))
                args.append("-" + _tag(key) + "#=" + str(value))
    if len(args) > 1:
        run_tool([*args, dest])


def has_heif_transform(path):
    # Family 3 distinguishes the primary item from thumbnails and gain maps.
    record, = json.loads(run_tool(["-j", "-a", "-G3", "-n", "-QuickTime:Rotation",
                                   "-QuickTime:Mirroring", str(Path(path).resolve())]))
    return any(key in record for key in ("Main:Rotation", "Main:Mirroring"))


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


def limit_jpeg_bytes(payload, limit):
    """Fit a JPEG, including its metadata, before publishing it atomically."""
    if not limit or len(payload) <= limit:
        return payload
    from io import BytesIO
    from PIL import Image
    with tempfile.TemporaryDirectory() as work, Image.open(BytesIO(payload)) as pixels:
        source = Path(work) / "original.jpg"
        candidate = Path(work) / "compressed.jpg"
        source.write_bytes(payload)
        resolution = ["-IFD0:" + key + "#=" + value.split("/")[0] for key, value in JPEG_RESOLUTION.items()]
        xmp = read_embedded_metadata(source)[2]
        resolution += ["-XMP-tiff:" + key + "#=" + value.split("/")[0]
                       for key, value in JPEG_RESOLUTION.items() if "Xmp.tiff." + key in xmp]
        overhead = 0
        for subsampling, qualities in ((0, range(99, 79, -1)), (2, range(95, 79, -1))):
            for quality in qualities:
                pixels.save(candidate, "JPEG", quality=quality, subsampling=subsampling, dpi=(300, 300))
                length = candidate.stat().st_size
                if length + overhead > limit:
                    continue
                run_tool(["-overwrite_original", "-tagsFromFile", str(source), "-all:all",
                          "-EXIF", "-XMP", "-Photoshop", "-ICC_Profile", "--JFIF:all",
                          str(candidate)])
                run_tool(["-overwrite_original", *resolution, str(candidate)])
                final_size = candidate.stat().st_size
                if final_size <= limit:
                    return candidate.read_bytes()
                overhead = max(0, final_size - length)
    raise ImageLimitError("JPEG exceeds the size limit at quality 80. Reduce the scale or disable the size limit. / "
                          "JPG překračuje limit i při kvalitě 80. Zmenšete zvětšení nebo vypněte limit velikosti.")
