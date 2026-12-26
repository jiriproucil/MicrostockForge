"""A folder is the persistent unit of work in the v3 studio."""
import re
from pathlib import Path

from batch_queue import BatchQueue, clean_metadata, fingerprint
from microstock_utils import read_embedded_metadata
from version import APP_VERSION


def embedded_fields(source):
    try:
        exif, iptc, xmp = read_embedded_metadata(source)
    except (OSError, RuntimeError, ValueError):
        return {}

    def value(key, fallback, xp):
        field = xmp.get(key) or iptc.get(fallback) or exif.get(xp) or ""
        if isinstance(field, dict):
            field = field.get("x-default") or next(iter(field.values()), "")
        if isinstance(field, (tuple, list)):
            field = field[0] if field else ""
        return re.sub(r'^lang="[^"]+"\s*', "", str(field)).strip()

    title = value("Xmp.dc.title", "Iptc.Application2.ObjectName", "Exif.Image.XPTitle")
    desc = value("Xmp.dc.description", "Iptc.Application2.Caption", "Exif.Image.XPComment")
    words = (xmp.get("Xmp.dc.subject") or iptc.get("Iptc.Application2.Keywords")
             or exif.get("Exif.Image.XPKeywords") or [])
    if isinstance(words, str):
        words = re.split(r"[,;\n]", words)
    return {"title": title, "description": desc, "keywords": list(words)} if title or desc or words else {}


def open_library(folder, extensions):
    folder = Path(folder).resolve()
    files = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions),
                   key=lambda p: p.name.casefold())
    path = folder / ".microstockforge-v3" / "workspace.json"
    if path.exists():
        job = BatchQueue.load(path)
    else:
        job = BatchQueue(path, {"schema": 1, "version": APP_VERSION, "folder": str(folder),
                                "options": {"mode": "2", "folder": str(folder)},
                                "creation": "pending", "items": [], "exports": []})
    # A replaced source is a new photograph, even when the name is unchanged.
    existing = {str(p.resolve()): fingerprint(p) for p in files}
    job.data["items"] = [i for i in job.data["items"] if existing.get(i["source"]) == i["fingerprint"]]
    job.add_files(files)
    for item in job.data["items"]:
        if "inspected" in item:
            continue
        item["inspected"] = True
        if item.get("metadata") or item.get("draft"):
            continue
        fields = embedded_fields(item["source"])
        if fields:
            try:
                metadata = clean_metadata(**fields)
            except ValueError:
                item["draft"] = fields
            else:
                item.update(metadata=metadata, done=True, status="review", manual=True,
                            metadata_revision=job._next_metadata_revision(item))
    order = {str(p.resolve()): n for n, p in enumerate(files)}
    job.data["items"].sort(key=lambda i: order[i["source"]])
    job.save()
    return job


def edit_fields(job, ids, changes):
    """Save only edited fields, including incomplete drafts, across the selection."""
    with job.lock:
        originals = job.data["items"]
        updated = []
        for item in originals:
            if item["id"] not in ids:
                updated.append(item)
                continue
            fields = dict(item.get("draft") or item.get("metadata") or
                          {"title": "", "description": "", "keywords": []}, **changes)
            if isinstance(fields["keywords"], str):
                words = re.split(r"[,;\n]+", fields["keywords"])
                seen = set()
                fields["keywords"] = []
                for word in map(str.strip, words):
                    if word and word.casefold() not in seen:
                        fields["keywords"].append(word)
                        seen.add(word.casefold())
            if len(fields["title"]) > 70 or len(fields["description"]) > 250 or len(fields["keywords"]) > 50:
                raise ValueError("Maximum 70 / 250 / 50")
            row = dict(item, error="", manual=True, shared_metadata=False,
                       metadata_revision=job._next_metadata_revision(item))
            if fields["title"].strip() and fields["keywords"]:
                row.update(metadata=clean_metadata(**fields), done=True, status="review", draft=None)
            else:
                row.update(metadata=None, draft=fields, done=False, status="draft")
            updated.append(row)
        job.data["items"] = updated
        try:
            job.save()
        except Exception:
            job.data["items"] = originals
            raise
