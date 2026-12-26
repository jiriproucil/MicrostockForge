"""A folder is the persistent unit of work in the v3 studio."""
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from batch_queue import BatchQueue, clean_metadata, fingerprint
from microstock_utils import IMAGE_EXTENSIONS, library_image_files, publish_new_file, read_embedded_metadata
from version import APP_VERSION


def embedded_fields(source):
    try:
        exif, iptc, xmp = read_embedded_metadata(source)
    except (OSError, RuntimeError, ValueError):
        return {}

    def value(key, fallback, xp):
        for field in (xmp.get(key), iptc.get(fallback), exif.get(xp)):
            if isinstance(field, dict):
                field = [field.get('lang="x-default"'), field.get("x-default"), *field.values()]
            for entry in field if isinstance(field, (tuple, list)) else (field,):
                text = re.sub(r'^lang="[^"]+"\s*', "", str(entry or "")).strip()
                if text:
                    return text
        return ""

    title = value("Xmp.dc.title", "Iptc.Application2.ObjectName", "Exif.Image.XPTitle")
    desc = value("Xmp.dc.description", "Iptc.Application2.Caption", "Exif.Image.XPComment")
    words = (xmp.get("Xmp.dc.subject") or iptc.get("Iptc.Application2.Keywords")
             or exif.get("Exif.Image.XPKeywords") or [])
    if isinstance(words, str):
        words = re.split(r"[,;\n]", words)
    return {"title": title, "description": desc, "keywords": list(words)} if title or desc or words else {}


def _link_signature(path):
    try:
        return fingerprint(path)
    except (OSError, RuntimeError):
        return []


def _link_issues(job, links):
    by_target = defaultdict(list)
    for alias, target in links.items():
        by_target[target or alias].append(alias)
    issues = []
    archived_targets = set()
    for record in job.data.get("unavailable_link_items", []):
        source = Path(record["source"])
        aliases = by_target.get(source, [])
        issues.append((aliases[0] if aliases else None, source, record))
        archived_targets.add(source)
    dismissed = {(Path(orig), tuple(sig)) for orig, sig in job.data.get("dismissed_links", [])
                 if isinstance(orig, str) and isinstance(sig, list)}
    imported = ({(Path(row["link_origin"]), tuple(row["link_signature"])) for row in job.data["items"]
                 if row.get("link_origin") and "link_signature" in row} | dismissed)
    for target, aliases in by_target.items():
        if target in archived_targets:
            continue
        signature = tuple(_link_signature(target))
        if (target, signature) not in imported:
            issues.append((aliases[0], target, None))
    return issues


def discard_link_issue(job, issue):
    """Remove an archived external entry or suppress an unimported external link."""
    alias, origin, record = issue
    with job.lock:
        if issue not in job.link_issues:
            raise ValueError("Obnovte knihovnu. / Refresh the library.")
        updated = BatchQueue(job.path, job.snapshot())
        if record:
            updated.data["unavailable_link_items"].remove(record)
        if alias is not None:
            entry = [str(origin), _link_signature(origin)]
            dismissed = updated.data.setdefault("dismissed_links", [])
            if entry not in dismissed:
                dismissed.append(entry)
        updated.save()
        job.data = updated.data
        job.link_issues.remove(issue)


def import_link_copy(job, issue, replacement=None):
    """Import an explicitly chosen photo. Saved metadata or drafts become exportable local edits."""
    alias, origin, record = issue
    folder = Path(job.data["folder"]).resolve()
    with job.lock:
        if issue not in job.link_issues:
            raise ValueError("Obnovte knihovnu. / Refresh the library.")
        if replacement is None and alias is not None and alias.resolve() != origin:
            raise ValueError("Odkaz se změnil. / The link changed. Refresh the library.")
        candidate = Path(replacement) if replacement is not None else Path(origin)
        source = candidate.resolve(strict=True)
        if not source.is_file() or source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError("Vyberte soubor s obrázkem. / Choose an image file.")
        signature = fingerprint(source)
        if replacement is None and record and record["fingerprint"] != signature:
            raise ValueError("Původní obrázek se změnil. Vyberte náhradní soubor. / The original changed. Choose a replacement.")
        updated = BatchQueue(job.path, job.snapshot())
        existing_local = (
            next((i for i in updated.data["items"] if Path(i["source"]).resolve() == source
                  and not i.get("metadata") and not i.get("draft") and not i.get("link_origin")), None)
            if replacement is not None and not candidate.is_symlink() and source.parent == folder
            else None
        )
        staged = None
        target = None
        created_copy = False
        try:
            if existing_local is not None and existing_local["fingerprint"] == signature:
                target = source
                row = existing_local
            else:
                with tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as stream:
                    staged = Path(stream.name)
                shutil.copy2(source, staged)
                if fingerprint(source) != signature:
                    raise OSError("Obrázek se během kopírování změnil. / Image changed while copying.")
                index = 1
                while True:
                    name = source.name if index == 1 else f"{source.stem} ({index}){source.suffix}"
                    try:
                        publish_new_file(staged, folder / name)
                        target = folder / name
                        created_copy = True
                        break
                    except FileExistsError:
                        index += 1
                updated.add_files([target])
                row = updated.data["items"][-1]
            row.update(link_origin=str(origin), link_signature=_link_signature(origin))
            if record:
                updated.data["unavailable_link_items"].remove(record)
                if record.get("draft") or record.get("metadata"):
                    draft = record.get("draft")
                    row.update(draft=draft, metadata=None if draft else record["metadata"],
                               done=not draft, status="draft" if draft else "review", inspected=2,
                               manual=True, metadata_revision=updated._next_metadata_revision(row))
            updated.save()
        except Exception:
            if created_copy and target is not None:
                target.unlink(missing_ok=True)
            raise
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
        job.data = updated.data
        job.link_issues.remove(issue)
        return target


def open_library(folder, extensions):
    folder = Path(folder).resolve()
    links = {}
    files = library_image_files(folder, extensions, external_links=links)
    path = folder / ".microstockforge-v3" / "workspace.json"
    if path.exists():
        job = BatchQueue.load(path, recover_external_sources=True)
    else:
        job = BatchQueue(path, {"schema": 1, "version": APP_VERSION, "folder": str(folder),
                                "options": {"mode": "2", "folder": str(folder)},
                                "creation": "pending", "items": [], "exports": []})
    # A replaced source is a new photograph, even when the name is unchanged.
    originals = job.data["items"]
    stored_names = {item["source"] for item in originals}
    current = {str(p): fingerprint(p) for p in files}

    def rename_key(source, signature):
        return Path(source).name.casefold(), tuple(signature)

    missing = Counter(rename_key(item["source"], item["fingerprint"]) for item in originals
                      if item["source"] not in current)
    added = defaultdict(list)
    for source in current.keys() - stored_names:
        added[rename_key(source, current[source])].append(source)

    retained = []
    for item in originals:
        source = item["source"]
        if source not in current:
            key = rename_key(source, item["fingerprint"])
            if missing[key] == 1 and len(added[key]) == 1:
                source = added[key][0]
        if current.get(source) == item["fingerprint"]:
            item["source"] = source
            retained.append(item)
    job.data["items"] = retained
    job.add_files(files)
    for item in job.data["items"]:
        if item.get("inspected") == 2:
            continue
        previous_import = item.get("inspected")
        item["inspected"] = 2
        # Re-read empty fields and incomplete automatic imports from 3.0.0.
        # Explicit edits, including intentionally empty drafts, take precedence.
        if item.get("metadata") or item.get("manual") or (item.get("draft") and not previous_import):
            continue
        fields = embedded_fields(item["source"])
        if fields:
            try:
                metadata = clean_metadata(**fields)
            except ValueError:
                item["draft"] = fields
            else:
                item.update(metadata=metadata, draft=None, done=True, status="review", manual=True,
                            metadata_revision=job._next_metadata_revision(item))
    order = {str(p.resolve()): n for n, p in enumerate(files)}
    job.data["items"].sort(key=lambda i: order[i["source"]])
    job.link_issues = _link_issues(job, links)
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
