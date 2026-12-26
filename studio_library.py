"""A folder is the persistent unit of work in the v3 studio."""
import re
import shutil
import tempfile
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from batch_queue import BatchQueue, clean_keywords, clean_metadata, fingerprint, same_source, source_signature
from embedded_metadata import AmbiguousIPTCError
from microstock_utils import IMAGE_EXTENSIONS, library_image_files, publish_new_file, read_embedded_metadata
from version import APP_VERSION


INSPECTION_VERSION = 4


def embedded_fields(source, *, legacy_iptc=False, iptc_charset=None):
    exif, iptc, xmp = read_embedded_metadata(source, legacy_iptc=legacy_iptc, require_stock_charset=True,
                                             iptc_charset=iptc_charset)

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
        if not path.is_file():
            return []
        signature = source_signature(path)
        return [*signature["fingerprint"], signature["source_sha256"]]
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
    known = defaultdict(list)
    for origin, saved in job.data.get("dismissed_links", []):
        if isinstance(origin, str) and isinstance(saved, list):
            known[Path(origin)].append((saved, None))
    for row in job.data["items"]:
        if row.get("link_origin") and isinstance(row.get("link_signature"), list):
            known[Path(row["link_origin"])].append((row["link_signature"], row.get("source_sha256")))
    for target, aliases in by_target.items():
        if target in archived_targets:
            continue
        # Do not open an external file until the user has imported or dismissed it.
        signature = _link_signature(target) if target in known else []
        for saved, local_hash in known[target]:
            if len(saved) == 2 and signature[:2] == saved:
                # Upgrade legacy size/time records. Imported copies also give us
                # independent evidence of the original bytes at the first scan.
                saved.append(local_hash or signature[2])
            if saved == signature or (len(saved) == len(signature) == 3 and saved[2] == signature[2]):
                break
        else:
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
        signature = source_signature(source)
        if replacement is None and record and not same_source(record, signature):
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
            if existing_local is not None and same_source(existing_local, signature):
                target = source
                row = existing_local
            else:
                with tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as stream:
                    staged = Path(stream.name)
                shutil.copy2(source, staged)
                if fingerprint(source) != signature["fingerprint"] or not same_source(signature, source_signature(staged)):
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
            origin_signature = ([*signature["fingerprint"], signature["source_sha256"]]
                                if source == origin else _link_signature(origin))
            row.update(link_origin=str(origin), link_signature=origin_signature)
            if record:
                updated.data["unavailable_link_items"].remove(record)
                if record.get("draft") or record.get("metadata"):
                    draft = record.get("draft")
                    row.update(draft=draft, metadata=None if draft else record["metadata"],
                               done=not draft, status="draft" if draft else "review", inspected=INSPECTION_VERSION,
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


def _inspect_fields(job, item):
    previous_import = item.get("inspected")
    saved = item.get("draft") or item.get("metadata")
    if previous_import == 2 and saved:
        # 3.0.3 marked embedded text as manual too. Correct it only when
        # the entire saved record matches that version's original import.
        if str(saved).isascii() or embedded_fields(item["source"], legacy_iptc=True) != saved:
            return
    elif item.get("metadata") or item.get("manual") or (item.get("draft") and not previous_import):
        return
    fields = embedded_fields(item["source"], iptc_charset=item.get("iptc_charset"))
    if not fields or (previous_import == 2 and fields == saved):
        return
    try:
        metadata = clean_metadata(**fields)
    except ValueError:
        item.update(draft=fields, metadata=None, done=False, status="draft")
    else:
        item.update(metadata=metadata, draft=None, done=True, status="review", manual=True,
                    metadata_revision=job._next_metadata_revision(item))


def workspace_path(folder):
    """Resolve the selected library, keeping its state and lock inside that folder."""
    if not folder:
        raise ValueError("Vyberte složku fotografií. / Expected a photo folder.")
    folder = Path(folder).resolve(strict=True)
    if not folder.is_dir():
        raise ValueError("Vyberte složku fotografií. / Expected a photo folder.")
    workspace = folder / ".microstockforge-v3"
    path = workspace / "workspace.json"
    lock = path.with_suffix(".lock")
    for candidate in (workspace, lock, path):
        if candidate.is_symlink() or candidate.resolve() != candidate:
            raise ValueError(f"Přesměrovaná cesta knihovny / Redirected workspace path: {candidate.name}")
    if lock.exists() and lock.stat().st_nlink > 1:
        raise ValueError("Neplatný zámek knihovny. / Invalid workspace lock.")
    return path


def open_library(folder, extensions, *, iptc_choice=None, persist=True):
    """Scan and reconcile the folder. New IDs are provisional until saved."""
    path = workspace_path(folder)
    folder = path.parent.parent
    links = {}
    scan_errors = []
    files = library_image_files(folder, extensions, external_links=links, scan_errors=scan_errors)
    if path.exists():
        job = BatchQueue.load(path, recover_external_sources=True)
    else:
        job = BatchQueue(path, {"schema": 1, "version": APP_VERSION, "folder": str(folder),
                                "options": {"mode": "2", "folder": str(folder)},
                                "creation": "pending", "items": [], "exports": []})
    # A replaced source is a new photograph, even when the name is unchanged.
    originals = job.data["items"]
    current = {}
    job.scan_errors = scan_errors
    for photo in files:
        try:
            current[str(photo)] = source_signature(photo)
        except OSError as exc:
            # Keep previous revisions in inactive_items until we can verify
            # the bytes. A locked photo must not block other files or inherit edits.
            job.scan_errors.append((photo.name, str(exc)))
    # Match exact names and content first. An archived revision may use the
    # previous casing while a different photo already used the new spelling.
    matched = {}
    missing = defaultdict(list)
    for item in originals:
        source = item["source"]
        if source not in current:
            missing[source.casefold()].append(item)
        elif source not in matched and same_source(item, current[source]):
            matched[source] = item
    unmatched = defaultdict(list)
    for source in current.keys() - matched.keys():
        unmatched[source.casefold()].append(source)
    for key, names in unmatched.items():
        if len(names) == 1 and key in missing:
            source, = names
            candidates = [row for row in missing[key] if same_source(row, current[source])]
            if len(candidates) == 1:
                matched[source] = candidates[0]
    for source, item in matched.items():
        item.update(source=source, **current[source])
        if item.pop("source_error", None) == item.get("error"):
            item["error"] = ""
    retained_ids = {row["id"] for row in matched.values()}
    job.data["items"] = list(matched.values())
    job.data["inactive_items"] = [row for row in originals if row["id"] not in retained_ids]
    job.add_files(current, signatures=current)
    if iptc_choice is not None:
        ident, charset = iptc_choice
        if charset not in {"cp1250", "cp1252"}:
            raise ValueError("Invalid IPTC charset")
        selected = next((row for row in job.data["items"] if row["id"] == ident), None)
        if selected is None:
            raise ValueError("Fotografie se změnila. Obnovte knihovnu. / Photo changed. Refresh the library.")
        selected.update(iptc_charset=charset, ambiguous_iptc=False, error="")
    for item in job.data["items"]:
        # Version 3 cached read failures as empty scans. Recheck empty rows
        # once, but never refresh those that already have a saved text.
        if item.get("inspected") == INSPECTION_VERSION or (
                item.get("inspected") == 3 and (item.get("metadata") or item.get("draft"))):
            continue
        if item.pop("inspection_error", None) == item.get("error"):
            item["error"] = ""
        try:
            _inspect_fields(job, item)
        except AmbiguousIPTCError as exc:
            item.update(ambiguous_iptc=True, error=str(exc))
        except (OSError, RuntimeError, ValueError, ZeroDivisionError) as exc:
            item.update(inspection_error=str(exc), error=str(exc))
            job.scan_errors.append((Path(item["source"]).name, str(exc)))
        else:
            if item.pop("ambiguous_iptc", False):
                item["error"] = ""
            item["inspected"] = INSPECTION_VERSION
    order = {source: n for n, source in enumerate(current)}
    job.data["items"].sort(key=lambda i: order[i["source"]])
    job.link_issues = _link_issues(job, links)
    if persist:
        job.save()
    return job


def edit_fields(job, ids, changes):
    """Save only edited fields, including incomplete drafts, across the selection."""
    edit_many(job, {ident: changes for ident in ids})


def edit_many(job, changes_by_id, *, persist=True):
    """Validate all partial edits together and return edited rows in library order.

    With persist=False the result is a detached preview. Otherwise save once.
    """
    with job.lock:
        originals = job.data["items"]
        if changes_by_id.keys() - {row["id"] for row in originals}:
            raise ValueError("Fotografie už není v knihovně. / Photo no longer in the library.")
        updated = []
        edited = []
        for item in originals:
            if item["id"] not in changes_by_id:
                updated.append(item)
                continue
            changes = changes_by_id[item["id"]]
            if not isinstance(changes, dict) or changes.keys() - {"title", "description", "keywords"}:
                raise ValueError("Neplatná pole metadat. / Invalid metadata fields.")
            words = changes.get("keywords", [])
            if (not all(isinstance(changes.get(key, ""), str) for key in ("title", "description"))
                    or not isinstance(words, (str, list, tuple))
                    or (not isinstance(words, str) and any(not isinstance(word, str) for word in words))):
                raise ValueError("Neplatné hodnoty metadat. / Invalid metadata values.")
            if item.get("ambiguous_iptc"):
                raise ValueError(f"{Path(item['source']).name} · Nejdřív zvolte kódování IPTC. / "
                                 "Choose the IPTC encoding first.")
            fields = dict(item.get("draft") or item.get("metadata") or
                          {"title": "", "description": "", "keywords": []}, **changes)
            if "keywords" in changes:
                fields["keywords"] = clean_keywords(fields["keywords"])
            if len(fields["title"]) > 70 or len(fields["description"]) > 250 or len(fields["keywords"]) > 50:
                raise ValueError("Maximum 70 / 250 / 50")
            row = dict(item, error="", manual=True, shared_metadata=False, ambiguous_iptc=False,
                       inspected=INSPECTION_VERSION,
                       metadata_revision=job._next_metadata_revision(item))
            row.pop("inspection_error", None)
            if fields["title"].strip() and fields["keywords"]:
                row.update(metadata=clean_metadata(**fields), done=True, status="review", draft=None)
            else:
                row.update(metadata=None, draft=fields, done=False, status="draft")
            updated.append(row)
            edited.append(row)
        if not persist:
            return deepcopy(edited)
        job.data["items"] = updated
        try:
            job.save()
        except Exception:
            job.data["items"] = originals
            raise
        return edited
