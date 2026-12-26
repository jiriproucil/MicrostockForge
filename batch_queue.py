"""Durable batch state and reviewable metadata, independent of the GUI and AI."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import re
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from embedded_metadata import AmbiguousIPTCError, stock_tags
from version import APP_VERSION
from pathlib import Path

from microstock_utils import (RAW_EXTENSIONS, publish_new_file, safe_output_path, write_rgb_jpeg_copy,
                              write_embedded_metadata, write_json_atomic, write_stock_csv_files)


def fingerprint(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def source_signature(path, *, copy_to=None):
    path = Path(path)
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream, (copy_to.open("xb") if copy_to else nullcontext()) as snapshot:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            if snapshot is not None:
                snapshot.write(block)
    after = path.stat()
    if not os.path.samestat(stat, after) or (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise OSError(f"File changed while reading / Soubor se během čtení změnil: {path.name}")
    # Keep the original two-number field readable by earlier v3 releases.
    return {"fingerprint": [stat.st_size, stat.st_mtime_ns], "source_sha256": digest.hexdigest()}


def same_source(saved, current):
    if saved.get("source_sha256") and current.get("source_sha256"):
        return saved["source_sha256"] == current["source_sha256"]
    # Libraries created before content hashes only recorded the size and time.
    return saved["fingerprint"] == current["fingerprint"]


class ImageChangedError(ValueError):
    retryable = False


def _output_directory(folder):
    directory = Path(folder).resolve() / "JPG-v3"
    if directory.resolve() != directory:
        raise ImageChangedError("JPG-v3 is redirected. / Složka JPG-v3 je přesměrována.")
    return directory


def _safe_output(path, folder):
    path = Path(path)
    try:
        return (path.parent == folder / "JPG-v3" and path.suffix.lower() in {".jpg", ".jpeg"}
                and path.resolve() == path)
    except (OSError, RuntimeError):
        return False


def _clear_output_error(row):
    if row.pop("output_error", None) == row.get("error"):
        row["error"] = ""


def _detach_output(row, *, clear_preparation=False):
    """Keep the text and remember if a missing upscale needs an explicit rebuild."""
    row.update(output=None, output_sha256=None)
    row.pop("pending_output_sha256", None)
    _clear_output_error(row)
    if clear_preparation or not row.get("preparation"):
        row.update(target=None, preparation=None, preparation_sha256=None,
                   preparation_kind=None, preparation_profile=None)
    if row.get("metadata") and not row.get("draft"):
        row.update(done=True, status="review")
    else:
        row.update(done=False, status="draft" if row.get("draft") else "pending")


def _reconcile_output(row):
    """Recognize either side of an interrupted metadata write, or baseline legacy JPEGs."""
    try:
        digest = source_signature(row["output"])["source_sha256"]
    except FileNotFoundError:
        _detach_output(row)
    except OSError as exc:
        row["error"] = row["output_error"] = str(exc)
    else:
        _clear_output_error(row)
        pending = row.pop("pending_output_sha256", None)
        if not row.get("output_sha256") or digest in (pending, row["output_sha256"]):
            row["output_sha256"] = digest
        else:
            _detach_output(row)
            row["error"] = "JPEG changed outside the app. / JPEG se změnil mimo aplikaci."


def _profile_key(profile):
    # The old five-field online profile included two irrelevant offline controls.
    if isinstance(profile, (list, tuple)) and len(profile) == 5 and profile[0] == "Online":
        return profile[0], profile[1], profile[4]
    return profile


def output_issue(item):
    if item.get("output_error"):
        return "output_read_failed"
    if item.get("output_kind") == "upscaled" and not item.get("output"):
        return "missing_upscale"
    return None


def export_skip_reason(item):
    """Explain why a library row cannot be exported yet."""
    if item.get("ambiguous_iptc"):
        return item.get("error") or "Zvolte kódování IPTC v editoru. / Choose the IPTC encoding in the editor."
    if not item.get("metadata"):
        return item.get("error") or "A title and keywords are required. / Chybí název nebo klíčová slova."
    if not (item["done"] or item.get("shared_metadata")):
        return item.get("error") or "Processing is incomplete. / Zpracování není dokončeno."
    return None


def clean_keywords(keywords):
    """Keep the first spelling and the original order, including for drafts."""
    if isinstance(keywords, str):
        keywords = re.split(r"[,;\n]+", keywords)
    result, seen = [], set()
    for word in keywords:
        word = str(word).strip()
        if word and word.casefold() not in seen:
            result.append(word)
            seen.add(word.casefold())
    return result


def clean_metadata(title, description, keywords):
    title, description = str(title).strip(), str(description).strip()
    if not title or len(title) > 70:
        raise ValueError("Title must contain 1–70 characters. / Název musí mít 1–70 znaků.")
    if len(description) > 250:
        raise ValueError("Description: maximum 250 characters. / Popis: nejvýše 250 znaků.")
    result = clean_keywords(keywords)
    if not 1 <= len(result) <= 50:
        raise ValueError("Use 1–50 distinct keywords. / Použijte 1–50 různých klíčových slov.")
    return {"title": title, "description": description, "keywords": result}


class BatchQueue:
    def __init__(self, path, data):
        self.path, self.data = Path(path), data
        self.export_errors = []  # (image name, error) for rows skipped by the last export
        self.exported_count = 0  # rows published in both agency CSVs by the last export
        self.lock = threading.RLock()

    @classmethod
    def create(cls, folder, options, files, inherit=None):
        folder = Path(folder).resolve()
        identifier = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
        path = folder / ".microstockforge-v3" / (identifier + ".json")
        safe_options = {k: v for k, v in options.items()
                        if not k.startswith("_") and "key" not in k.lower() and "token" not in k.lower()}
        safe_options["folder"] = str(folder)
        job = cls(path, {"schema": 1, "version": APP_VERSION, "folder": str(folder),
                         "options": safe_options, "creation": "pending", "items": [], "exports": []})
        job.add_files(files)
        if inherit is not None:
            job.inherit_manual(inherit)
        job.save()
        return job

    def inherit_manual(self, previous):
        """Carry over metadata the user wrote or corrected by hand.

        A new batch regenerates AI metadata, but it must never replace the user's
        own text. Rows are matched by an unchanged source file.
        """
        with self.lock, previous.lock:
            edited = {item["source"]: item for item in previous.data["items"]
                      if item.get("manual") and item.get("metadata")}
            for item in self.data["items"]:
                old = edited.get(item["source"])
                if old is None or not same_source(old, item):
                    continue
                output = old.get("output") if old.get("output") and Path(old["output"]).is_file() else None
                needs_upscale = (self.data["options"].get("mode") == "3"
                                 and self.data["options"].get("complete_upscale_enabled"))
                if needs_upscale:
                    output = None  # A new upscale run must use its own settings.
                item.update(metadata=copy.deepcopy(old["metadata"]), manual=True, done=not needs_upscale,
                            metadata_revision=old["metadata_revision"],
                            output_sha256=old.get("output_sha256") if output else None,
                            output_kind=old.get("output_kind") if output else None,
                            status="pending" if needs_upscale else "review", error="", output=output, target=output)

    @classmethod
    def load(cls, path, *, recover_external_sources=False):
        path = Path(path)
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
            saved_ns = os.fstat(stream.fileno()).st_mtime_ns
        if not isinstance(data, dict) or data.get("schema") != 1 or not isinstance(data.get("items"), list):
            raise ValueError("Unsupported batch file. / Nepodporovaný soubor dávky.")
        folder = Path(data["folder"]).resolve()
        if not isinstance(data.get("options"), dict):
            raise ValueError("Invalid batch settings.")
        inactive_ids = set()
        if recover_external_sources:
            # Reconcile inactive photos against the directory again. Validate
            # their paths and handle a moved folder just like the visible rows.
            inactive = data.pop("inactive_items", [])
            inactive_ids = {row["id"] for row in inactive}
            data["items"].extend(inactive)
        # The batch file lives in <folder>/.microstockforge. When the folder was moved
        # or renamed, follow it instead of pointing at the old location.
        location = Path(path).resolve().parent
        if location.name == ".microstockforge-v3" and location.parent != folder:
            actual = location.parent
            for item in data["items"]:
                if recover_external_sources and Path(item["source"]).parent != folder:
                    # Keep a legacy external target external when a library moves.
                    continue
                item["source"] = str(actual / Path(item["source"]).name)
                for field in ("output", "target"):
                    if item.get(field):
                        item[field] = str(actual / "JPG-v3" / Path(item[field]).name)
            data["folder"] = data["options"]["folder"] = str(actual)
            folder = actual
        if recover_external_sources:
            # Older libraries stored the resolved target of external symlinks.
            # Keep these records for recovery without treating them as local photos.
            local = []
            for item in data["items"]:
                if Path(item["source"]).resolve().parent == folder:
                    local.append(item)
                else:
                    data.setdefault("unavailable_link_items", []).append(item)
            data["items"] = local
        ids = set()
        claims = {}
        for item in data["items"]:
            source = Path(item["source"]).resolve()
            if source.parent != folder or item["id"] in ids:
                raise ValueError("Invalid batch source or duplicate ID.")
            ids.add(item["id"])
            if item.get("metadata") and not item.get("metadata_revision"):
                # Old jobs only dated the whole batch. Prefer hand edits among
                # those jobs; later explicit edits/generations have rank 2.
                item["metadata_revision"] = [int(bool(item.get("manual"))), saved_ns, path.name]
            if item.get("preparation") and not re.fullmatch("[0-9a-f]{32}", item["preparation"]):
                raise ValueError("Invalid batch preparation ID.")
            if any(item.get(k) and not _safe_output(item[k], folder) for k in ("output", "target")):
                if path.name != "workspace.json":
                    raise ValueError("Batch output must be in its JPG folder.")
                _detach_output(item, clear_preparation=True)
                item["error"] = "Unsafe JPEG path detached. / Neplatná cesta k JPEG byla odpojena."
            elif path.name == "workspace.json" and item.get("output") and not Path(item["output"]).is_file():
                _detach_output(item)
            path_claim = item.get("output") or item.get("target")
            if path_claim:
                claims.setdefault(Path(path_claim).resolve(), []).append(item)
        # Older batches could checkpoint the same name for several sources. A
        # single confirmed output has an owner. Multiple confirmed outputs are
        # ambiguous and must be rebuilt from their respective sources.
        for rows in claims.values():
            if len(rows) < 2:
                continue
            # A missing original's deleted JPG name may have been reused by a
            # visible photo. Its archived claim must not invalidate that export.
            for row in rows:
                if row["id"] in inactive_ids:
                    row.update(output=None, target=None, preparation=None, output_kind=None, upscale_profile=None)
                    if row.get("metadata"):
                        row.update(shared_metadata=True, done=True, status="review")
            rows = [row for row in rows if row["id"] not in inactive_ids]
            if len(rows) < 2:
                continue
            confirmed = [row for row in rows if row.get("output")]
            for row in rows:
                if len(confirmed) == 1 and row is confirmed[0]:
                    continue
                if path.name == "workspace.json":
                    _detach_output(row, clear_preparation=True)
                    continue
                row.update(output=None, target=None, done=False, status="pending", error="")
                if not row.get("manual"):
                    row["metadata"] = None
        if path.name == "workspace.json":
            for row in data["items"]:
                # Check existing outputs during library scans. Routine queue
                # loads check just the selected photos later in states/export.
                if row.get("output") and (recover_external_sources or row.get("pending_output_sha256")
                                          or not row.get("output_sha256")):
                    _reconcile_output(row)
                # 3.0.3 could mark the previous successful upscale unfinished
                # while attempting another profile. Both export inputs still exist.
                if (not row["done"] and row.get("metadata") and not row.get("draft")
                        and row.get("output_kind") == "upscaled" and row.get("upscale_profile")
                        and row.get("output") and Path(row["output"]).is_file()):
                    row.update(done=True, status="review")
        return cls(path, data)

    @classmethod
    def open_gallery(cls, folder, options, files, current=None):
        folder = Path(folder).resolve()
        if (current is not None and Path(current.data["folder"]) == folder
                and current.data["options"].get("mode") == options["mode"]):
            path = current.path
        else:
            path = cls.latest(folder, mode=options["mode"])
        if path:
            job = cls.load(path)
            added = job.add_files(files)
        else:
            job = cls.create(folder, options, files)
            added = False
        if job.sync_folder_metadata() or added:
            job.save()
        return job

    def sync_folder_metadata(self):
        """Recover the latest text for each unchanged source, keeping this job's own JPGs and stages."""
        folder = Path(self.data["folder"])
        rows = {Path(i["source"]): i for i in self.data["items"]}
        if not rows:
            return False
        best = {key: row for key, row in rows.items() if row.get("metadata")}
        for path in (folder / ".microstockforge-v3").glob("*.json"):
            if path == self.path:
                continue
            try:
                other = BatchQueue.load(path)
                for item in other.data["items"]:
                    if not item.get("metadata"):
                        continue
                    key = Path(item["source"])
                    if (key in rows and same_source(rows[key], item)
                            and (key not in best or item["metadata_revision"] > best[key]["metadata_revision"])):
                        best[key] = item
            except (OSError, ValueError, KeyError, TypeError):
                continue

        changed = False
        needs_upscale = self.data["options"].get("mode") == "3" and self.data["options"].get("complete_upscale_enabled")
        for key, newest in best.items():
            row = rows[key]
            if row is newest:
                continue
            try:
                if not same_source(row, source_signature(row["source"])):
                    continue
                metadata = clean_metadata(**newest["metadata"])
            except (OSError, TypeError, ValueError):
                continue
            text_changed = metadata != row.get("metadata")
            row.update(metadata=metadata, manual=bool(newest.get("manual")), shared_metadata=True,
                       metadata_revision=newest["metadata_revision"])
            ready_for_review = not needs_upscale and not row.get("preparation") and row["status"] in {"pending", "prepared"}
            if (row["done"] and text_changed) or ready_for_review:
                row.update(done=True, status="review", error="")
            changed = True
        return changed

    @staticmethod
    def latest(folder, mode=None):
        """Newest batch file of the folder; with ``mode`` the newest one of that mode."""
        files = sorted((Path(folder) / ".microstockforge-v3").glob("*.json"),
                       key=lambda p: p.stat().st_mtime_ns, reverse=True)
        if mode is None:
            return files[0] if files else None
        for path in files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data["options"].get("mode") == mode:
                    return path
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
        return None

    def save(self):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(self.path, self.data)

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(self.data)

    def add_files(self, files, *, signatures=None):
        with self.lock:
            known = {item["source"] for item in self.data["items"]}
            original_count = len(known)
            for file in files:
                source = str(Path(file).resolve())
                if source not in known:
                    signature = signatures[source] if signatures is not None else source_signature(source)
                    self.data["items"].append({"id": uuid.uuid4().hex, "source": source,
                        **signature, "output": None, "target": None,
                        "done": False, "status": "pending", "error": "", "metadata": None})
                    known.add(source)
            return len(known) != original_count

    def _next_metadata_revision(self, item):
        previous = item.get("metadata_revision")
        stamp = time.time_ns()
        if previous and previous[0] == 2:
            stamp = max(stamp, previous[1] + 1)
        return [2, stamp, self.path.name]

    def update(self, state, **changes):
        with self.lock:
            item = next(i for i in self.data["items"] if i["id"] == state["id"])
            if changes.get("metadata"):
                changes.update(metadata_revision=self._next_metadata_revision(item), shared_metadata=False, ambiguous_iptc=False)
            for key, value in changes.items():
                if isinstance(value, Path):
                    value = str(value)
                item[key] = value
                state[key] = value
            self.save()

    def _reserved_outputs(self, state):
        return {Path(row[key]) for row in self.data["items"] if row["id"] != state["id"]
                for key in ("output", "target") if row.get(key)}

    @contextmanager
    def _verified_source(self, state):
        """A workspace processes exactly the bytes selected, even if the source is replaced later."""
        source = Path(state["source"])
        if source.resolve().parent != Path(self.data["folder"]):
            raise ImageChangedError("Invalid source path / Neplatná cesta ke zdroji")
        # Older standalone batch callbacks rely on the original absolute path.
        workspace = self.path.name == "workspace.json"
        with (tempfile.TemporaryDirectory() if workspace else nullcontext()) as tmp:
            snapshot = Path(tmp) / source.name if workspace else None
            current = source_signature(source, copy_to=snapshot)
            if not same_source(state, current):
                raise ImageChangedError("Source changed. Refresh the library. / Zdroj se změnil. Obnovte knihovnu.")
            yield snapshot or source

    def _check_output(self, state, target, *, copy_to=None):
        if (not _safe_output(target, Path(self.data["folder"])) or target in self._reserved_outputs(state)
                or target != Path(state["output"])):
            raise ImageChangedError("Invalid or shared JPEG path. / Neplatná nebo sdílená cesta k JPEG.")
        digest = source_signature(target, copy_to=copy_to)["source_sha256"]
        expected = state.get("output_sha256")
        if expected and digest != expected:
            # Some old manual outputs are exact source copies, including CMYK JPEGs.
            if state.get("output_kind") != "copy" or digest != state.get("source_sha256"):
                raise ImageChangedError("JPEG changed outside the app. / JPEG se změnil mimo aplikaci.")
        return digest

    @contextmanager
    def verified_output(self, state):
        """Do not analyze a different image substituted while another row was being processed."""
        target = Path(state["output"])
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / target.name
            self._check_output(state, target, copy_to=snapshot)
            yield snapshot

    def _finish_preparation(self, state, staged):
        """The public name is checkpointed only after this row's private JPG exists."""
        directory = _output_directory(self.data["folder"])
        if staged.parent != directory or staged.is_symlink():
            raise ImageChangedError("Invalid staging path. / Neplatná dočasná cesta.")
        reserved = self._reserved_outputs(state)
        target = Path(state["target"]) if state.get("target") else None
        if target and (not _safe_output(target, directory.parent) or target in reserved):
            target = None
        expected = state.get("preparation_sha256")
        if staged.is_file():
            digest = source_signature(staged)["source_sha256"]
            if expected and expected != digest:
                raise ImageChangedError("Prepared JPEG changed. / Připravený JPEG se změnil.")
            while True:
                if target is None:
                    target = safe_output_path(state["source"], reserved=reserved)
                self.update(state, target=target, preparation_sha256=digest)
                try:
                    publish_new_file(staged, target)
                    break
                except FileExistsError:
                    target = None
        elif target is None or not target.is_file():
            return None
        else:
            digest = source_signature(target)["source_sha256"]
            if not expected or digest != expected:
                return None
        profile = state.get("preparation_profile")
        pending = state.get("stability_job") or {}
        completed_order = (profile and len(profile) >= 2 and profile[0] == "Online"
                           and pending.get("model") == profile[1]
                           and pending.get("source_sha256") == state.get("source_sha256"))
        self.update(state, output=target, output_sha256=digest, output_kind=state["preparation_kind"],
                    upscale_profile=profile, preparation=None, preparation_kind=None,
                    preparation_profile=None, preparation_sha256=None,
                    **({"stability_job": None} if completed_order else {}))
        return target

    def prepare_output(self, state, prepare, *, upscale=False, upscale_profile=None):
        directory = _output_directory(self.data["folder"])
        directory.mkdir(exist_ok=True)
        if state.get("preparation"):
            staged = directory / f".{state['preparation']}.prepared"
            recovered = self._finish_preparation(state, staged)
            if recovered is not None:
                return recovered
        token = uuid.uuid4().hex
        staged = directory / f".{token}.prepared"
        self.update(state, preparation=token, target=None, preparation_sha256=None,
                    preparation_kind="upscaled" if upscale else "copy", preparation_profile=upscale_profile)
        try:
            with self._verified_source(state) as source:
                prepare(source, staged)
        except Exception:
            staged.unlink(missing_ok=True)
            raise
        output = self._finish_preparation(state, staged)
        if output is None:
            raise FileNotFoundError(f"Image preparation did not produce {staged}")
        return output

    @staticmethod
    def _legacy_manual_copy(item):
        """Old manual exports had no stage flag. Compare dimensions before resuming."""
        from PIL import Image
        try:
            with Image.open(item["output"]) as output:
                output_size = sorted(output.size)
            if Path(item["source"]).suffix.lower() in RAW_EXTENSIONS:
                import rawpy
                try:
                    with rawpy.imread(str(item["source"])) as raw:
                        return sorted((raw.sizes.iwidth, raw.sizes.iheight)) == output_size
                except rawpy.LibRawError:
                    return False
            with Image.open(item["source"]) as source:
                return sorted(source.size) == output_size
        except (ImportError, OSError, ValueError):
            return False

    def states(self, selected=None, *, require_upscale=False, upscale_profile=None):
        """Reconcile interrupted work and missing outputs before resuming."""
        with self.lock:
            result = []
            for item in self.data["items"]:
                if selected is not None and item["id"] not in selected:
                    continue
                if item.get("preparation"):
                    staged = Path(self.data["folder"]) / "JPG-v3" / f".{item['preparation']}.prepared"
                    self._finish_preparation(item, staged)
                if self.path.name == "workspace.json" and item.get("output"):
                    try:
                        item["output_sha256"] = self._check_output(item, Path(item["output"]))
                    except (FileNotFoundError, ImageChangedError):
                        _detach_output(item)
                    except OSError as exc:
                        # A locked output is still owned by this row. Skip it for
                        # this run without invalidating the last successful export.
                        item["error"] = item["output_error"] = str(exc)
                        state = copy.deepcopy(item)
                        state.update(source=Path(item["source"]), done=False, blocked=True, status="failed")
                        result.append(state)
                        continue
                    else:
                        _clear_output_error(item)
                if require_upscale and item.get("output") and Path(item["output"]).is_file():
                    kind = item.get("output_kind")
                    changed_profile = (upscale_profile is not None
                                       and _profile_key(item.get("upscale_profile")) != _profile_key(upscale_profile))
                    if changed_profile or kind == "copy" or (not kind and (item.get("manual") or item.get("shared_metadata"))
                                                            and self._legacy_manual_copy(item)):
                        # Keep the previous export available until the new pixels are published.
                        source = Path(item["source"])
                        state = copy.deepcopy(item)
                        state.update(source=source, output=None, target=None, done=False)
                        if item["done"]:
                            state["_restore"] = item["status"]
                        try:
                            current = source_signature(source)
                            if not same_source(item, current):
                                raise ValueError("Source changed / Zdroj se změnil")
                            item.update(current)
                            state.update(current)
                        except (OSError, ValueError) as exc:
                            item["error"] = state["error"] = str(exc)
                            item["source_error"] = str(exc)
                            state["blocked"] = True
                        result.append(state)
                        continue
                if item["done"] and item.get("output") and Path(item["output"]).is_file():
                    # A finished row only needs its prepared JPG. A source that was
                    # moved, deleted or merely re-saved must not discard completed work.
                    if item.get("status") in {"pending", "preparing", "prepared", "metadata"}:
                        item["status"] = "review" if item.get("metadata") else "done"
                    state = copy.deepcopy(item)
                    state["source"] = Path(state["source"])
                    state["output"] = Path(state["output"])
                    result.append(state)
                    continue
                try:
                    current = source_signature(item["source"])
                    if self.path.name == "workspace.json" and not same_source(item, current):
                        raise ValueError("Source changed. Refresh the library. / Zdroj se změnil. Obnovte knihovnu.")
                except (OSError, ValueError) as exc:
                    state = copy.deepcopy(item)
                    error = "Source file missing / Zdrojový soubor chybí" if isinstance(exc, FileNotFoundError) else str(exc)
                    state.update(source=Path(state["source"]), done=False, blocked=True, status="failed", error=error)
                    item["error"] = error
                    item["source_error"] = error
                    if self.path.name != "workspace.json":
                        item.update(done=False, status="failed")
                    result.append(state)
                    continue
                if not same_source(item, current):
                    item.update(output=None, target=None, done=False, metadata=None, draft=None, manual=False,
                                shared_metadata=False, preparation=None, status="pending", error="Source changed / Zdroj se změnil")
                item.update(current)
                if item.pop("source_error", None) == item.get("error"):
                    item["error"] = ""
                # Legacy interrupted writes used the public path as the checkpoint.
                target = item.get("output")
                if not target and item.get("status") == "preparing" and not item.get("preparation"):
                    target = item.get("target")
                if target and Path(target).is_file():
                    item["output"] = target
                elif item.get("output") and self.path.name == "workspace.json":
                    _detach_output(item)
                elif item.get("output"):
                    item.update(output=None, target=None, done=False,
                                metadata=item.get("metadata") if item.get("manual") or item.get("shared_metadata") else None)
                if not item["done"]:
                    item["status"] = "prepared" if item.get("output") else "pending"
                state = copy.deepcopy(item)
                state["source"] = Path(state["source"])
                state["output"] = Path(state["output"]) if state.get("output") else None
                result.append(state)
            self.save()
            return result

    def edit(self, ids, title, description, keywords, *, keywords_only=False):
        with self.lock:
            items = [i for i in self.data["items"] if i["id"] in ids]
            if not items or (keywords_only and any(not i.get("metadata") for i in items)):
                raise ValueError("Select completed metadata rows. / Vyberte řádky s hotovými metadaty.")
            updates = []
            for item in items:
                old = item.get("metadata") or {}
                updates.append(clean_metadata(old["title"] if keywords_only else title,
                                              old["description"] if keywords_only else description, keywords))
            for item, metadata in zip(items, updates):
                item.update(metadata=metadata, done=True, status="review", error="", manual=True,
                            metadata_revision=self._next_metadata_revision(item), shared_metadata=False)
            self.save()

    @staticmethod
    def _copy_jpg(source_path, target):
        """Create a JPG copy for a manually described source, without any AI."""
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            write_rgb_jpeg_copy(source_path, temporary)
            publish_new_file(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def prepare_manual_output(self, item, prepare=None):
        if not item.get("output") or not Path(item["output"]).is_file():
            self.prepare_output(item, prepare or self._copy_jpg)

    def _checkpoint_metadata(self, item, target, staged):
        if self.path.name == "workspace.json":
            item.pop("pending_output_sha256", None)
            digest = source_signature(staged)["source_sha256"]
            if digest != item["output_sha256"]:
                # Save the expected replacement before publication, not at the
                # end of a potentially long multi-photo CSV export.
                item["pending_output_sha256"] = digest
                if item["done"]:
                    item["status"] = "review"
                self.save()
        self._check_output(item, target)

    def export(self, selected=None, prepare=None, *, max_jpeg_bytes=None):
        """Write reviewed metadata to every finished JPG and publish CSV for the rows that succeeded.

        An explicit selection reports each skipped photo in ``export_errors``. With
        no selection, export all ready rows. ``exported_count`` counts the records
        published in both agency CSVs.
        """
        with self.lock:
            self.export_errors = []
            self.exported_count = 0
            requested = None if selected is None else set(selected)
            records, exported, first_error = [], [], None
            for item in self.data["items"]:
                if requested is not None:
                    if item["id"] not in requested:
                        continue
                    requested.remove(item["id"])
                reason = export_skip_reason(item)
                if reason:
                    if requested is not None:
                        self.export_errors.append((Path(item["source"]).name, reason))
                    continue
                try:
                    _output_directory(self.data["folder"])
                    if item.get("output"):
                        try:
                            item["output_sha256"] = self._check_output(item, Path(item["output"]))
                        except (FileNotFoundError, ImageChangedError):
                            if self.path.name != "workspace.json":
                                raise
                            _detach_output(item)
                    if not item.get("output") and item.get("output_kind") == "upscaled":
                        raise FileNotFoundError(
                            "Upscaled JPEG missing or changed. Run upscale again. / "
                            "Zvětšený JPEG chybí nebo se změnil. Spusťte znovu zvětšení.")
                    if not item.get("output") and (item.get("manual") or item.get("shared_metadata")
                                                   or self.path.name == "workspace.json"):
                        current = source_signature(item["source"])
                        if not same_source(item, current):
                            raise ValueError("Source changed / Zdroj se změnil")
                        item.update(current)
                        self.prepare_manual_output(item, prepare)
                    if not item.get("output"):
                        raise FileNotFoundError(
                            "Prepared JPG is missing; resume the batch. / Připravený JPG chybí; obnovte dávku.")
                    target = Path(item["output"])
                    metadata = clean_metadata(**item["metadata"])
                    title, description, keywords = metadata["title"], metadata["description"], metadata["keywords"]
                    # Previously prepared JPEGs may still have CMYK pixels.
                    write_embedded_metadata(target, max_jpeg_bytes=max_jpeg_bytes, prepare_copy=write_rgb_jpeg_copy,
                                            iptc_charset=item.get("iptc_charset"),
                                            before_replace=lambda path, staged: self._checkpoint_metadata(item, path, staged),
                                            **stock_tags(title, description, keywords))
                    if self.path.name == "workspace.json":
                        item["output_sha256"] = item.pop("pending_output_sha256", item["output_sha256"])
                        if self._check_output(item, target) != item["output_sha256"]:
                            raise ImageChangedError("JPEG changed during export. / JPEG se při exportu změnil.")
                        _clear_output_error(item)
                    else:
                        item["output_sha256"] = source_signature(target)["source_sha256"]
                    records.append({"filename": str(target), **metadata})
                    exported.append(item)
                except Exception as exc:
                    if (item.get("pending_output_sha256") and item.get("output")
                            and _safe_output(item["output"], Path(self.data["folder"]))):
                        _reconcile_output(item)
                    item["error"] = str(exc)
                    if isinstance(exc, AmbiguousIPTCError):
                        item["ambiguous_iptc"] = True
                    if item["done"]:
                        item["status"] = "review"
                    self.export_errors.append((Path(item["source"]).name, str(exc)))
                    first_error = first_error or exc
            for missing_id in sorted(requested or ()):
                self.export_errors.append((missing_id, "Photo no longer in the library. / Fotografie už není v knihovně."))
            if not records:
                if first_error is not None:
                    self.save()
                    raise first_error
                raise ValueError("No photos ready to export. / Žádné fotografie nejsou připravené k exportu.")
            try:
                paths = write_stock_csv_files(records, _output_directory(self.data["folder"]),
                                              time.strftime("%Y%m%d-%H%M%S"))
            except Exception as exc:
                message = (f"{len(records)} JPEG saved, CSV export failed. / "
                           f"Uloženo {len(records)} JPEG, zápis CSV selhal. {exc}")
                for item in exported:
                    if item["done"]:
                        item.update(status="review", error=message)
                self.save()
                raise OSError(message) from exc
            self.exported_count = len(records)
            for item in exported:
                if item["done"]:
                    item.update(status="exported", error="")
            self.data["exports"].append([str(path) for path in paths])
            self.save()
            return paths
