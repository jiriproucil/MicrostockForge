"""Durable batch state and reviewable metadata, independent of the GUI and AI."""
from __future__ import annotations

import copy
import json
import os
import tempfile
import re
import shutil
import threading
import time
import uuid
from version import APP_VERSION
from pathlib import Path

from microstock_utils import (RAW_EXTENSIONS, upright_image, profiled_rgb, publish_new_file, safe_output_path, save_stock_jpeg,
                              write_embedded_metadata, write_json_atomic, write_stock_csv_files)


def fingerprint(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def export_skip_reason(item):
    """Explain why a library row cannot be exported yet."""
    if not item.get("metadata"):
        return item.get("error") or "A title and keywords are required. / Chybí název nebo klíčová slova."
    if not (item["done"] or item.get("shared_metadata")):
        return item.get("error") or "Processing is incomplete. / Zpracování není dokončeno."
    return None


def clean_metadata(title, description, keywords):
    title, description = str(title).strip(), str(description).strip()
    if not title or len(title) > 70:
        raise ValueError("Title must contain 1–70 characters. / Název musí mít 1–70 znaků.")
    if len(description) > 250:
        raise ValueError("Description: maximum 250 characters. / Popis: nejvýše 250 znaků.")
    if isinstance(keywords, str):
        keywords = re.split(r"[,;\n]+", keywords)
    result, seen = [], set()
    for word in keywords:
        word = str(word).strip()
        if word and word.casefold() not in seen:
            result.append(word)
            seen.add(word.casefold())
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
                if old is None or old["fingerprint"] != item["fingerprint"]:
                    continue
                output = old.get("output") if old.get("output") and Path(old["output"]).is_file() else None
                needs_upscale = (self.data["options"].get("mode") == "3"
                                 and self.data["options"].get("complete_upscale_enabled"))
                if needs_upscale:
                    output = None  # A new upscale run must use its own settings.
                item.update(metadata=copy.deepcopy(old["metadata"]), manual=True, done=not needs_upscale,
                            metadata_revision=old["metadata_revision"],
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
            for field in ("output", "target"):
                if item.get(field) and Path(item[field]).resolve().parent != folder / "JPG-v3":
                    raise ValueError("Batch output must be in its JPG folder.")
            path_claim = item.get("output") or item.get("target")
            if path_claim:
                claims.setdefault(Path(path_claim).resolve(), []).append(item)
        # Older batches could checkpoint the same name for several sources. A
        # single confirmed output has an owner. Multiple confirmed outputs are
        # ambiguous and must be rebuilt from their respective sources.
        for rows in claims.values():
            if len(rows) < 2:
                continue
            confirmed = [row for row in rows if row.get("output")]
            for row in rows:
                if len(confirmed) == 1 and row is confirmed[0]:
                    continue
                row.update(output=None, target=None, done=False, status="pending", error="")
                if not row.get("manual"):
                    row["metadata"] = None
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
        rows = {(Path(i["source"]), tuple(i["fingerprint"])): i for i in self.data["items"]}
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
                    key = (Path(item["source"]), tuple(item["fingerprint"]))
                    if key in rows and (key not in best or item["metadata_revision"] > best[key]["metadata_revision"]):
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
                if fingerprint(row["source"]) != row["fingerprint"]:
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

    def add_files(self, files):
        with self.lock:
            known = {item["source"] for item in self.data["items"]}
            original_count = len(known)
            for file in files:
                source = str(Path(file).resolve())
                if source not in known:
                    self.data["items"].append({"id": uuid.uuid4().hex, "source": source,
                        "fingerprint": fingerprint(source), "output": None, "target": None,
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
                changes.update(metadata_revision=self._next_metadata_revision(item), shared_metadata=False)
            for key, value in changes.items():
                if isinstance(value, Path):
                    value = str(value)
                item[key] = value
                state[key] = value
            self.save()

    def _finish_preparation(self, state, staged):
        """The public name is checkpointed only after this row's private JPG exists."""
        target = Path(state["target"]) if state.get("target") else None
        if staged.is_file():
            while True:
                if target is None:
                    target = safe_output_path(state["source"])
                    self.update(state, target=target)
                try:
                    publish_new_file(staged, target)
                    break
                except FileExistsError:
                    target = None
        elif target is None or not target.is_file():
            return None
        self.update(state, output=target, output_kind=state["preparation_kind"],
                    preparation=None, preparation_kind=None)
        return target

    def prepare_output(self, state, prepare, *, upscale=False):
        directory = Path(self.data["folder"]) / "JPG-v3"
        directory.mkdir(exist_ok=True)
        if state.get("preparation"):
            staged = directory / f".{state['preparation']}.prepared"
            recovered = self._finish_preparation(state, staged)
            if recovered is not None:
                return recovered
        token = uuid.uuid4().hex
        staged = directory / f".{token}.prepared"
        self.update(state, preparation=token, target=None,
                    preparation_kind="upscaled" if upscale else "copy")
        try:
            prepare(Path(state["source"]), staged)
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

    def states(self, selected=None, *, require_upscale=False):
        """Reconcile interrupted work and missing outputs before resuming."""
        with self.lock:
            result = []
            for item in self.data["items"]:
                if selected is not None and item["id"] not in selected:
                    continue
                if item.get("preparation"):
                    staged = Path(self.data["folder"]) / "JPG-v3" / f".{item['preparation']}.prepared"
                    self._finish_preparation(item, staged)
                if require_upscale and item.get("output") and Path(item["output"]).is_file():
                    kind = item.get("output_kind")
                    if kind == "copy" or (not kind and (item.get("manual") or item.get("shared_metadata"))
                                          and self._legacy_manual_copy(item)):
                        # Keep the previous export available until the new pixels are published.
                        source = Path(item["source"])
                        state = copy.deepcopy(item)
                        state.update(source=source, output=None, target=None, done=False)
                        if item["done"]:
                            state["_restore"] = item["status"]
                        try:
                            if fingerprint(source) != item["fingerprint"]:
                                raise ValueError("Source changed / Zdroj se změnil")
                        except (OSError, ValueError) as exc:
                            item["error"] = state["error"] = str(exc)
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
                    current = fingerprint(item["source"])
                except OSError:
                    item.update(done=False, status="failed", error="Source file missing / Zdrojový soubor chybí")
                    state = copy.deepcopy(item)
                    state.update(source=Path(state["source"]), blocked=True)
                    result.append(state)
                    continue
                if current != item["fingerprint"]:
                    item.update(fingerprint=current, output=None, target=None, done=False,
                                metadata=None, status="pending", error="Source changed / Zdroj se změnil")
                # Legacy interrupted writes used the public path as the checkpoint.
                target = item.get("output")
                if not target and item.get("status") == "preparing" and not item.get("preparation"):
                    target = item.get("target")
                if target and Path(target).is_file():
                    item["output"] = target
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
        from PIL import Image
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            if source_path.suffix.lower() in {".jpg", ".jpeg"}:
                shutil.copy2(source_path, temporary)
            else:
                with Image.open(source_path) as source:
                    image = profiled_rgb(upright_image(source))
                    save_stock_jpeg(image, temporary)
            publish_new_file(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def prepare_manual_output(self, item, prepare=None):
        if not item.get("output") or not Path(item["output"]).is_file():
            self.prepare_output(item, prepare or self._copy_jpg)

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
                    if not item.get("output") and (item.get("manual") or item.get("shared_metadata")):
                        if fingerprint(item["source"]) != item["fingerprint"]:
                            raise ValueError("Source changed / Zdroj se změnil")
                        self.prepare_manual_output(item, prepare)
                    if not item.get("output"):
                        raise FileNotFoundError(
                            "Prepared JPG is missing; resume the batch. / Připravený JPG chybí; obnovte dávku.")
                    target = Path(item["output"])
                    if target.resolve().parent != Path(self.data["folder"]).resolve() / "JPG-v3":
                        raise ValueError("Invalid output path")
                    if not target.is_file():
                        raise FileNotFoundError(
                            "Prepared JPG is missing; resume the batch. / Připravený JPG chybí; obnovte dávku.")
                    metadata = clean_metadata(**item["metadata"])
                    title, description, keywords = metadata["title"], metadata["description"], metadata["keywords"]
                    write_embedded_metadata(target, max_jpeg_bytes=max_jpeg_bytes,
                        exif_data={"Exif.Image.XPTitle": title, "Exif.Image.XPComment": description,
                                   "Exif.Image.XPKeywords": ", ".join(keywords)},
                        iptc_data={"Iptc.Application2.ObjectName": title[:64],
                                   "Iptc.Application2.Caption": description, "Iptc.Application2.Keywords": keywords},
                        xmp_data={"Xmp.dc.title": title, "Xmp.dc.description": description,
                                  "Xmp.dc.subject": keywords})
                    records.append({"filename": str(target), **metadata})
                    exported.append(item)
                except Exception as exc:
                    item["error"] = str(exc)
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
            paths = write_stock_csv_files(records, Path(self.data["folder"]) / "JPG-v3", time.strftime("%Y%m%d-%H%M%S"))
            self.exported_count = len(records)
            for item in exported:
                if item["done"]:
                    item.update(status="exported", error="")
            self.data["exports"].append([str(path) for path in paths])
            self.save()
            return paths
