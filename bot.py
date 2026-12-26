"""One local command per process. No GUI, provider configuration or model loading."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import sys

from batch_queue import export_skip_reason
from embedded_metadata import iptc_text
from metadata_runtime import tool_command
from microstock_utils import IMAGE_EXTENSIONS, MAX_JPEG_BYTES
from studio_library import edit_many, open_library


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parse_args(argv):
    parser = Parser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, summary in (
        ("list", "Read photos, metadata and revisions without saving."),
        ("edit", "Preview or save metadata supplied by the bot."),
        ("export", "Check or export selected photos to JPG-v3 and two agency CSVs."),
    ):
        command = commands.add_parser(name, help=summary, description=summary, allow_abbrev=False)
        command.add_argument("folder", help="Local photo library")
        if name == "list":
            command.add_argument("--filter", choices=("missing", "draft", "ready", "exported", "issues"))
            command.add_argument("--offset", type=int, default=0)
            command.add_argument("--limit", type=int)
            command.set_defaults(apply=False)
        else:
            fields = ", plus title, description and/or keywords" if name == "edit" else ""
            command.add_argument("plan", help="UTF-8 JSON file or - for stdin. Each entry in items needs "
                                 "file and revision from list" + fields)
            command.add_argument("--apply", action="store_true", help="Write changes. Default is preview only.")
            if name == "edit":
                command.add_argument("--replace", action="store_true", help="Allow replacing nonempty fields.")
            else:
                command.add_argument("--allow-iptc-truncation", action="store_true",
                                     help="Allow keywords over 64 bytes to be shortened in IPTC.")
    return parser.parse_args(argv)


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_plan(path, command):
    raw = sys.stdin.buffer.read() if path == "-" else Path(path).read_bytes()
    plan = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_keys)
    if (not isinstance(plan, dict) or set(plan) != {"items"}
            or not isinstance(plan["items"], list) or not plan["items"]):
        raise ValueError('Expected {"items":[...]} with at least one photo.')
    selected = {}
    for index, entry in enumerate(plan["items"], 1):
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid item {index}.")
        name, revision = entry.pop("file", None), entry.pop("revision", None)
        if not isinstance(name, str) or not name or not isinstance(revision, str) or not revision:
            raise ValueError(f"Item {index} requires file and revision from list.")
        if name in selected:
            raise ValueError(f"Duplicate photo: {name}")
        if command == "edit":
            if not entry or entry.keys() - {"title", "description", "keywords"}:
                raise ValueError(f"{name}: supply only title, description and/or keywords.")
            if isinstance(entry.get("keywords"), str):
                entry["keywords"] = [s.strip() for s in re.split(r"[,;\n]+", entry["keywords"]) if s.strip()]
            for key, value in entry.items():
                values = value if key == "keywords" and isinstance(value, list) else [value]
                if not all(isinstance(v, str) and v.strip() and "\0" not in v for v in values) or not values:
                    raise ValueError(f"{name}: invalid or empty {key}.")
                for text in values:
                    text.encode("utf-8")  # reject unpaired JSON surrogates before saving
                entry[key] = [v.strip() for v in values] if key == "keywords" else value.strip()
        elif entry:
            raise ValueError(f"{name}: export accepts only file and revision.")
        selected[name] = revision, entry
    return selected


@contextmanager
def library(folder, write):
    """Only writes need the desktop's exclusive lock. Reads see the last atomic save."""
    if not folder:
        raise ValueError("Expected a photo folder.")
    folder = Path(folder).resolve(strict=True)
    if not folder.is_dir():
        raise ValueError("Expected a photo folder.")
    workspace = folder / ".microstockforge-v3"
    lock = workspace / "workspace.lock"
    for path in (workspace, lock, workspace / "workspace.json"):
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Redirected workspace path: {path.name}")
    tool_command()  # Check the existing installation. Never run the installer.
    if not write:
        yield open_library(folder, IMAGE_EXTENSIONS, persist=False)
        return
    from filelock import FileLock, Timeout
    workspace.mkdir(exist_ok=True)
    if lock.exists() and lock.stat().st_nlink > 1:
        raise ValueError("Invalid workspace lock.")
    try:
        with FileLock(lock, timeout=0):
            yield open_library(folder, IMAGE_EXTENSIONS, persist=False)
    except Timeout as exc:
        raise ValueError("Library busy. Close this folder in MicrostockForge and retry.") from exc


def revision(row):
    # New rows get random IDs and import timestamps on each read-only scan.
    # Bind the plan to the actual photo, its text and output state instead.
    values = [row.get(k) for k in ("source", "source_sha256", "metadata", "draft", "status",
                                   "iptc_charset", "output_kind", "output", "output_sha256")]
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:24]


def describe(row):
    issue = None
    if row.get("ambiguous_iptc"):
        issue = "choose_iptc_encoding"
    elif row.get("inspection_error"):
        issue = "metadata_read_failed"
    elif row.get("output_kind") == "upscaled" and not row.get("output"):
        issue = "missing_upscale"
    elif row.get("error"):
        issue = "see_studio_log"
    fields = row.get("draft") or row.get("metadata")
    words = fields.get("keywords", []) if fields else []
    return {
        "file": Path(row["source"]).name, "revision": revision(row), "status": row["status"],
        "metadata": fields, "issue": issue,
        "ready": issue in (None, "see_studio_log") and not export_skip_reason(row),
        "long_iptc_keywords": any(iptc_text(word) != word for word in words),
    }


def list_photos(job, args):
    if args.offset < 0 or args.limit is not None and args.limit < 1:
        raise ValueError("Use offset >= 0 and limit >= 1.")
    photos = [describe(row) for row in job.data["items"]]
    filters = {
        "missing": lambda p: not p["metadata"] and not p["issue"],
        "draft": lambda p: p["status"] == "draft",
        "ready": lambda p: p["ready"] and p["status"] != "exported",
        "exported": lambda p: p["status"] == "exported",
        "issues": lambda p: p["issue"],
    }
    if args.filter:
        photos = list(filter(filters[args.filter], photos))
    end = args.offset + args.limit if args.limit else None
    return {"ok": True, "total": len(photos), "items": photos[args.offset:end],
            "read_errors": [name for name, _ in job.scan_errors], "external_links": len(job.link_issues)}


def select(job, plan):
    by_name = {Path(row["source"]).name: row for row in job.data["items"]}
    chosen = []
    for name, (expected, changes) in plan.items():
        row = by_name.get(name)
        if not row or revision(row) != expected:
            raise ValueError(f"{name}: missing photo or stale revision. Run list again.")
        if row.get("ambiguous_iptc") or row.get("inspection_error"):
            raise ValueError(f"{name}: {describe(row)['issue']}. Resolve in MicrostockForge first.")
        chosen.append((row, changes))
    return chosen


def edit(job, chosen, args):
    changes_by_id = {}
    for row, changes in chosen:
        old = row.get("draft") or row.get("metadata") or {}
        changes = {k: v for k, v in changes.items() if old.get(k) != v}
        if not changes:
            continue  # Repeating the same text must not reset an exported photo to "review".
        if not args.replace:
            for key in changes:
                if old.get(key):
                    raise ValueError(f"{Path(row['source']).name}: {key} already filled. Use --replace to overwrite.")
        changes_by_id[row["id"]] = changes
    edited = edit_many(job, changes_by_id, persist=args.apply) if changes_by_id else []
    by_id = {row["id"]: row for row in edited}
    return {"ok": True, "preview": not args.apply, "changed": len(edited),
            "items": [describe(by_id.get(row["id"], row)) for row, _ in chosen]}


def export(job, chosen, args):
    directory = Path(job.data["folder"]) / "JPG-v3"
    if directory.resolve() != directory or directory.exists() and not directory.is_dir():
        raise ValueError("Invalid JPG-v3 directory.")
    items = [describe(row) for row, _ in chosen]
    for photo in items:
        if not photo["ready"]:
            raise ValueError(f"{photo['file']}: not ready for export.")
        if photo["long_iptc_keywords"] and not args.allow_iptc_truncation:
            raise ValueError(f"{photo['file']}: keyword over 64 bytes. Shorten it or use --allow-iptc-truncation.")
    if not args.apply:
        return {"ok": True, "preview": True, "items": items}
    try:
        paths = job.export([row["id"] for row, _ in chosen], max_jpeg_bytes=MAX_JPEG_BYTES)
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
    else:
        failed = {name for name, _ in job.export_errors}
        result = {"ok": True, "csv": [str(path) for path in paths],
                  "outputs": [{"file": Path(row["source"]).name, "jpeg": row["output"]} for row, _ in chosen
                              if Path(row["source"]).name not in failed]}
        if job.export_errors:
            result.update(ok=False, error="Partial export. Check errors before retrying.")
    result.update(preview=False, exported=job.exported_count,
                  errors=[{"file": name, "error": reason} for name, reason in job.export_errors])
    return result


def run(argv):
    args = parse_args(argv)
    plan = read_plan(args.plan, args.command) if args.command != "list" else None
    with library(args.folder, args.apply) as job:
        if args.command == "list":
            return list_photos(job, args)
        chosen = select(job, plan)
        return edit(job, chosen, args) if args.command == "edit" else export(job, chosen, args)


if __name__ == "__main__":
    try:
        response = run(sys.argv[1:])
    except Exception as error:
        response = {"ok": False, "error": str(error)}
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    print(json.dumps(response, ensure_ascii=False))
    sys.exit(0 if response["ok"] else 1)
