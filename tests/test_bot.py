"""Exercise the local bot as a separate process, using only disposable photos."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from filelock import FileLock
from PIL import Image

import bot
from studio_library import edit_fields, embedded_fields, open_library


BOT = Path(__file__).resolve().parents[1] / "bot.py"


def reference(row):
    return {"file": row["file"], "revision": row["revision"]}


class BotTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve() / "Česká krajina"
        self.folder.mkdir()
        self.photo = self.folder / "řeka.jpg"
        Image.new("RGB", (40, 30), "blue").save(self.photo)

    def bot(self, command, *args, items=None, ok=True):
        data = None
        if items is not None:
            args = ("-", *args)
            data = json.dumps({"items": items}, ensure_ascii=False).encode("utf-8")
        proc = subprocess.run([sys.executable, BOT, command, self.folder, *args], input=data,
                              capture_output=True, timeout=60, cwd=self.folder.parent)
        self.assertEqual(proc.returncode == 0, ok, (proc.stdout, proc.stderr))
        result = json.loads(proc.stdout.decode("utf-8"))
        self.assertIs(result["ok"], ok)
        if not ok:
            self.assertTrue(result["error"])
        return result

    def test_preview_edit_and_export_from_another_working_directory(self):
        original = self.photo.read_bytes()
        row, = self.bot("list", "--filter", "missing")["items"]
        self.assertEqual(row["file"], self.photo.name)
        self.assertFalse(row["ready"])
        fields = {"title": "Řeka v údolí", "description": "Slunce nad řekou.", "keywords": ["řeka", "voda"]}
        plan = self.folder.parent / "návrh změn.json"
        plan.write_text(json.dumps({"items": [{**reference(row), **fields}]}, ensure_ascii=False), encoding="utf-8")
        proposed, = self.bot("edit", plan)["items"]
        self.assertEqual(proposed["metadata"], fields)
        self.assertEqual(list(self.folder.iterdir()), [self.photo])

        saved, = self.bot("edit", plan, "--apply")["items"]
        self.assertNotEqual(saved["revision"], row["revision"])
        self.assertTrue(saved["ready"])
        ready, = self.bot("list", "--filter", "ready")["items"]
        self.assertEqual(reference(ready), reference(saved))
        self.assertEqual(ready["metadata"], fields)
        selection = [reference(ready)]
        output = self.folder / "JPG-v3"
        workspace = self.folder / ".microstockforge-v3" / "workspace.json"
        before = workspace.read_bytes()
        self.bot("export", items=selection)
        self.assertFalse(output.exists())
        self.assertEqual(workspace.read_bytes(), before)

        result = self.bot("export", "--apply", items=selection)
        self.assertEqual(result["exported"], 1)
        jpeg, = output.glob("*.jpg")
        self.assertEqual(result["outputs"], [{"file": self.photo.name, "jpeg": str(jpeg)}])
        self.assertEqual(embedded_fields(jpeg), fields)
        self.assertEqual({Path(p) for p in result["csv"]}, set(output.glob("*.csv")))
        self.assertEqual(len(result["csv"]), 2)
        for path in result["csv"]:
            with open(path, newline="", encoding="utf-8-sig") as stream:
                _, record = csv.reader(stream)
            self.assertEqual(record[0], jpeg.name)
            self.assertIn("řeka", record[2])
        self.assertEqual(self.photo.read_bytes(), original)
        exported, = self.bot("list", "--filter", "exported")["items"]
        self.assertEqual(exported["status"], "exported")
        before = workspace.read_bytes()
        repeat = self.bot("edit", "--apply", items=[{**reference(exported), **fields}])
        self.assertEqual(repeat["changed"], 0)
        self.assertEqual(repeat["items"][0]["status"], "exported")
        repeated_words = dict(reference(exported), keywords=["řeka", " ŘEKA ", "voda"])
        self.assertEqual(self.bot("edit", "--apply", items=[repeated_words])["changed"], 0)
        self.bot("edit", "--apply", "--replace", items=[dict(reference(exported), keywords=", ;")], ok=False)
        self.assertEqual(workspace.read_bytes(), before)

    @patch("studio_library.embedded_fields", return_value={})
    def test_change_to_export_invalidates_plan_and_preserves_foreign_file(self, _read):
        job = open_library(self.folder, {".jpg"})
        edit_fields(job, [job.data["items"][0]["id"]], {"title": "River", "keywords": "water"})
        with patch("batch_queue.write_embedded_metadata"):
            job.export()
        row, = job.data["items"]
        jpeg = Path(row["output"])
        exported, = bot.run(["list", str(self.folder), "--filter", "exported"])["items"]
        plan = self.folder / "selection.json"
        plan.write_text(json.dumps({"items": [reference(exported)]}), encoding="utf-8")
        before = job.path.read_bytes()
        stamp = jpeg.stat().st_mtime_ns
        foreign = jpeg.read_bytes()[:-1] + b"X"
        jpeg.write_bytes(foreign)
        os.utime(jpeg, ns=(stamp, stamp))
        self.assertEqual(bot.run(["list", str(self.folder), "--filter", "exported"])["total"], 0)
        ready, = bot.run(["list", str(self.folder), "--filter", "ready"])["items"]
        self.assertNotEqual(ready["revision"], exported["revision"])
        for flags in ([], ["--apply"]):
            with self.assertRaisesRegex(ValueError, "stale revision"):
                bot.run(["export", str(self.folder), str(plan), *flags])
        self.assertEqual(job.path.read_bytes(), before)
        plan.write_text(json.dumps({"items": [reference(ready)]}), encoding="utf-8")
        with patch("batch_queue.write_embedded_metadata"):
            result = bot.run(["export", str(self.folder), str(plan), "--apply"])
        self.assertNotEqual(Path(result["outputs"][0]["jpeg"]), jpeg)
        self.assertEqual(jpeg.read_bytes(), foreign)

    @patch("studio_library.embedded_fields", return_value={})
    def test_unreadable_export_is_an_issue_until_it_can_be_verified(self, _read):
        job = open_library(self.folder, {".jpg"})
        edit_fields(job, [job.data["items"][0]["id"]], {"title": "River", "keywords": "water"})
        with patch("batch_queue.write_embedded_metadata"):
            job.export()
        before = job.path.read_bytes()
        with patch("batch_queue.source_signature", side_effect=PermissionError("locked")):
            row, = bot.run(["list", str(self.folder), "--filter", "issues"])["items"]
            self.assertEqual(row["issue"], "output_read_failed")
            self.assertFalse(row["ready"])
            self.assertEqual(bot.run(["list", str(self.folder), "--filter", "exported"])["total"], 0)
        self.assertEqual(bot.run(["list", str(self.folder), "--filter", "exported"])["total"], 1)
        self.assertEqual(job.path.read_bytes(), before)

    def test_replace_requires_a_fresh_revision_even_with_explicit_permission(self):
        job = open_library(self.folder, {".jpg"})
        row, = self.bot("list")["items"]
        edit_fields(job, [job.data["items"][0]["id"]], {"title": "Koncept"})
        before = job.path.read_bytes()
        self.bot("edit", "--apply", "--replace", items=[dict(reference(row), title="Starý návrh")], ok=False)
        draft, = self.bot("list", "--filter", "draft")["items"]
        update = [dict(reference(draft), title="Nový návrh", keywords=["les"])]
        self.bot("edit", "--apply", items=update, ok=False)
        self.assertEqual(job.path.read_bytes(), before)
        saved, = self.bot("edit", "--apply", "--replace", items=update)["items"]
        self.assertEqual(saved["metadata"]["title"], "Nový návrh")

        before = job.path.read_bytes()
        Image.new("RGB", (40, 30), "red").save(self.photo)
        self.bot("edit", "--apply", "--replace", items=[dict(reference(saved), title="Cizí fotka")], ok=False)
        self.bot("export", "--apply", items=[reference(saved)], ok=False)
        self.assertEqual(job.path.read_bytes(), before)
        self.assertFalse((self.folder / "JPG-v3").exists())

    def test_invalid_plans_cannot_save_even_the_first_valid_row(self):
        Image.new("RGB", (40, 30), "green").save(self.folder / "les.jpg")
        job = open_library(self.folder, {".jpg"})
        before = job.path.read_bytes()
        first, second = map(reference, self.bot("list")["items"])
        good = dict(first, title="Les")
        for items in ([], [good, good], [good, dict(second, title="x" * 71)],
                      [good, dict(second, keywords=[123])], [good, dict(second, title="X", extra=True)],
                      [good, dict(second, file="../řeka.jpg", title="X")], [{"file": first["file"], "title": "X"}]):
            with self.subTest(items=items):
                self.bot("edit", "--apply", items=items, ok=False)
                self.assertEqual(job.path.read_bytes(), before)
        self.bot("export", "--apply", items=[], ok=False)
        self.assertFalse((self.folder / "JPG-v3").exists())

    def test_open_desktop_library_blocks_writes(self):
        job = open_library(self.folder, {".jpg"})
        row, = self.bot("list")["items"]
        before = job.path.read_bytes()
        with FileLock(job.path.with_suffix(".lock")):
            self.assertEqual(self.bot("list")["items"], [row])
            self.bot("edit", "--apply", items=[dict(reference(row), title="Obsazeno")], ok=False)
        self.assertEqual(job.path.read_bytes(), before)

    def test_partial_export_has_nonzero_exit_and_only_successful_outputs(self):
        broken = self.folder / "broken.jpg"
        broken.write_bytes(b"damaged")
        job = open_library(self.folder, {".jpg"})
        edit_fields(job, [r["id"] for r in job.data["items"]], {"title": "River", "keywords": "water"})
        plan = list(map(reference, self.bot("list")["items"]))
        result = self.bot("export", "--apply", items=plan, ok=False)
        self.assertEqual(result["exported"], 1)
        self.assertEqual([e["file"] for e in result["errors"]], [broken.name])
        self.assertEqual([e["file"] for e in result["outputs"]], [self.photo.name])
        self.assertEqual(len(result["csv"]), 2)

    def test_long_iptc_keyword_needs_explicit_consent(self):
        job = open_library(self.folder, {".jpg"})
        edit_fields(job, [job.data["items"][0]["id"]], {"title": "River", "keywords": ["ř" * 33]})
        row, = self.bot("list")["items"]
        self.assertTrue(row["long_iptc_keywords"])
        self.bot("export", "--apply", items=[reference(row)], ok=False)
        self.assertFalse((self.folder / "JPG-v3").exists())
        self.bot("export", "--allow-iptc-truncation", items=[reference(row)])

    def test_local_scan_and_edit_reject_read_failures_without_network(self):
        with patch("socket.socket.connect", side_effect=AssertionError("network")), \
                patch("socket.getaddrinfo", side_effect=AssertionError("network")), \
                patch("studio_library.embedded_fields", side_effect=OSError("cannot read")):
            photos = bot.run(["list", str(self.folder), "--filter", "issues", "--limit", "1"])
            self.assertEqual(photos["read_errors"], [self.photo.name])
            row, = photos["items"]
            self.assertEqual(row["issue"], "metadata_read_failed")
            plan = self.folder / "edit.json"
            plan.write_text(json.dumps({"items": [dict(reference(row), title="River")]}), encoding="utf-8-sig")
            with self.assertRaisesRegex(ValueError, "metadata_read_failed"):
                bot.run(["edit", str(self.folder), str(plan), "--apply"])
            self.assertFalse((self.folder / ".microstockforge-v3" / "workspace.json").exists())

    def test_redirected_workspace_cannot_touch_other_folder(self):
        other = self.folder.parent / "other"
        other.mkdir()
        link = self.folder / ".microstockforge-v3"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(other), str(link))
        else:
            link.symlink_to(other, target_is_directory=True)
        error = self.bot("edit", "--apply", items=[{"file": self.photo.name, "revision": "old", "title": "X"}], ok=False)
        self.assertIn("Redirected workspace", error["error"])
        self.assertEqual(list(other.iterdir()), [])
