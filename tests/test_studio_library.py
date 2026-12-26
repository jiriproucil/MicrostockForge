import tempfile
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from studio_library import edit_fields, edit_many, open_library


class StudioLibraryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.path = self.folder / "jaro.jpg"
        Image.new("RGB", (20, 30)).save(self.path)

    def open(self):
        return open_library(self.folder, {".jpg"})

    @patch("studio_library.embedded_fields", return_value={})
    def test_preview_scans_without_creating_or_resaving_a_workspace(self, _read):
        job = open_library(self.folder, {".jpg"}, persist=False)
        self.assertEqual(len(job.data["items"]), 1)
        self.assertFalse(job.path.parent.exists())
        job.save()
        saved = job.path.read_bytes()
        Image.new("RGB", (20, 30)).save(self.folder / "léto.jpg")
        preview = open_library(self.folder, {".jpg"}, persist=False)
        self.assertEqual(len(preview.data["items"]), 2)
        self.assertEqual(job.path.read_bytes(), saved)

    @patch("studio_library.embedded_fields", return_value={})
    def test_edit_many_previews_in_library_order_and_saves_once(self, _read):
        Image.new("RGB", (20, 30)).save(self.folder / "léto.jpg")
        job = self.open()
        first, second = [row["id"] for row in job.data["items"]]
        edit_fields(job, [first], {"title": "Jaro"})
        before, saved = job.snapshot(), job.path.read_bytes()
        changes = {second: {"title": "Léto"}, first: {"keywords": "květy, KVĚTY"}}
        with patch.object(job, "save", wraps=job.save) as save:
            rows = edit_many(job, changes, persist=False)
            self.assertEqual([row["id"] for row in rows], [first, second])
            self.assertEqual(rows[0]["metadata"]["keywords"], ["květy"])
            self.assertEqual(rows[1]["draft"]["title"], "Léto")
            rows[0]["fingerprint"].clear()
            self.assertEqual(job.data, before)
            self.assertEqual(job.path.read_bytes(), saved)
            save.assert_not_called()
            edit_many(job, changes)
            save.assert_called_once_with()
        reopened = self.open().data["items"]
        self.assertEqual(reopened[0]["metadata"], {"title": "Jaro", "description": "", "keywords": ["květy"]})
        self.assertEqual(reopened[1]["draft"]["title"], "Léto")

    @patch("studio_library.embedded_fields", return_value={})
    def test_edit_many_rejects_an_invalid_or_missing_row_without_partial_changes(self, _read):
        Image.new("RGB", (20, 30)).save(self.folder / "léto.jpg")
        job = self.open()
        first, second = [row["id"] for row in job.data["items"]]
        before = job.snapshot()
        for ident, invalid in ((second, {"title": "x" * 71}), (second, {"other": 1}),
                               (second, {"keywords": [None]}), ("missing", {"title": "X"})):
            with self.subTest(ident=ident, invalid=invalid), patch.object(job, "save") as save:
                with self.assertRaises(ValueError):
                    edit_many(job, {first: {"title": "Jaro"}, ident: invalid})
                self.assertEqual(job.data, before)
                save.assert_not_called()

    def test_partial_title_survives_reopen_and_can_be_completed(self):
        job = self.open()
        ident = job.data["items"][0]["id"]
        edit_fields(job, {ident}, {"title": "Jaro"})
        job = self.open()
        self.assertEqual(job.data["items"][0]["draft"]["title"], "Jaro")
        edit_fields(job, {ident}, {"keywords": "jaro, květy; JARO"})
        self.assertEqual(job.data["items"][0]["metadata"]["keywords"], ["jaro", "květy"])
        self.assertIsNone(job.data["items"][0]["draft"])

    def test_failed_disk_write_preserves_previous_draft(self):
        job = self.open()
        ident = job.data["items"][0]["id"]
        edit_fields(job, {ident}, {"title": "Jaro"})
        with patch.object(job, "save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            edit_fields(job, {ident}, {"title": "Nový název"})
        self.assertEqual(job.data["items"][0]["draft"]["title"], "Jaro")
        self.assertEqual(self.open().data["items"][0]["draft"]["title"], "Jaro")

    def test_replaced_original_cannot_receive_old_metadata(self):
        job = self.open()
        ident = job.data["items"][0]["id"]
        edit_fields(job, {ident}, {"title": "Old", "keywords": "old"})
        Image.new("RGB", (300, 25), "green").save(self.path)
        with self.assertRaises(ValueError):
            job.export([ident])
        row = self.open().data["items"][0]
        self.assertNotEqual(row["id"], ident)
        self.assertIsNone(row.get("metadata"))

    def test_folder_state_and_exports_are_independent_of_v2(self):
        legacy = self.folder / ".microstockforge"
        legacy.mkdir()
        (legacy / "test.json").write_bytes(b"v2")
        old_jpg = self.folder / "JPG"
        old_jpg.mkdir()
        (old_jpg / "jaro.jpg").write_bytes(b"v2 output")
        job = self.open()
        ident = job.data["items"][0]["id"]
        edit_fields(job, {ident}, {"title": "Jaro", "keywords": "květy"})
        paths = job.export([ident])
        self.assertTrue(all(p.parent == self.folder / "JPG-v3" for p in paths))
        self.assertEqual((old_jpg / "jaro.jpg").read_bytes(), b"v2 output")
        self.assertEqual((legacy / "test.json").read_bytes(), b"v2")

    def test_touch_and_return_keep_work_but_equal_size_replacement_is_separate(self):
        job = self.open()
        ident = job.data["items"][0]["id"]
        edit_fields(job, {ident}, {"title": "Jaro", "keywords": "květy"})
        stat = self.path.stat()
        stamp = stat.st_mtime_ns + 10_000_000_000
        os.utime(self.path, ns=(stamp, stamp))
        self.assertTrue(job.states()[0]["done"])
        os.utime(self.path, ns=(stamp + 100, stamp + 100))
        job.export([ident])
        old = job.data["items"][0]
        data = self.path.read_bytes()
        self.path.unlink()
        self.assertFalse(self.open().data["items"])
        self.path.write_bytes(data)
        row, = self.open().data["items"]
        for key in ("id", "metadata", "status", "output", "metadata_revision"):
            self.assertEqual(row[key], old[key])
        stamp = self.path.stat().st_mtime_ns
        self.path.write_bytes(data[:-1] + b"X")
        os.utime(self.path, ns=(stamp, stamp))
        new, = self.open().data["items"]
        self.assertNotEqual(new["id"], ident)
        self.assertIsNone(new["metadata"])
        self.path.write_bytes(data)
        self.assertEqual(self.open().data["items"][0]["id"], ident)

    def test_legacy_fingerprint_is_upgraded_only_when_source_matches(self):
        job = self.open()
        ident = job.data["items"][0]["id"]
        edit_fields(job, {ident}, {"title": "Koncept"})
        row = job.data["items"][0]
        del row["source_sha256"]
        job.save()
        stat = self.path.stat()
        os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        uncertain = self.open()
        self.assertNotEqual(uncertain.data["items"][0]["id"], ident)
        self.assertEqual(uncertain.data["inactive_items"][0]["draft"]["title"], "Koncept")

    def test_existing_v303_row_gets_a_baseline_before_later_timestamp_change(self):
        job = self.open()
        ident = job.data["items"][0]["id"]
        edit_fields(job, [ident], {"title": "Koncept"})
        item = job.data["items"][0]
        del item["source_sha256"]
        item["inspected"] = 2
        job.save()
        upgraded = self.open().data["items"][0]
        self.assertEqual(upgraded["fingerprint"], item["fingerprint"])
        self.assertEqual(len(upgraded["source_sha256"]), 64)
        stat = self.path.stat()
        os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        restored, = self.open().data["items"]
        self.assertEqual((restored["id"], restored["draft"]["title"]), (ident, "Koncept"))

    def test_archived_claim_does_not_invalidate_a_new_export_with_reused_name(self):
        job = self.open()
        ident = job.data["items"][0]["id"]
        edit_fields(job, [ident], {"title": "Original", "keywords": "spring"})
        job.export()
        old_image = self.path.read_bytes()
        output = Path(job.data["items"][0]["output"])
        output.unlink()
        Image.new("RGB", (40, 50), "red").save(self.path)
        other = self.open()
        other_id = other.data["items"][0]["id"]
        edit_fields(other, [other_id], {"title": "Replacement", "keywords": "red"})
        other.export()
        self.assertEqual(self.open().data["items"][0]["output"], str(output))
        self.path.write_bytes(old_image)
        restored, = self.open().data["items"]
        self.assertEqual(restored["metadata"]["title"], "Original")
        self.assertIsNone(restored.get("output"))

    def test_legacy_interrupted_reupscale_recovers_valid_export_on_open(self):
        job = self.open()
        item = job.data["items"][0]
        edit_fields(job, [item["id"]], {"title": "Original", "keywords": "spring"})
        job.export()
        item = job.data["items"][0]
        item.update(done=False, status="failed", output_kind="upscaled", upscale_profile=["Offline", "model", 2, 0, False])
        job.save()
        restored = self.open()
        self.assertTrue(restored.data["items"][0]["done"])
        self.assertEqual(len(restored.export()), 2)
