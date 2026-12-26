import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from studio_library import edit_fields, open_library


class StudioLibraryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.path = self.folder / "jaro.jpg"
        Image.new("RGB", (20, 30)).save(self.path)

    def open(self):
        return open_library(self.folder, {".jpg"})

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
