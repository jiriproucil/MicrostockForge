"""Library recovery and IPTC metadata handling."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from batch_queue import source_signature
from embedded_metadata import iptc_text, read_embedded_metadata, run_tool, stock_tags, write_embedded_metadata
from studio_library import discard_link_issue, edit_fields, import_link_copy, open_library
from studio_ui import StudioWorkspace


class LibraryRecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "library"
        self.folder.mkdir()
        self.photo = self.folder / "photo.jpg"
        Image.new("RGB", (20, 20), "red").save(self.photo)

    def scan(self, **kwargs):
        return open_library(self.folder, {".jpg", ".bmp"}, **kwargs)

    def test_failed_import_is_retried_and_empty_v3_cache_is_upgraded(self):
        with patch("studio_library.read_embedded_metadata", side_effect=RuntimeError("timeout")):
            job = self.scan()
        self.assertEqual(job.scan_errors, [("photo.jpg", "timeout")])
        self.assertEqual(job.data["items"][0]["error"], "timeout")
        with patch("studio_library.read_embedded_metadata", return_value=({}, {}, {})) as read:
            job = self.scan()
            self.assertEqual(job.data["items"][0]["error"], "")
            self.assertFalse(job.scan_errors)
            self.scan()
            read.assert_called_once()
        job.data["items"][0]["inspected"] = 3
        job.save()
        xmp = {"Xmp.dc.title": "Red", "Xmp.dc.subject": ["photo"]}
        with patch("studio_library.read_embedded_metadata", return_value=({}, {}, xmp)):
            self.assertEqual(self.scan().data["items"][0]["metadata"]["title"], "Red")

    def test_one_unreadable_source_keeps_its_draft_and_other_files_open(self):
        job = self.scan()
        ident = job.data["items"][0]["id"]
        edit_fields(job, [ident], {"title": "My draft"})
        other = self.folder / "other.jpg"
        Image.new("RGB", (12, 12)).save(other)

        def verify(path):
            if path == self.photo:
                raise PermissionError("locked")
            return source_signature(path)

        with patch("studio_library.source_signature", side_effect=verify):
            locked = self.scan()
        self.assertEqual(locked.scan_errors, [("photo.jpg", "locked")])
        self.assertEqual([row["source"] for row in locked.data["items"]], [str(other)])
        self.assertEqual(locked.data["inactive_items"][0]["draft"]["title"], "My draft")
        restored = self.scan()
        self.assertEqual(restored.data["items"][1]["id"], ident)
        self.assertEqual(restored.data["items"][1]["draft"]["title"], "My draft")
        self.assertFalse(restored.scan_errors)

    def test_denied_directory_entry_does_not_block_scan(self):
        other = self.folder / "other.jpg"
        Image.new("RGB", (12, 12)).save(other)
        for operation in ("is_symlink", "is_file"):
            original = getattr(Path, operation)

            def denied(path):
                if path == self.photo:
                    raise PermissionError("locked")
                return original(path)

            with self.subTest(operation=operation), patch.object(Path, operation, denied):
                job = self.scan()
                self.assertEqual(job.scan_errors, [("photo.jpg", "locked")])
                self.assertEqual([row["source"] for row in job.data["items"]], [str(other)])
        self.assertEqual(len(self.scan().data["items"]), 2)

    def test_partial_and_bulk_edits_require_iptc_choice(self):
        run_tool(["-overwrite_original", "-charset", "IPTC=Latin2", "-IPTC:ObjectName=Plzeň",
                  "-IPTC:Keywords=city", str(self.photo)])
        Image.new("RGB", (12, 12)).save(self.folder / "a.jpg")
        job = self.scan()
        first, ambiguous = job.data["items"]
        for ids in ([ambiguous["id"]], [first["id"], ambiguous["id"]]):
            with self.assertRaisesRegex(ValueError, "IPTC"):
                edit_fields(job, ids, {"description": "Trip"})
        self.assertFalse(first.get("draft"))
        self.assertTrue(self.scan().data["items"][1]["ambiguous_iptc"])
        job = self.scan(iptc_choice=(ambiguous["id"], "cp1250"))
        edit_fields(job, [ambiguous["id"]], {"description": "Trip"})
        self.assertEqual(self.scan().data["items"][1]["metadata"],
                         {"title": "Plzeň", "description": "Trip", "keywords": ["city"]})

    def test_external_change_with_same_size_and_time_is_offered_again(self):
        external = self.root / "external.bmp"
        Image.new("RGB", (10, 10), "red").save(external)
        alias = self.folder / "alias.bmp"

        def scan(folder, extensions, *, external_links, scan_errors):
            external_links[alias] = external
            return list(folder.glob("*.bmp"))

        with patch("studio_library.library_image_files", side_effect=scan):
            job = self.scan()
            import_link_copy(job, job.link_issues[0], replacement=external)
            self.assertFalse(self.scan().link_issues)
            # Simulate the old two-number link signature, then migrate it.
            job.data["items"][0]["link_signature"] = job.data["items"][0]["link_signature"][:2]
            job.save()
            job = self.scan()
            self.assertFalse(job.link_issues)
            self.assertEqual(len(job.data["items"][0]["link_signature"]), 3)
            stamp = external.stat().st_mtime_ns
            os.utime(external, ns=(stamp, stamp + 1_000_000_000))
            self.assertFalse(self.scan().link_issues)
            for color in ("blue", "green"):
                Image.new("RGB", (10, 10), color).save(external)
                os.utime(external, ns=(stamp, stamp))
                job = self.scan()
                self.assertEqual(job.link_issues, [(alias, external, None)])
                discard_link_issue(job, job.link_issues[0])
                self.assertFalse(self.scan().link_issues)

    def test_iptc_limit_preserves_xmp_and_verifies_before_replace(self):
        words = ["á" * 50, "a" * 63 + "č", "řeřicha"]
        self.assertEqual(iptc_text(words[1]), "a" * 63)
        tags = stock_tags("Title", "Description", words)
        write_embedded_metadata(self.photo, **tags)
        _, iptc, xmp = read_embedded_metadata(self.photo)
        self.assertEqual(iptc["Iptc.Application2.Keywords"], ["á" * 32, "a" * 63, "řeřicha"])
        self.assertEqual(xmp["Xmp.dc.subject"], words)
        before = self.photo.read_bytes()
        with patch("embedded_metadata._read_record", return_value={}), self.assertRaisesRegex(ValueError, "IPTC"):
            write_embedded_metadata(self.photo, **stock_tags("Changed", "", words))
        self.assertEqual(self.photo.read_bytes(), before)

    def test_cancel_long_keyword_warning_prevents_export(self):
        row = {"source": str(self.photo), "done": True, "metadata": {"keywords": ["á" * 33]}}
        app = SimpleNamespace(batch_queue=Mock())
        workspace = SimpleNamespace(app=app, tree=Mock(), busy=False, rows={"id": row},
                                    settle_edits=lambda: True, tr=lambda cs, en: en)
        workspace.tree.selection.return_value = ("id",)
        with patch("studio_ui.messagebox.askyesno", return_value=False) as confirm:
            StudioWorkspace.export(workspace)
        self.assertIn("64 bytes", confirm.call_args.args[1])
        self.assertIn(self.photo.name, confirm.call_args.args[1])
        app.batch_queue.export.assert_not_called()
