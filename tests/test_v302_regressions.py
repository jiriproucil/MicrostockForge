"""Regression checks for the library, UI sync, EXIF sanitization and device fixes in 3.0.2."""
import csv
import sys
import tempfile
import threading
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image, ImageCms
import pyexiv2

from app import FinalStockAIEnhancerApp as Studio
from batch_queue import BatchQueue
from microstock_utils import read_embedded_metadata, sanitize_converted_metadata, write_embedded_metadata
from offline_image_generator import DeviceUnavailableError
from studio_library import discard_link_issue, edit_fields, import_link_copy, open_library


class StudioV302RegressionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.worker = SimpleNamespace(log=Mock(), stop_event=threading.Event())
        self.worker.load_image_path = lambda path: Studio.load_image_path(self.worker, path)

    def test_recovered_ai_link_metadata_exports_without_type_error(self):
        library = self.folder / "library"
        library.mkdir()
        external = self.folder / "external_ai.jpg"
        Image.new("RGB", (48, 32), "green").save(external)
        job = open_library(library, {".jpg"})
        job.data["unavailable_link_items"] = [{
            "id": "ai-row",
            "source": str(external),
            "fingerprint": [external.stat().st_size, external.stat().st_mtime_ns],
            "output": None,
            "target": None,
            "done": True,
            "status": "review",
            "error": "",
            "manual": False,
            "metadata": {"title": "AI Generated Title", "description": "Desc", "keywords": ["green", "nature"]},
        }]
        job.save()
        job = open_library(library, {".jpg"})
        target = import_link_copy(job, job.link_issues[0])
        reopened = open_library(library, {".jpg"})
        row, = reopened.data["items"]
        self.assertTrue(row["manual"])
        paths = reopened.export([row["id"]])
        self.assertEqual(len(paths), 2)
        self.assertEqual(reopened.export_errors, [])
        exported_jpg = Path(reopened.data["items"][0]["output"])
        self.assertTrue(exported_jpg.is_file())
        self.assertEqual(read_embedded_metadata(exported_jpg)[1]["Iptc.Application2.ObjectName"], "AI Generated Title")
        self.assertEqual(target.parent, library)

    def test_export_reports_missing_output_cleanly_when_row_has_none_output(self):
        source = self.folder / "photo.jpg"
        Image.new("RGB", (32, 32)).save(source)
        job = BatchQueue.create(self.folder, {"mode": "2"}, [source])
        job.data["items"][0].update(
            done=True, status="review", manual=False, output=None,
            metadata={"title": "Title", "description": "", "keywords": ["tag"]},
        )
        job.save()
        with self.assertRaises(FileNotFoundError):
            job.export()
        self.assertEqual(job.export_errors[0][0], "photo.jpg")

    def test_export_counts_published_rows_and_explains_each_skipped_selection(self):
        for name in ("draft", "failed", "ready"):
            Image.new("RGB", (32, 24)).save(self.folder / (name + ".jpg"))
        job = open_library(self.folder, {".jpg"})
        draft, failed, ready = job.data["items"]
        ids = [draft["id"], failed["id"], ready["id"]]
        edit_fields(job, ids[1:], {"title": "Fruit", "keywords": "apple"})
        job.update(failed, done=False, status="failed", error="MPS is unavailable")
        paths = job.export(ids)
        self.assertEqual(job.exported_count, 1)
        self.assertEqual(set(dict(job.export_errors)), {"draft.jpg", "failed.jpg"})
        self.assertIn("keywords", dict(job.export_errors)["draft.jpg"])
        self.assertEqual(dict(job.export_errors)["failed.jpg"], "MPS is unavailable")
        self.assertEqual(len(paths), 2)
        for path in paths:
            with path.open(encoding="utf-8", newline="") as stream:
                self.assertEqual([row[0] for row in list(csv.reader(stream))[1:]], ["ready.jpg"])
        self.assertEqual([p.name for p in paths[0].parent.glob("*.jpg")], ["ready.jpg"])
        with self.assertRaises(ValueError):
            job.export(ids[:2])
        self.assertEqual(job.exported_count, 0)
        self.assertEqual(set(dict(job.export_errors)), {"draft.jpg", "failed.jpg"})
        self.assertEqual(len(list(paths[0].parent.glob("*.csv"))), 2)

    def test_local_replacement_reuses_unedited_file_without_duplicating(self):
        moved = self.folder / "moved.jpg"
        Image.new("RGB", (24, 24), "red").save(moved)
        job = open_library(self.folder, {".jpg"})
        fields = {"title": "Restored title", "description": "D", "keywords": ["red"]}
        job.data["unavailable_link_items"] = [{
            "id": "old",
            "source": str(self.folder.parent / "missing.jpg"),
            "fingerprint": [1, 2],
            "manual": True,
            "metadata": fields,
        }]
        job.save()
        job = open_library(self.folder, {".jpg"})
        target = import_link_copy(job, job.link_issues[0], moved)
        self.assertEqual(target, moved.resolve())
        self.assertEqual(list(self.folder.glob("*.jpg")), [moved])
        reopened = open_library(self.folder, {".jpg"})
        self.assertEqual(len(reopened.data["items"]), 1)
        self.assertEqual(reopened.data["items"][0]["metadata"], fields)

    def test_local_replacement_with_existing_edits_creates_separate_copy(self):
        edited = self.folder / "edited.jpg"
        Image.new("RGB", (24, 24), "blue").save(edited)
        job = open_library(self.folder, {".jpg"})
        edit_fields(job, {job.data["items"][0]["id"]}, {"title": "Keep local edit"})
        job.data["unavailable_link_items"] = [{
            "id": "old",
            "source": str(self.folder.parent / "missing.jpg"),
            "fingerprint": [1, 2],
            "manual": True,
            "metadata": {"title": "Archived", "description": "", "keywords": ["blue"]},
        }]
        job.save()
        job = open_library(self.folder, {".jpg"})
        target = import_link_copy(job, job.link_issues[0], edited)
        self.assertNotEqual(target, edited.resolve())
        self.assertEqual(len(list(self.folder.glob("*.jpg"))), 2)
        rows = {Path(i["source"]): i for i in open_library(self.folder, {".jpg"}).data["items"]}
        self.assertEqual(rows[edited.resolve()]["draft"]["title"], "Keep local edit")
        self.assertEqual(rows[target]["metadata"]["title"], "Archived")

    def test_discard_link_issue_removes_archived_and_suppresses_external_symlink(self):
        library = self.folder / "lib"
        library.mkdir()
        external = self.folder / "ext.jpg"
        Image.new("RGB", (16, 16)).save(external)
        alias = library / "alias.jpg"
        alias.touch()
        resolve = Path.resolve
        is_symlink = Path.is_symlink
        with patch.object(Path, "is_symlink", lambda p: p == alias or is_symlink(p)), \
             patch.object(Path, "resolve", lambda p, *a, **kw: external if p == alias else resolve(p, *a, **kw)):
            job = open_library(library, {".jpg"})
            job.data["unavailable_link_items"] = [{
                "source": str(self.folder / "gone.jpg"), "fingerprint": [1, 1],
                "draft": {"title": "Gone", "description": "", "keywords": []},
            }]
            job.save()
            job = open_library(library, {".jpg"})
            self.assertEqual(len(job.link_issues), 2)
            for issue in list(job.link_issues):
                discard_link_issue(job, issue)
            reopened = open_library(library, {".jpg"})
            self.assertEqual(reopened.link_issues, [])
            Image.new("RGB", (32, 16)).save(external)
            self.assertEqual(len(open_library(library, {".jpg"}).link_issues), 1)

    def test_reusing_an_imported_photo_for_another_link_preserves_both_origins(self):
        library = self.folder / "library"
        library.mkdir()
        original = self.folder / "first.jpg"
        Image.new("RGB", (24, 24)).save(original)
        alias = library / "alias.jpg"
        try:
            alias.symlink_to(original)
        except OSError:
            # Windows may restrict symlink creation. Only substitute lookups for this alias.
            alias.touch()
            real_resolve = Path.resolve
            real_is_symlink = Path.is_symlink
            for mock in (patch.object(Path, "is_symlink", lambda p: p == alias or real_is_symlink(p)),
                         patch.object(Path, "resolve", lambda p, *a, **kw:
                                      original if p == alias else real_resolve(p, *a, **kw))):
                mock.start()
                self.addCleanup(mock.stop)
        job = open_library(library, {".jpg"})
        first = import_link_copy(job, job.link_issues[0])
        other = self.folder / "missing.jpg"
        fields = {"title": "Second title", "description": "", "keywords": ["sample"]}
        job.data["unavailable_link_items"] = [{"source": str(other), "fingerprint": [1, 2], "metadata": fields}]
        job.save()
        job = open_library(library, {".jpg"})
        issue, = job.link_issues
        second = import_link_copy(job, issue, replacement=first)
        self.assertNotEqual(first, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        reopened = open_library(library, {".jpg"})
        self.assertFalse(reopened.link_issues)
        rows = {Path(i["source"]): i for i in reopened.data["items"]}
        self.assertEqual(rows[first]["link_origin"], str(original))
        self.assertIsNone(rows[first]["metadata"])
        self.assertEqual(rows[second]["link_origin"], str(other))
        self.assertEqual(rows[second]["metadata"], fields)

    def test_lab_tiff_conversion_embeds_only_the_output_rgb_profile(self):
        source = self.folder / "scan.tif"
        lab = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB"))
        Image.new("LAB", (32, 24)).save(source, icc_profile=lab.tobytes())
        self.assertIn("Exif.Image.InterColorProfile", read_embedded_metadata(source)[0])
        target = Studio.gui_process_image_ai(self.worker, source, False, None, None)
        with Image.open(target) as image:
            profile = ImageCms.ImageCmsProfile(BytesIO(image.info["icc_profile"]))
            self.assertEqual((image.mode, profile.profile.xcolor_space.strip()), ("RGB", "RGB"))
        self.assertNotIn("Exif.Image.InterColorProfile", read_embedded_metadata(target)[0])

    def test_converted_jpeg_strips_tiff_structure_and_stale_thumbnail_orientation(self):
        tif = self.folder / "scan.tif"
        Image.new("RGBA", (64, 48), (200, 100, 50, 128)).save(tif, "TIFF", compression="tiff_deflate")
        write_embedded_metadata(
            tif,
            exif_data={"Exif.Image.Artist": "Studio", "Exif.Image.Copyright": "(c) 2026"},
            xmp_data={"Xmp.dc.title": "Cutout", "Xmp.tiff.Compression": "8", "Xmp.tiff.BitsPerSample": "8 8 8 8"},
        )
        jpg_from_tif = Studio.gui_process_image_ai(self.worker, tif, False, None, None)
        exif, _, xmp = read_embedded_metadata(jpg_from_tif)
        self.assertEqual(exif["Exif.Image.Artist"], "Studio")
        self.assertEqual(exif["Exif.Image.Copyright"], "(c) 2026")
        self.assertEqual(exif["Exif.Image.XResolution"], "300/1")
        for forbidden in ("BitsPerSample", "Compression", "PhotometricInterpretation",
                          "PlanarConfiguration", "SamplesPerPixel", "StripOffsets", "XMLPacket"):
            self.assertNotIn("Exif.Image." + forbidden, exif)
            self.assertNotIn("Xmp.tiff." + forbidden, xmp)

        portrait = self.folder / "portrait.jpg"
        exif_obj = Image.Exif()
        exif_obj[274] = 6
        Image.new("RGB", (80, 60), "blue").save(portrait, "JPEG", exif=exif_obj)
        with pyexiv2.ImageData(portrait.read_bytes()) as imd:
            imd.modify_exif({"Exif.Thumbnail.Orientation": "6", "Exif.Image.Artist": "Camera"})
            portrait.write_bytes(imd.get_bytes())
        with patch("app.stability_upscale", side_effect=lambda img, **_: img.resize((120, 160))):
            upscaled = Studio.gui_process_image_ai(
                self.worker, portrait, True, None, None,
                online_upscale_options={"model": "fast", "api_key": "k"},
            )
        up_exif, _, _ = read_embedded_metadata(upscaled)
        self.assertEqual(up_exif["Exif.Image.Orientation"], "1")
        self.assertEqual(up_exif["Exif.Image.Artist"], "Camera")
        self.assertFalse(any(k.startswith("Exif.Thumbnail.") for k in up_exif))

    def test_sanitize_converted_metadata_drops_subimage_and_raw_tags(self):
        exif, xmp = sanitize_converted_metadata(
            {
                "Exif.Image.Make": "Canon",
                "Exif.Image.DNGVersion": "1 4 0 0",
                "Exif.Image.CFAPattern": "0 2 0 1 1 2",
                "Exif.SubImage1.StripOffsets": "1024",
                "Exif.Thumbnail.Orientation": "6",
                "Exif.Photo.PixelXDimension": "100",
                "Exif.Photo.PixelYDimension": "50",
            },
            {"Xmp.exif.PixelXDimension": "100", "Xmp.tiff.SamplesPerPixel": "4"},
            (400, 200),
        )
        self.assertEqual(exif, {
            "Exif.Image.Make": "Canon",
            "Exif.Photo.PixelXDimension": "400",
            "Exif.Photo.PixelYDimension": "200",
        })
        self.assertEqual(xmp, {"Xmp.exif.PixelXDimension": "400"})

    def test_upscale_engine_rejects_unavailable_cuda_and_mps_with_non_retryable_error(self):
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        )
        runtime = SimpleNamespace(torch=fake_torch, RealESRGANer=Mock(), RRDBNet=Mock(),
                                  SRVGGNetCompact=Mock(), GFPGANer=Mock())
        dummy = SimpleNamespace(log=Mock(), stop_event=threading.Event(), t=lambda k: k)
        with patch.dict(sys.modules, {"upscale_runtime": runtime}):
            for choice in ("CUDA (Nvidia GPU)", "MPS (Apple)"):
                with self.subTest(choice=choice):
                    with self.assertRaises(DeviceUnavailableError) as ctx:
                        Studio._load_upscale_engines(dummy, {"compute_engine": choice, "tile_size": "256",
                                                             "face_fix_weight": 0}, "RealESRGAN_x2plus")
                    self.assertFalse(ctx.exception.retryable)


if __name__ == "__main__":
    unittest.main()
