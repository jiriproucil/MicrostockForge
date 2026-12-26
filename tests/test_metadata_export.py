"""Exercise the same library actions and output files as a manual stock export."""
import csv
import hashlib
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image, ImageCms

from app import FinalStockAIEnhancerApp as Studio
from embedded_metadata import read_embedded_metadata, run_tool, stock_tags, write_embedded_metadata
from gallery_ui import ThumbnailGallery
from microstock_utils import IMAGE_EXTENSIONS
from studio_library import edit_fields, open_library


class MetadataExportTests(unittest.TestCase):
    def test_windows_1250_import_migration_and_utf8_export(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "legacy.jpg"
            Image.new("RGB", (20, 20)).save(path)
            run_tool(["-overwrite_original", "-charset", "IPTC=Latin2", "-IPTC:By-line=Jiří Novák",
                      "-IPTC:City=Plzeň", "-IPTC:ObjectName=Příliš žluťoučký kůň", "-IPTC:Keywords=kůň", str(path)])
            original = path.read_bytes()
            job = open_library(work, IMAGE_EXTENSIONS)
            item, = job.data["items"]
            correct = item["metadata"]
            self.assertEqual(correct["title"], "Příliš žluťoučký kůň")
            legacy = read_embedded_metadata(path, legacy_iptc=True)[1]
            old = dict(correct, title=legacy["Iptc.Application2.ObjectName"], keywords=[legacy["Iptc.Application2.Keywords"]])
            self.assertNotEqual(old, correct)
            item.update(metadata=old, inspected=2)
            job.save()
            job = open_library(work, IMAGE_EXTENSIONS)
            self.assertEqual(job.data["items"][0]["metadata"], correct)
            item = job.data["items"][0]
            item.update(metadata=dict(old, title="Ruční úprava"), inspected=2)
            job.save()
            job = open_library(work, IMAGE_EXTENSIONS)
            self.assertEqual(job.data["items"][0]["metadata"]["title"], "Ruční úprava")
            edit_fields(job, [item["id"]], {"keywords": "kůň"})
            job.export()
            out = job.data["items"][0]["output"]
            iptc = read_embedded_metadata(out)[1]
            self.assertEqual(iptc["Iptc.Application2.By-line"], "Jiří Novák")
            self.assertEqual(iptc["Iptc.Application2.City"], "Plzeň")
            self.assertIn(b"UTF8", run_tool(["-s3", "-IPTC:CodedCharacterSet", out]))
            self.assertEqual(path.read_bytes(), original)

    def test_ambiguous_author_survives_ascii_edits_and_explicit_charset(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "western.jpg"
            Image.new("RGB", (20, 20)).save(path)
            run_tool(["-overwrite_original", "-charset", "IPTC=Latin", "-IPTC:By-line=Søren", str(path)])
            write_embedded_metadata(path, **stock_tags("Sea", "", ["sea"]))
            self.assertEqual(read_embedded_metadata(path)[1]["Iptc.Application2.By-line"], "Søren")
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "Windows-1252"):
                write_embedded_metadata(path, **stock_tags("Řeka", "", ["voda"]))
            self.assertEqual(path.read_bytes(), before)
            write_embedded_metadata(path, **stock_tags("Řeka", "", ["voda"]), iptc_charset="cp1252")
            self.assertEqual(read_embedded_metadata(path)[1]["Iptc.Application2.By-line"], "Søren")

    def test_charset_choice_is_saved_for_only_the_selected_photo(self):
        with tempfile.TemporaryDirectory() as work:
            for name in ("east.jpg", "west.jpg"):
                path = Path(work) / name
                Image.new("RGB", (20, 20)).save(path)
                run_tool(["-overwrite_original", "-charset", "IPTC=Latin", "-IPTC:ObjectName=Plzeò",
                          "-IPTC:Keywords=city", str(path)])
            east, west = open_library(work, IMAGE_EXTENSIONS).data["items"]
            self.assertTrue(east["ambiguous_iptc"] and west["ambiguous_iptc"])
            self.assertFalse(east["metadata"])
            open_library(work, IMAGE_EXTENSIONS, iptc_choice=(east["id"], "cp1250"))
            job = open_library(work, IMAGE_EXTENSIONS)
            east, west = job.data["items"]
            self.assertEqual(east["metadata"]["title"], "Plzeň")
            self.assertTrue(west["ambiguous_iptc"])
            job.export([east["id"]])
            self.assertEqual(read_embedded_metadata(east["output"])[1]["Iptc.Application2.ObjectName"], "Plzeň")

    def test_cmyk_jpeg_in_the_studio_queue_and_existing_export(self):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "scan.jpg"
            exif = Image.Exif()
            exif[315] = "Studio"
            Image.new("CMYK", (25, 30), (0, 255, 255, 0)).save(source, exif=exif)
            original = source.read_bytes()
            worker = SimpleNamespace(log=Mock(), load_image_path=Image.open)
            gui_copy = Studio.gui_process_image_ai(worker, source, False, None, None)
            job = open_library(work, IMAGE_EXTENSIONS)
            ident = job.data["items"][0]["id"]
            edit_fields(job, [ident], {"title": "Scan", "keywords": "red"})
            job.export()
            output = Path(job.data["items"][0]["output"])
            for path in (gui_copy, output):
                with Image.open(path) as img:
                    self.assertEqual((img.mode, img.size, img.getexif()[315]), ("RGB", (25, 30), "Studio"))
                    self.assertGreater(img.getpixel((1, 1))[0], 240)
            output.write_bytes(original)  # Previous versions made a byte-for-byte CMYK copy.
            job.export()
            with Image.open(output) as img:
                self.assertEqual(img.mode, "RGB")
            self.assertEqual(source.read_bytes(), original)

    def test_jpeg_and_rotated_heic_with_czech_metadata_and_one_bad_file(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work) / "Česká příroda"
            folder.mkdir()
            jpg, heic, broken = [folder / name for name in ("řeka.jpg", "kůň.heic", "vadný.png")]
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            Image.new("RGB", (96, 64), "green").save(jpg, icc_profile=profile)
            heic.write_bytes((Path(__file__).parent / "fixtures" / "container.heic").read_bytes())
            with Image.open(heic) as photo:
                heic_profile = photo.info["icc_profile"]
            for photo in (jpg, heic):
                run_tool(["-overwrite_original", "-XMP-dc:Title=Původní", "-XMP-dc:Title-fr=Rivière",
                          "-XMP-dc:Subject=voda", "-IFD0:Artist=Foto Studio", str(photo)])
            run_tool(["-overwrite_original", "-charset", "IPTC=UTF8", "-IPTC:By-line=Jiří",
                      "-IPTC:Keywords=původní", str(jpg)])
            # An unrelated private application segment must survive ordinary export.
            original = jpg.read_bytes()
            jpg.write_bytes(original[:2] + b"\xff\xef\x00\x0cMSF-marker" + original[2:])
            broken.write_bytes(b"damaged")
            sources = [jpg, heic, broken]
            def hashes():
                return [hashlib.sha256(path.read_bytes()).digest() for path in sources]
            original_hashes = hashes()
            self.assertEqual(read_embedded_metadata(jpg)[1]["Iptc.Application2.Keywords"], "původní")
            job = open_library(folder, IMAGE_EXTENSIONS)
            self.assertEqual(len(job.data["items"]), 3)
            for item in job.data["items"]:
                if Path(item["source"]) != broken:
                    self.assertEqual(item["metadata"]["title"], "Původní")
            preview = ThumbnailGallery.preview_image(heic, (128, 128))
            self.assertEqual(preview.size, (64, 96))
            self.assertGreater(preview.getpixel((32, 12))[0], 220)
            title, desc, words = "Žluťoučký kůň", "Příběh u řeky.", ["příroda", "kůň", "voda"]
            ids = {i["id"] for i in job.data["items"]}
            edit_fields(job, ids, {"title": title, "description": desc, "keywords": ", ".join(words)})
            job = open_library(folder, IMAGE_EXTENSIONS)
            for item in job.data["items"]:
                self.assertEqual(item["metadata"], {"title": title, "description": desc, "keywords": words})
            self.assertEqual(hashes(), original_hashes)
            worker = SimpleNamespace(log=Mock(), stop_event=threading.Event())
            worker.load_image_path = lambda path: Studio.load_image_path(worker, path)
            paths = job.export(ids, lambda source, target: Studio.gui_process_image_ai(
                worker, source, False, None, None, output_path=target))
            self.assertEqual([name for name, _ in job.export_errors], [broken.name])
            self.assertEqual(job.exported_count, 2)
            names = set()
            for item in job.data["items"]:
                if item["status"] != "exported":
                    continue
                out = Path(item["output"])
                names.add(out.name)
                self.assertEqual(out.parent, folder / "JPG-v3")
                exif, iptc, xmp = read_embedded_metadata(out)
                self.assertEqual([exif["Exif.Image." + k] for k in ("XPTitle", "XPComment", "XPKeywords")],
                                 [title, desc, ", ".join(words)])
                self.assertEqual([iptc["Iptc.Application2." + k] for k in ("ObjectName", "Caption", "Keywords")],
                                 [title, desc, words])
                self.assertEqual(xmp["Xmp.dc.title"], {"x-default": title, "fr": "Rivière"})
                self.assertEqual([xmp["Xmp.dc.description"], xmp["Xmp.dc.subject"]], [desc, words])
                self.assertEqual(exif["Exif.Image.Artist"], "Foto Studio")
                with Image.open(out) as rendered:
                    if Path(item["source"]) == jpg:
                        self.assertEqual(rendered.info["icc_profile"], profile)
                        self.assertEqual(iptc["Iptc.Application2.By-line"], "Jiří")
                        data = out.read_bytes()
                        self.assertIn(b"MSF-marker", data)
                        self.assertEqual(data[data.index(b"\xff\xda"):], original[original.index(b"\xff\xda"):])
                    else:
                        self.assertEqual(rendered.size, (64, 96))
                        self.assertEqual(rendered.getexif().get(274, 1), 1)
                        self.assertEqual(rendered.info["icc_profile"], heic_profile)
            self.assertEqual(len(paths), 2)
            for path in paths:
                with path.open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.reader(stream))[1:]
                self.assertEqual({r[0] for r in rows}, names)
                self.assertTrue(all(r[1] == (title if "adobe_stock" in path.name else desc) for r in rows))
            self.assertEqual(hashes(), original_hashes)
