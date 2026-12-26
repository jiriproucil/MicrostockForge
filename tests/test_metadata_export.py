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
from embedded_metadata import read_embedded_metadata, run_tool
from gallery_ui import ThumbnailGallery
from microstock_utils import IMAGE_EXTENSIONS
from studio_library import edit_fields, open_library


class MetadataExportTests(unittest.TestCase):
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
