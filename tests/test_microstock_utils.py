import json
import tempfile
import unittest
from pathlib import Path

from microstock_utils import (
    parse_metadata_response,
    read_embedded_metadata,
    safe_output_path,
    write_embedded_metadata,
)


class FakeImageData:
    """Minimal pyexiv2.ImageData replacement for path-independent tests."""

    instances = []

    def __init__(self, payload):
        self.payload = payload
        self.exif = {"Exif.Image.Artist": "Original author"}
        self.iptc = {"Iptc.Application2.Keywords": ["original"]}
        self.xmp = {"Xmp.dc.title": {"x-default": "Original title"}}
        self.closed = False
        type(self).instances.append(self)

    def read_exif(self):
        return self.exif.copy()

    def read_iptc(self):
        return self.iptc.copy()

    def read_xmp(self):
        return self.xmp.copy()

    def modify_exif(self, data):
        self.exif.update(data)

    def modify_iptc(self, data):
        self.iptc.update(data)

    def modify_xmp(self, data):
        self.xmp.update(data)

    def get_bytes(self):
        return b"image-with-updated-metadata"

    def close(self):
        self.closed = True


class SafeOutputPathTests(unittest.TestCase):
    def test_first_output_uses_clean_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "My photo.png"
            source.touch()
            self.assertEqual(safe_output_path(source).name, "My_photo.jpg")

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "photo.png"
            source.touch()
            output_dir = Path(tmp) / "JPG-v3"
            output_dir.mkdir()
            (output_dir / "photo.jpg").touch()
            (output_dir / "photo__png.jpg").touch()
            self.assertEqual(safe_output_path(source).name, "photo__png_2.jpg")


class MetadataParserTests(unittest.TestCase):
    def test_json_response(self):
        raw = json.dumps(
            {
                "title": "Mountain sunrise",
                "description": "Golden light over an alpine landscape.",
                "keywords": ["mountain", "sunrise", "Mountain"],
            }
        )
        title, description, keywords = parse_metadata_response(raw)
        self.assertEqual(title, "Mountain sunrise")
        self.assertIn("alpine", description)
        self.assertEqual(keywords, ["mountain", "sunrise"])

    def test_json_surrounded_by_thinking_text(self):
        raw = (
            "<think>I should identify only visible facts.</think>\n"
            '{"title":"Red fox","description":"A red fox in snow.",'
            '"keywords":["fox","snow","wildlife"]}\nDone.'
        )
        title, description, keywords = parse_metadata_response(raw)
        self.assertEqual(title, "Red fox")
        self.assertEqual(description, "A red fox in snow.")
        self.assertEqual(keywords, ["fox", "snow", "wildlife"])

    def test_legacy_single_line_response(self):
        raw = "Title: City night Description: Neon street Keywords: city, night, neon"
        title, description, keywords = parse_metadata_response(raw)
        self.assertEqual(title, "City night")
        self.assertEqual(description, "Neon street")
        self.assertEqual(keywords, ["city", "night", "neon"])


class EmbeddedMetadataTests(unittest.TestCase):
    def setUp(self):
        FakeImageData.instances.clear()

    def test_reads_metadata_from_unicode_windows_style_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "Ai obrázky" / "Nová složka" / "obrázek.jpg"
            image_path.parent.mkdir(parents=True)
            image_path.write_bytes(b"jpeg-data")

            exif, iptc, xmp = read_embedded_metadata(
                image_path,
                image_data_factory=FakeImageData,
            )

            self.assertEqual(exif["Exif.Image.Artist"], "Original author")
            self.assertEqual(iptc["Iptc.Application2.Keywords"], ["original"])
            self.assertEqual(xmp["Xmp.dc.title"]["x-default"], "Original title")
            self.assertEqual(FakeImageData.instances[0].payload, b"jpeg-data")
            self.assertTrue(FakeImageData.instances[0].closed)

    def test_writes_metadata_atomically_to_unicode_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "Ai obrázky" / "Nová složka" / "obrázek.jpg"
            image_path.parent.mkdir(parents=True)
            image_path.write_bytes(b"original-jpeg")

            write_embedded_metadata(
                image_path,
                exif_data={"Exif.Image.ImageDescription": "Český popis"},
                iptc_data={"Iptc.Application2.Keywords": ["obrázek", "příroda"]},
                xmp_data={"Xmp.dc.title": {"x-default": "Český název"}},
                image_data_factory=FakeImageData,
            )

            instance = FakeImageData.instances[0]
            self.assertEqual(image_path.read_bytes(), b"image-with-updated-metadata")
            self.assertEqual(instance.exif["Exif.Image.ImageDescription"], "Český popis")
            self.assertEqual(instance.iptc["Iptc.Application2.Keywords"], ["obrázek", "příroda"])
            self.assertEqual(instance.xmp["Xmp.dc.title"]["x-default"], "Český název")
            self.assertTrue(instance.closed)
            self.assertEqual(list(image_path.parent.glob("*.metadata.tmp")), [])

    def test_failed_metadata_update_preserves_original_file(self):
        class FailingImageData(FakeImageData):
            def modify_exif(self, data):
                raise RuntimeError("simulated Exiv2 failure")

        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "Nová složka" / "obrázek.jpg"
            image_path.parent.mkdir(parents=True)
            image_path.write_bytes(b"original-jpeg")

            with self.assertRaisesRegex(RuntimeError, "simulated Exiv2 failure"):
                write_embedded_metadata(
                    image_path,
                    exif_data={"Exif.Image.ImageDescription": "description"},
                    image_data_factory=FailingImageData,
                )

            self.assertEqual(image_path.read_bytes(), b"original-jpeg")
            self.assertTrue(FailingImageData.instances[-1].closed)
            self.assertEqual(list(image_path.parent.glob("*.metadata.tmp")), [])


if __name__ == "__main__":
    unittest.main()
