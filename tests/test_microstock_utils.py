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

    def test_empty_label_does_not_consume_the_following_field(self):
        for raw in ("Title:\nKeywords: forest, fox", "Title:  Description: Fox Keywords: fox",
                    "Subtitle: Not a title Keywords: fox"):
            with self.subTest(raw=raw):
                self.assertEqual(parse_metadata_response(raw), ("", "", []))
        raw = "Title: Valley\nDescription:\nKeywords: - sun, sun, sky"
        self.assertEqual(parse_metadata_response(raw), ("Valley", "", ["sun", "sky"]))


class EmbeddedMetadataTests(unittest.TestCase):
    def test_roundtrip_and_atomic_failure_in_unicode_folder(self):
        from PIL import Image
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "Nová složka" / "obrázek.jpg"
            image_path.parent.mkdir()
            Image.new("RGB", (20, 32)).save(image_path)
            write_embedded_metadata(image_path, exif_data={"Exif.Image.XPTitle": "Český název"},
                                    iptc_data={"Iptc.Application2.Keywords": ["obrázek", "příroda"]},
                                    xmp_data={"Xmp.dc.title": "Český název"})
            exif, iptc, xmp = read_embedded_metadata(image_path)
            self.assertEqual(exif["Exif.Image.XPTitle"], "Český název")
            self.assertEqual(iptc["Iptc.Application2.Keywords"], ["obrázek", "příroda"])
            self.assertEqual(xmp["Xmp.dc.title"], "Český název")
            before = image_path.read_bytes()
            with patch("embedded_metadata.run_tool", side_effect=RuntimeError("write failed")):
                with self.assertRaises(RuntimeError):
                    write_embedded_metadata(image_path, exif_data={"Exif.Image.XPTitle": "Test"})
            self.assertEqual(image_path.read_bytes(), before)
            self.assertEqual(list(image_path.parent.iterdir()), [image_path])


if __name__ == "__main__":
    unittest.main()
