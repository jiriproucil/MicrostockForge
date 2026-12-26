import json
import tempfile
import unittest
from pathlib import Path

from microstock_utils import parse_metadata_response, safe_output_path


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
            output_dir = Path(tmp) / "JPG"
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

    def test_legacy_single_line_response(self):
        raw = "Title: City night Description: Neon street Keywords: city, night, neon"
        title, description, keywords = parse_metadata_response(raw)
        self.assertEqual(title, "City night")
        self.assertEqual(description, "Neon street")
        self.assertEqual(keywords, ["city", "night", "neon"])


if __name__ == "__main__":
    unittest.main()
