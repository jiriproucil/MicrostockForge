import tempfile
import unittest
from pathlib import Path

from offline_image_generator import (
    choose_device,
    prompt_slug,
    unique_output_path,
    validate_dimensions,
)


class OfflineImageGeneratorHelpersTests(unittest.TestCase):
    def test_auto_device_priority(self):
        self.assertEqual(choose_device("auto", cuda_available=True, mps_available=True), "cuda")
        self.assertEqual(choose_device("auto", cuda_available=False, mps_available=True), "mps")
        self.assertEqual(choose_device("auto", cuda_available=False, mps_available=False), "cpu")

    def test_unavailable_requested_accelerator_is_rejected(self):
        with self.assertRaises(RuntimeError):
            choose_device("cuda", cuda_available=False, mps_available=False)
        with self.assertRaises(RuntimeError):
            choose_device("mps", cuda_available=False, mps_available=False)

    def test_dimensions_are_bounded_and_divisible_by_eight(self):
        self.assertEqual(validate_dimensions(1024, 768), (1024, 768))
        with self.assertRaises(ValueError):
            validate_dimensions(1000, 777)
        with self.assertRaises(ValueError):
            validate_dimensions(4096, 4096)

    def test_output_names_are_portable_and_never_overwrite(self):
        self.assertEqual(prompt_slug("  Red fox, winter!  "), "red_fox_winter")
        with tempfile.TemporaryDirectory() as directory:
            first = unique_output_path(directory, "Red fox")
            first.touch()
            second = unique_output_path(directory, "Red fox")
            self.assertNotEqual(first, second)
            self.assertEqual(second.parent, Path(directory))


if __name__ == "__main__":
    unittest.main()
