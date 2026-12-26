"""Exercise the production JPEG and API preview paths without running AI models."""
import base64
import io
import json
import sys
import tempfile
import threading
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image, ImageCms


class HeadlessExportTests(unittest.TestCase):
    def test_raw_copy_develops_full_image_with_camera_white_balance(self):
        from contextlib import nullcontext
        import numpy as np
        from microstock_utils import write_rgb_jpeg_copy

        raw = Mock()
        raw.postprocess.return_value = np.full((12, 20, 3), (240, 40, 20), dtype=np.uint8)
        decoder = SimpleNamespace(imread=Mock(return_value=nullcontext(raw)))
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "photo.NEF"
            source.write_bytes(b"test RAW")
            output = Path(folder) / "copy.tmp"
            with patch.dict(sys.modules, rawpy=decoder), patch("microstock_utils.transfer_metadata") as transfer:
                write_rgb_jpeg_copy(source, output)
            decoder.imread.assert_called_once_with(str(source))
            raw.postprocess.assert_called_once_with(use_camera_wb=True)
            transfer.assert_called_once_with(source, output, (20, 12))
            with Image.open(output) as image:
                self.assertEqual((image.format, image.mode, image.size), ("JPEG", "RGB", (20, 12)))
                self.assertEqual(image.info["dpi"], (300, 300))
                self.assertGreater(image.getpixel((0, 0))[0], 220)
            self.assertEqual(source.read_bytes(), b"test RAW")


class ImageOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app
        cls.module = app
        cls.methods = app.FinalStockAIEnhancerApp

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.worker = SimpleNamespace(log=Mock(), load_image_path=Image.open, stop_event=threading.Event())
        stub = patch.object(self.module, "transfer_metadata")
        stub.start()
        self.addCleanup(stub.stop)

    def convert(self, path):
        return self.methods.gui_process_image_ai(self.worker, path, False, None, None)

    def test_real_image_with_old_temporary_name_survives_success_and_failure(self):
        first = self.folder / ".product.tmp.png"
        second = self.folder / "product.png"
        Image.new("RGB", (16, 12), "red").save(first)
        existing = self.convert(first)
        before = existing.read_bytes()
        second.write_bytes(b"broken image")
        with self.assertRaises(OSError):
            self.convert(second)
        Image.new("RGB", (20, 12), "blue").save(second)
        self.assertEqual(self.convert(second).name, "product.jpg")
        self.assertEqual(existing.read_bytes(), before)
        self.assertEqual({p.name for p in existing.parent.iterdir()}, {".product.tmp.jpg", "product.jpg"})

    def test_icc_profile_survives_conversion_and_size_optimization(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        source = self.folder / "photo.png"
        Image.effect_noise((128, 128), 64).convert("RGB").save(source, icc_profile=profile)
        uncompressed = self.convert(source)
        limit = uncompressed.stat().st_size - 100
        with patch.object(self.module, "MAX_JPEG_BYTES", limit):
            optimized = self.convert(source)
        self.assertLessEqual(optimized.stat().st_size, limit)
        for path in (uncompressed, optimized):
            with Image.open(path) as image:
                self.assertEqual(image.info["icc_profile"], profile)

    def test_non_rgb_profile_is_converted_with_the_pixels(self):
        lab = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB"))
        source = self.folder / "photo.tif"
        Image.new("LAB", (32, 32), (127, 128, 128)).save(source, icc_profile=lab.tobytes())
        with Image.open(self.convert(source)) as image:
            profile = ImageCms.ImageCmsProfile(io.BytesIO(image.info["icc_profile"]))
            self.assertEqual(profile.profile.xcolor_space.strip(), "RGB")
            self.assertEqual(image.mode, "RGB")

    def test_online_preview_physically_rotates_portrait_before_upload(self):
        source = self.folder / "portrait.jpg"
        photo = Image.new("RGB", (120, 60), "blue")
        photo.paste("red", (0, 0, 60, 60))
        exif = Image.Exif()
        exif[274] = 6
        photo.save(source, exif=exif)
        response = Mock(status_code=200)
        response.json.return_value = {"choices": [{"message": {"content": "OK"}}]}
        with patch.object(self.module.requests, "post", return_value=response) as post:
            result = self.methods.gui_analyze_image_core(self.worker, source, "OpenAI", "test", "test")
        self.assertEqual(result, "OK")
        content = post.call_args.kwargs["json"]["messages"][0]["content"]
        data = content[1]["image_url"]["url"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(data))) as preview:
            self.assertEqual(preview.size, (60, 120))
            self.assertEqual(preview.getexif().get(274, 1), 1)
            self.assertGreater(preview.getpixel((30, 15))[0], 220)
            self.assertGreater(preview.getpixel((30, 105))[2], 220)

    def test_load_config_preserves_independent_models_and_interactive_sync(self):
        interp = tk.Tcl()
        config = self.folder / "config.json"
        config.write_text(json.dumps({"upscale_model": "RealESRGAN_x2plus",
                                      "complete_upscale_mode": "Offline",
                                      "complete_upscale_model": "RealESRGAN_x4plus"}), encoding="utf-8")
        class Settings:
            _offline_upscale_models = staticmethod(self.methods._offline_upscale_models)
            def __getattr__(self, key):
                variable = tk.StringVar(master=interp)
                setattr(self, key, variable)
                return variable
        settings = Settings()
        settings.complete_upscale_model.trace_add("write", lambda *a: self.methods._sync_complete_upscale_model(settings))
        with patch.object(self.module, "CONFIG_FILE", config):
            self.methods.load_config(settings)
        self.assertEqual(settings.upscale_model.get(), "RealESRGAN_x2plus")
        self.assertEqual(settings.complete_upscale_model.get(), "RealESRGAN_x4plus")
        settings.complete_upscale_model.set("RealESRNet_x4plus")
        self.assertEqual(settings.upscale_model.get(), "RealESRNet_x4plus")
