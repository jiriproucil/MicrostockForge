"""Studio workflows using synthetic files and simulated network requests."""
import json
import os
from pathlib import Path
import tempfile
import threading
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

from PIL import Image

import app
from app import FinalStockAIEnhancerApp as Studio
from batch_queue import clean_metadata
from gallery_ui import ThumbnailGallery
import install_dependencies as setup
from microstock_utils import (metadata_preview, parse_metadata_response, profiled_rgb,
                              publish_new_file, write_stock_csv_files)
from offline_image_generator import save_generated_image


class StudioWorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        network = patch("requests.sessions.Session.send", side_effect=AssertionError("Network disabled"))
        network.start()
        self.addCleanup(network.stop)

    def test_gray16_preserves_midtones_in_previews_and_rgb(self):
        levels = [0, 256, 1024, 12000, 32768, 65535]
        expected = [0, 1, 4, 47, 128, 255]
        path = self.folder / "gray.png"
        source = Image.new("I;16", (6, 1))
        source.putdata(levels)
        source.save(path)
        for image in (profiled_rgb(source), ThumbnailGallery.preview_image(path, (16, 16)),
                      metadata_preview(path)):
            self.assertEqual([image.getpixel((x, 0))[0] for x in range(6)], expected)

    def test_invalid_ai_data_cannot_be_committed(self):
        for bad in ({"title": None}, {"description": {}}, {"keywords": ["ok", None]},
                    {"title": 123}, {"keywords": [{}]}, {"title": " "}):
            raw = json.dumps(dict({"title": "Title", "keywords": ["OK"]}, **bad))
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                clean_metadata(*parse_metadata_response(raw))
        for raw in ('{"keywords":["fox"]}', "Keywords: fox"):
            self.assertEqual(parse_metadata_response(raw)[2], [])

    def test_config_uses_local_mode_for_invalid_backend_and_forgets_legacy_key(self):
        interp = tk.Tcl()
        class Settings:
            def __getattr__(self, key):
                var = tk.StringVar(master=interp)
                setattr(self, key, var)
                return var
        config = self.folder / "config.json"
        config.write_text(json.dumps({"ai_provider": "OpenAI ChatGPT", "api_key": "temporary_key",
                                      "complete_metadata_mode": "offline", "image_mode": "Online",
                                      "image_online_provider": "retired"}), encoding="utf-8")
        with patch.object(app, "CONFIG_FILE", config):
            settings = Settings()
            Studio.load_config(settings)
            self.assertEqual(settings.complete_metadata_mode.get(), "Offline")
            self.assertEqual(settings.openai_api_key.get(), "temporary_key")
            self.assertEqual(settings.image_online_provider.get(), "")
            for name in ("image_provider_menu", "image_device_menu", "image_offline_checkbox",
                         "image_model_entry", "image_generation_status"):
                setattr(settings, name, Mock())
            Studio.update_image_generation_models(settings)
            settings.image_model_entry.configure.assert_called_with(values=[], state="disabled")
            settings.image_generation_status.cget.return_value = "Choose a provider. / Vyberte poskytovatele."
            settings.image_online_provider.set("OpenAI")
            settings.t = lambda key: key
            Studio.update_image_generation_models(settings)
            settings.image_generation_status.configure.assert_called_with(text="generation_ready")
            self.assertIn(settings.image_model_source.get(), app.ONLINE_IMAGE_MODELS["OpenAI"])
            settings.openai_api_key.set("")
            app.write_json_atomic(config, Studio._config_snapshot(settings))
            self.assertNotIn("temporary_key", config.read_text(encoding="utf-8"))
            self.assertNotIn("api_key", json.loads(config.read_text(encoding="utf-8")))
            again = Settings()
            Studio.load_config(again)
            self.assertEqual(again.openai_api_key.get(), "")

    def test_worker_rejects_bad_mode_before_network_or_model_access(self):
        worker = Mock()
        options = dict(mode="3", folder=str(self.folder), language="English", provider="OpenAI",
                       complete_create_enabled=False, complete_upscale_enabled=False,
                       complete_metadata_enabled=True, complete_metadata_mode="offline",
                       complete_upscale_mode="Offline", complete_upscale_model="")
        with self.assertRaises(ValueError):
            Studio._process_worker(worker, options)
        worker.gui_analyze_image_core.assert_not_called()
        worker.offline_metadata_generator.analyze.assert_not_called()

    def test_online_generation_validates_directory_count_provider_and_mode(self):
        worker = Mock()
        worker.generation_stop = threading.Event()
        worker.run_on_ui.side_effect = lambda fn: fn()
        worker.t.return_value = "{}"
        blocked = self.folder / "not-a-directory"
        blocked.touch()
        options = dict(mode="Online", provider="OpenAI", api_key="test-key", count=1,
                       model_source="test", prompt="Test", width=1024, height=1024,
                       output_dir=str(self.folder))
        with patch("app.generate_online_image", return_value=Image.new("RGB", (8, 8))) as order:
            for changes in (dict(output_dir=str(blocked)), dict(count=0), dict(count=-1),
                            dict(count=100), dict(provider="Unknown"), dict(mode="offline")):
                Studio._image_generation_worker(worker, dict(options, **changes))
                self.assertFalse(worker.generating_images)
                order.assert_not_called()
            Studio._image_generation_worker(worker, dict(options))
            order.assert_called_once()
            self.assertEqual(len(list(self.folder.glob("*.jpg"))), 1)

    def test_paid_image_is_rescued_when_destination_fails_after_order(self):
        missing = self.folder / "unavailable"
        missing.touch()
        rescued = self.folder / "rescued"
        def make_recovery(*args, **kwargs):
            if kwargs.get("prefix") == "MicrostockForge-":
                rescued.mkdir()
                return str(rescued)
            return real_mkdtemp(*args, **kwargs)
        real_mkdtemp = tempfile.mkdtemp
        with patch("tempfile.mkdtemp", side_effect=make_recovery), self.assertRaises(OSError) as exc:
            save_generated_image(Image.new("RGB", (8, 8)), missing, "Test", online=True)
        recovered, = rescued.glob("*.jpg")
        self.assertIn(str(recovered), str(exc.exception))
        with Image.open(recovered) as image:
            image.verify()

    def test_generated_jpeg_claims_name_exclusively(self):
        candidate = self.folder / "same.jpg"
        with patch("offline_image_generator.unique_output_path", return_value=candidate):
            first = save_generated_image(Image.new("RGB", (8, 8), "red"), self.folder, "Test")
            before = first.read_bytes()
            second = save_generated_image(Image.new("RGB", (8, 8), "blue"), self.folder, "Test")
        self.assertNotEqual(first, second)
        self.assertEqual(first.read_bytes(), before)
        self.assertNotEqual(second.read_bytes(), before)

    def test_trend_exports_do_not_overwrite_even_in_same_second(self):
        worker = Mock()
        worker.selected_folder.get.return_value = str(self.folder)
        worker.tree.get_children.return_value = ("row",)
        with patch.object(app.messagebox, "showinfo"), patch.object(app.time, "strftime", return_value="stamp"):
            for text in ("First", "Second"):
                worker.tree.item.return_value = ("Adobe", text)
                Studio.export_photo_trends_to_txt(worker)
        files = list(self.folder.glob("*.txt"))
        self.assertEqual(len(files), 2)
        self.assertEqual({f.read_text(encoding="utf-8").split()[-1] for f in files}, {"First", "Second"})

    def test_csv_rollback_on_write_and_publication_errors(self):
        older = self.folder / "metadata_adobe_stock_test.csv"
        older.write_bytes(b"old")
        def fail_second(staged, target):
            if "shutterstock" in target.name:
                raise OSError("simulated failure")
            publish_new_file(staged, target)
        for failure in (patch("microstock_utils.stock_csv_rows", side_effect=[[["ready"]], OSError()]),
                        patch("microstock_utils.publish_new_file", side_effect=fail_second)):
            with failure, self.assertRaises(OSError):
                write_stock_csv_files([dict(filename="image.jpg")], self.folder, "test")
            self.assertEqual(list(self.folder.iterdir()), [older])
            self.assertEqual(older.read_bytes(), b"old")

    def test_runtime_marker_tracks_venv_requirements_and_interrupted_install(self):
        env = self.folder / "venv"
        env.mkdir()
        marker = env / setup.READY_MARKER.name
        (self.folder / marker.name).touch()
        config = env / "pyvenv.cfg"
        config.write_text("test", encoding="utf-8")
        requirements = self.folder / "requirements.txt"
        requirements.write_text("nonexistent-test-package", encoding="utf-8")
        with patch.multiple(setup, READY_MARKER=marker, REQUIREMENTS=requirements, APP_DIR=self.folder), \
                patch.object(setup.sys, "prefix", str(env)), patch.object(setup.sys, "argv", ["setup", "--ensure"]), \
                patch.object(setup, "run_pip") as pip, patch.object(setup, "install_pytorch"), \
                patch.object(setup, "ensure_tool"), patch.object(setup, "verify_runtime", return_value="CPU"), \
                patch("builtins.print"):
            self.assertFalse(setup.runtime_ready())
            self.assertFalse(setup.can_adopt_existing_runtime())
            self.assertEqual(setup.main(), 0)
            self.assertTrue(setup.runtime_ready())
            pip.reset_mock()
            self.assertEqual(setup.main(), 0)
            pip.assert_not_called()
            with patch.object(setup.platform, "python_version", return_value="different"):
                self.assertFalse(setup.runtime_ready())
            os.utime(config, ns=(1234567890000000000, 1234567890000000000))
            self.assertFalse(setup.runtime_ready())
            marker.write_text(setup.runtime_signature(), encoding="utf-8")
            requirements.write_text("changed", encoding="utf-8")
            self.assertFalse(setup.runtime_ready())
            pip.side_effect = OSError("interrupted")
            self.assertEqual(setup.main(), 1)
            self.assertFalse(marker.exists())
