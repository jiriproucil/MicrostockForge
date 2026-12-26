"""Run the real worker methods with inert AI/UI dependencies (no GPU or downloads)."""
import ast
import gc
import sys
import threading
import time
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from PIL import Image

from ai_backends import APIError, OfflineMetadataGenerator, safe_api_error
from microstock_utils import ImageLimitError
from offline_image_generator import DeviceUnavailableError, OfflineImageGenerator, choose_device


SOURCE = Path(__file__).resolve().parents[1] / "app.py"
APP_CLASS = next(n for n in ast.parse(SOURCE.read_text(encoding="utf-8")).body
                 if isinstance(n, ast.ClassDef) and n.name == "FinalStockAIEnhancerApp")
METHODS = [n for n in APP_CLASS.body if isinstance(n, ast.FunctionDef) and n.name in {
    "process_worker", "_process_worker", "_release_models", "_load_upscale_engines",
}]


class Resource:
    pass


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.exports = []
        self.engine_refs = []
        self.fail_metadata_once = False
        self.fail_prepare_once = False
        self.stop_at = None
        self.raise_at = None
        namespace = dict(
            Path=Path, Image=Image, time=time, FAILED_FILE_RETRY_ROUNDS=3,
            DeviceUnavailableError=DeviceUnavailableError,
            APIError=APIError, safe_api_error=safe_api_error,
            FAILED_FILE_RETRY_PAUSE=60, OFFLINE_IMAGE_MODELS={},
            recommended_dimensions=lambda _: (512, 512),
            release_accelerator_memory=gc.collect,
            write_stock_csv_files=lambda records, *a: self.exports.extend(records) or [],
        )
        exec(compile(ast.Module(body=METHODS, type_ignores=[]), str(SOURCE), "exec"), namespace)
        Worker = type("Worker", (), {n.name: namespace[n.name] for n in METHODS})
        self.app = Worker()
        app = self.app
        app.stop_event = threading.Event()
        app.log = lambda _: None
        app.t = lambda key: key
        app.set_progress = lambda _: None
        app.reset_ui = Mock()
        app._image_device_from_compute = lambda _: "cpu"
        app._split_profile = lambda value, default="": ("test", value)
        app._pause = lambda _: True
        app.collect_image_files = lambda _: [Path("a.jpg"), Path("b.jpg")]
        app.image_generator = SimpleNamespace(generate=self.generate, release=self.release_generation)
        app.offline_metadata_generator = SimpleNamespace(analyze=self.analyze, release=self.release_metadata)
        app._load_upscale_engines = self.load_engines
        app.gui_process_image_ai = self.prepare
        app.gui_write_metadata = lambda path, _: {"filename": str(path)}
        app.gui_analyze_image_core = self.analyze
        self.generation_live = self.metadata_live = False
        keys = {n.slice.value for method in METHODS for n in ast.walk(method)
                if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
                and n.value.id == "options" and isinstance(n.slice, ast.Constant)}
        self.options = dict.fromkeys(keys, "")
        self.options.update(
            mode="3", folder="unused", language="English", compute_engine="CPU",
            complete_create_enabled=True, complete_create_mode="Offline",
            complete_create_model="test", complete_create_prompt="test",
            complete_upscale_enabled=True, complete_upscale_mode="Offline",
            complete_metadata_enabled=True, complete_metadata_mode="Offline",
            upscale_multiplier="2x",
        )

    def generate(self, **kwargs):
        self.assertFalse(self.metadata_live)
        self.generation_live = True
        self.events.append("generate")
        if self.stop_at == "generate":
            self.app.stop_event.set()
        if self.raise_at == "generate":
            raise RuntimeError("generation failed")

    def release_generation(self):
        self.generation_live = False

    def release_metadata(self):
        self.metadata_live = False

    def load_engines(self, *args):
        self.assertFalse(self.generation_live)
        self.assertFalse(self.metadata_live)
        self.events.append("load upscale")
        if self.raise_at == "load":
            raise RuntimeError("load failed")
        engines = Resource(), Resource()
        self.engine_refs.extend(weakref.ref(engine) for engine in engines)
        if self.stop_at == "load":
            self.app.stop_event.set()
        return engines

    def prepare(self, path, *args, output_path=None):
        self.events.append("prepare " + path.name)
        if self.stop_at == "prepare":
            self.app.stop_event.set()
        if self.fail_prepare_once:
            self.fail_prepare_once = False
            raise RuntimeError("temporary upscale failure")
        return Path("JPG") / path.name

    def analyze(self, path, *args):
        self.assertFalse(self.generation_live)
        self.assertTrue(all(ref() is None for ref in self.engine_refs))
        self.metadata_live = True
        self.events.append("metadata " + path.name)
        if self.stop_at == "metadata":
            self.app.stop_event.set()
        if self.fail_metadata_once:
            self.fail_metadata_once = False
            raise RuntimeError("temporary metadata failure")
        return "metadata"

    def run_worker(self):
        self.app.process_worker(self.options)
        self.assertFalse(self.generation_live)
        self.assertFalse(self.metadata_live)
        self.assertTrue(all(ref() is None for ref in self.engine_refs))
        self.app.reset_ui.assert_called_once()

    def test_models_do_not_overlap_and_batch_exports_all_files(self):
        self.run_worker()
        self.assertEqual(self.events, ["generate", "load upscale", "prepare a.jpg",
                                      "prepare b.jpg", "metadata a.jpg", "metadata b.jpg"])
        self.assertEqual(len(self.exports), 2)
        self.app.reset_ui.assert_called_once_with(success=True)

    def test_stop_after_upscale_prevents_metadata_for_online_and_offline(self):
        for mode in ("Online", "Offline"):
            with self.subTest(mode=mode):
                self.setUp()
                self.options["complete_metadata_mode"] = mode
                self.stop_at = "prepare"
                self.run_worker()
                self.assertEqual(self.events[-1], "prepare a.jpg")
                self.assertFalse(self.exports)
                self.app.reset_ui.assert_called_once_with(success=False)

    def test_stop_during_creation_or_loading_prevents_next_stage(self):
        for stage in ("generate", "load"):
            with self.subTest(stage=stage):
                self.setUp()
                self.stop_at = stage
                self.run_worker()
                self.assertFalse(any(e.startswith("prepare") for e in self.events))

    def test_stop_during_metadata_preserves_current_result_and_export(self):
        self.stop_at = "metadata"
        self.run_worker()
        self.assertEqual(self.events[-1], "metadata a.jpg")
        self.assertEqual(self.exports, [{"filename": str(Path("JPG/a.jpg"))}])

    def test_metadata_retry_does_not_repeat_upscale_or_duplicate_export(self):
        self.fail_metadata_once = True
        self.run_worker()
        self.assertEqual(self.events.count("load upscale"), 1)
        self.assertEqual(self.events.count("prepare a.jpg"), 1)
        self.assertEqual(self.events.count("metadata a.jpg"), 2)
        self.assertEqual(len(self.exports), 2)
        self.app.reset_ui.assert_called_once_with(success=True)

    def test_size_limit_does_not_resubmit_an_online_upscale(self):
        self.options.update(complete_create_enabled=False, complete_upscale_mode="Online")
        self.app._pause = Mock()
        prepare = Mock(side_effect=[ImageLimitError("JPEG limit"), Path("JPG/b.jpg")])
        self.app.gui_process_image_ai = prepare
        self.run_worker()
        self.assertEqual([call.args[0].name for call in prepare.call_args_list], ["a.jpg", "b.jpg"])
        self.app._pause.assert_not_called()
        self.assertEqual(self.exports, [{"filename": str(Path("JPG/b.jpg"))}])

    def test_missing_offline_device_skips_retry_pauses(self):
        for backend in ("cuda", "mps"):
            with self.subTest(backend=backend):
                self.options["compute_engine"] = backend
                self.app._pause = Mock()
                def analyze(_path, _model, requested):
                    return choose_device(requested, cuda_available=False, mps_available=False)
                analyze_once = Mock(side_effect=analyze)
                self.app.offline_metadata_generator.analyze = analyze_once
                self.app.reset_ui.reset_mock()
                self.run_worker()
                analyze_once.assert_called_once()
                self.app._pause.assert_not_called()

    def test_user_cancelled_creation_logs_stop(self):
        def cancel(**_options):
            self.app.stop_event.set()
            raise InterruptedError("Generation stopped.")
        self.app.log = Mock()
        self.app.image_generator.generate = cancel
        self.run_worker()
        self.app.log.assert_any_call("generation_stopped")
        self.assertFalse(any("Image creation failed" in str(call) for call in self.app.log.call_args_list))

    def test_upscale_retry_releases_metadata_before_reloading_engines(self):
        self.fail_prepare_once = True
        self.run_worker()
        self.assertEqual(self.events.count("load upscale"), 2)
        self.assertEqual(self.events.count("prepare b.jpg"), 1)
        self.assertEqual(len(self.exports), 2)
        self.app.reset_ui.assert_called_once_with(success=True)

    def test_cleanup_and_ui_reset_after_creation_and_engine_failure(self):
        for stage in ("generate", "load"):
            with self.subTest(stage=stage):
                self.setUp()
                self.raise_at = stage
                self.run_worker()
                self.app.reset_ui.assert_called_once_with(success=False)

    def test_upscale_only_completes_without_metadata(self):
        self.options.update(complete_create_enabled=False, complete_metadata_enabled=False)
        self.run_worker()
        self.assertEqual(self.events, ["load upscale", "prepare a.jpg", "prepare b.jpg"])
        self.app.reset_ui.assert_called_once_with(success=True)

    def test_metadata_only_does_not_load_upscale_engines(self):
        self.options.update(mode="2", metadata_mode="Offline")
        self.run_worker()
        self.assertEqual(self.events, ["prepare a.jpg", "prepare b.jpg",
                                      "metadata a.jpg", "metadata b.jpg"])
        self.app.reset_ui.assert_called_once_with(success=True)

    def test_engine_reload_failure_preserves_csv_and_final_summary(self):
        self.fail_prepare_once = True
        original_loader = self.app._load_upscale_engines
        loads = []
        logs = []
        self.app.log = logs.append

        def load(*args):
            loads.append(True)
            if len(loads) == 2:
                raise RuntimeError("engine reload failed")
            return original_loader(*args)

        self.app._load_upscale_engines = load
        self.run_worker()
        self.assertEqual(self.exports, [{"filename": str(Path("JPG/b.jpg"))}])
        self.assertTrue(any("engine reload failed" in log for log in logs))
        self.assertTrue(any("1 successful, 1 failed" in log for log in logs))
        self.assertIn("   - a.jpg", logs)
        self.app.reset_ui.assert_called_once_with(success=False)

    def test_already_stopped_worker_does_not_start_any_stage(self):
        self.app.stop_event.set()
        self.run_worker()
        self.assertEqual(self.events, [])
        self.app.reset_ui.assert_called_once_with(success=False)

    def test_stop_during_upscale_loading_does_not_load_face_model(self):
        loader = type(self.app)._load_upscale_engines
        def load_upscale(**kwargs):
            self.app.stop_event.set()
            return Resource()
        face_loader = Mock()
        runtime = SimpleNamespace(torch=Mock(), RRDBNet=Mock(), SRVGGNetCompact=Mock(),
                                  RealESRGANer=load_upscale, GFPGANer=face_loader)
        with patch.dict(sys.modules, {"upscale_runtime": runtime}):
            upscale, face = loader(self.app, self.options, "RealESRGAN_x2plus")
        self.assertIsInstance(upscale, Resource)
        self.assertIsNone(face)
        face_loader.assert_not_called()


class ReleaseTests(unittest.TestCase):
    def test_models_are_unreferenced_before_cache_cleanup(self):
        for generator, attribute, key, module in (
            (OfflineImageGenerator(), "_pipeline", "_pipeline_key", "offline_image_generator"),
            (OfflineMetadataGenerator(), "_model", "_model_key", "ai_backends"),
        ):
            resource = Resource()
            ref = weakref.ref(resource)
            setattr(generator, attribute, resource)
            setattr(generator, key, ("cached",))
            del resource
            def check_released():
                self.assertIsNone(ref())
                self.assertIsNone(getattr(generator, key))
            with patch(module + ".release_accelerator_memory", side_effect=check_released):
                generator.release()


if __name__ == "__main__":
    unittest.main()
