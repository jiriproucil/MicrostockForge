"""Regression checks for the image, library and AI paths corrected in 3.0.1."""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from PIL import Image, ImageOps

from ai_backends import OfflineMetadataFormatError, OfflineMetadataGenerator, stability_upscale
from app import FinalStockAIEnhancerApp as Studio
from microstock_utils import (ImageLimitError, gemini_answer, limit_jpeg_bytes, metadata_preview, parse_metadata_response,
                              read_embedded_metadata, write_embedded_metadata)
from studio_library import edit_fields, embedded_fields, import_link_copy, open_library
from offline_image_generator import OfflineImageGenerator


class StudioPatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.worker = SimpleNamespace(log=Mock(), stop_event=threading.Event())
        self.worker.load_image_path = lambda path: Studio.load_image_path(self.worker, path)

    def test_oriented_pixels_reach_upscaler_and_export_once(self):
        photo = Image.new("RGB", (96, 64), "blue")
        photo.paste("red", (0, 0, 48, 64))
        tags = Image.Exif()
        tags[274] = 6
        for name in ("sample.jpg", "sample.tif", "exif.heic", "container.heic"):
            with self.subTest(name=name):
                source = self.folder / name
                if name.endswith(".heic"):
                    source.write_bytes((Path(__file__).parent / "fixtures" / name).read_bytes())
                else:
                    photo.save(source, exif=tags)
                def upscale(image, **_kwargs):
                    self.assertEqual(image.size, (64, 96))
                    return image.resize((128, 192))
                with patch("app.stability_upscale", side_effect=upscale):
                    output = Studio.gui_process_image_ai(self.worker, source, True, None, None,
                                                         online_upscale_options={"model": "fast", "api_key": "test"})
                with Image.open(output) as image:
                    self.assertEqual(image.getexif().get(274, 1), 1)
                    self.assertEqual(ImageOps.exif_transpose(image).size, (128, 192))
                    self.assertGreater(image.getpixel((32, 32))[0], 220)
                    self.assertGreater(image.getpixel((32, 160))[2], 220)

    def test_preview_reduces_and_rotates_and_alpha_exports_white_at_300_dpi(self):
        path = self.folder / "source.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (2048, 1024)).save(path, exif=exif)
        self.assertEqual(metadata_preview(path).size, (512, 1024))
        transparent = self.folder / "cutout.png"
        Image.new("RGBA", (32, 32), (190, 0, 0, 0)).save(transparent)
        target = Studio.gui_process_image_ai(self.worker, transparent, False, None, None)
        with Image.open(target) as image:
            self.assertEqual(image.getpixel((16, 16)), (255, 255, 255))
            self.assertEqual(image.info["dpi"], (300, 300))
            self.assertEqual([image.getexif()[key] for key in (282, 283, 296)], [300, 300, 2])

    def test_camera_resolution_survives_upscale_and_size_optimization(self):
        source = self.folder / "camera.jpg"
        Image.effect_noise((200, 200), 50).convert("RGB").save(source, quality=100, dpi=(72, 72))
        fields = {"XResolution": "72/1", "YResolution": "72/1", "ResolutionUnit": "2"}
        write_embedded_metadata(source, exif_data={"Exif.Image." + k: v for k, v in fields.items()},
                                xmp_data={"Xmp.tiff." + k: v for k, v in fields.items()})
        original = source.read_bytes()
        with patch("app.stability_upscale", side_effect=lambda img, **_: img.copy()):
            output = Studio.gui_process_image_ai(self.worker, source, True, None, None,
                                                 online_upscale_options={"model": "fast", "api_key": "test"})
        compressed = self.folder / "compressed.jpg"
        compressed.write_bytes(limit_jpeg_bytes(original, len(original) - 1024))
        for path in (output, compressed):
            with self.subTest(path=path), Image.open(path) as image:
                self.assertEqual(image.info["dpi"], (300, 300))
                self.assertEqual([image.getexif()[key] for key in (282, 283, 296)], [300, 300, 2])
                exif, _, xmp = read_embedded_metadata(path)
                for axis in ("XResolution", "YResolution"):
                    self.assertEqual(exif["Exif.Image." + axis], "300/1")
                    self.assertEqual(xmp["Xmp.tiff." + axis], "300/1")
        copy = Studio.gui_process_image_ai(self.worker, source, False, None, None)
        self.assertEqual(copy.read_bytes(), original)
        self.assertEqual(source.read_bytes(), original)

    def test_final_metadata_counts_towards_limit_and_failure_is_atomic(self):
        path = self.folder / "photo.jpg"
        Image.effect_noise((200, 200), 60).convert("RGB").save(path, quality=100, subsampling=0)
        before = path.read_bytes()
        tags = {"Xmp.dc.description": "description " * 400}
        with self.assertRaises(ImageLimitError) as failure:
            write_embedded_metadata(path, xmp_data=tags, max_jpeg_bytes=1000)
        self.assertFalse(failure.exception.retryable)
        self.assertEqual(path.read_bytes(), before)
        write_embedded_metadata(path, xmp_data=tags, max_jpeg_bytes=len(before))
        self.assertLessEqual(path.stat().st_size, len(before))
        self.assertIn("description", str(read_embedded_metadata(path)[2]["Xmp.dc.description"]))

    def test_case_rename_keeps_draft_and_old_external_entry_does_not_block_library(self):
        path = self.folder / "IMG.JPG"
        Image.new("RGB", (32, 24)).save(path)
        job = open_library(self.folder, {".jpg"})
        ident = job.data["items"][0]["id"]
        edit_fields(job, {ident}, {"title": "Draft"})
        job.data["items"].append(dict(job.data["items"][0], id="old-link",
                                      source=str(self.folder.parent / "external.jpg")))
        job.save()
        path.rename(path.with_suffix(".jpg"))
        for _ in range(2):
            job = open_library(self.folder, {".jpg"})
            self.assertEqual(len(job.data["items"]), 1)
            row = job.data["items"][0]
            self.assertEqual((row["id"], row["draft"]["title"]), (ident, "Draft"))
            self.assertEqual(Path(row["source"]).name, "IMG.jpg")
            self.assertEqual(len(job.data["unavailable_link_items"]), 1)

    def test_link_recovery_preserves_old_draft_and_existing_local_edits(self):
        external = self.folder / "elsewhere" / "photo.jpg"
        external.parent.mkdir()
        Image.new("RGB", (32, 24)).save(external)
        local = self.folder / external.name
        Image.new("RGB", (20, 10)).save(local)
        job = open_library(self.folder, {".jpg"})
        edit_fields(job, {job.data["items"][0]["id"]}, {"title": "Local edit"})
        old = dict(job.data["items"][0], id="old", source=str(external), output=str(external),
                   fingerprint=[external.stat().st_size, external.stat().st_mtime_ns],
                   draft={"title": "Archived edit", "description": "", "keywords": []})
        old.pop("source_sha256")  # Old workspaces only recorded size and timestamp.
        job.data["items"].append(old)
        job.save()
        job = open_library(self.folder, {".jpg"})
        issue, = job.link_issues
        target = import_link_copy(job, issue)
        self.assertEqual(target.parent, self.folder)
        self.assertNotEqual(target, local)
        self.assertEqual(target.read_bytes(), external.read_bytes())
        reopened = open_library(self.folder, {".jpg"})
        rows = {Path(i["source"]): i for i in reopened.data["items"]}
        self.assertEqual(rows[target]["draft"], old["draft"])
        self.assertIsNone(rows[target]["output"])
        self.assertEqual(rows[local]["draft"]["title"], "Local edit")
        self.assertFalse(reopened.link_issues)

    def test_missing_link_can_restore_metadata_from_selected_replacement(self):
        replacement = self.folder / "moved.jpg"
        Image.new("RGB", (16, 16)).save(replacement)
        job = open_library(self.folder, {".jpg"})
        fields = {"title": "Archived", "description": "D", "keywords": ["photo"]}
        job.data["unavailable_link_items"] = [dict(job.data["items"][0], source=str(self.folder.parent / "missing.jpg"),
                                                  metadata=fields, manual=True)]
        job.save()
        job = open_library(self.folder, {".jpg"})
        issue, = job.link_issues
        with self.assertRaises(FileNotFoundError):
            import_link_copy(job, issue)
        with patch("studio_library.BatchQueue.save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                import_link_copy(job, issue, replacement)
        self.assertEqual(list(self.folder.glob("*.jpg")), [replacement])
        target = import_link_copy(job, issue, replacement)
        row = next(i for i in open_library(self.folder, {".jpg"}).data["items"] if i["source"] == str(target))
        self.assertEqual((row["metadata"], row["status"]), (fields, "review"))

    def test_new_external_link_is_offered_once_and_reappears_if_target_changes(self):
        library = self.folder / "library"
        library.mkdir()
        external = self.folder / "external.jpg"
        Image.new("RGB", (8, 12)).save(external)
        alias = library / "alias.jpg"
        try:
            alias.symlink_to(external)
        except OSError:
            # Windows can restrict creation of symlinks. Emulate only the two filesystem
            # queries for this alias; exercise the same scanner, import and disk writes.
            alias.touch()
            resolve = Path.resolve
            is_symlink = Path.is_symlink
            mocks = (patch.object(Path, "is_symlink", lambda p: p == alias or is_symlink(p)),
                     patch.object(Path, "resolve", lambda p, *a, **kw: external if p == alias else resolve(p, *a, **kw)))
            for mock in mocks:
                mock.start()
                self.addCleanup(mock.stop)
        job = open_library(library, {".jpg"})
        issue, = job.link_issues
        self.assertEqual(issue, (alias, external, None))
        self.assertFalse(job.data["items"])
        output = import_link_copy(job, issue)
        self.assertEqual(output.read_bytes(), external.read_bytes())
        self.assertFalse(open_library(library, {".jpg"}).link_issues)
        Image.new("RGB", (40, 12)).save(external)
        self.assertEqual(open_library(library, {".jpg"}).link_issues, [issue])

    def test_empty_localized_xmp_falls_back_and_default_language_wins(self):
        xmp = {"Xmp.dc.title": {'lang="de"': "Deutsch", 'lang="x-default"': "Default"},
               "Xmp.dc.description": {'lang="x-default"': " "}}
        with patch("studio_library.read_embedded_metadata",
                   return_value=({}, {"Iptc.Application2.Caption": "IPTC"}, xmp)):
            fields = embedded_fields("photo.jpg")
        self.assertEqual((fields["title"], fields["description"]), ("Default", "IPTC"))

    def test_existing_automatic_draft_is_reimported_but_hand_edits_survive(self):
        path = self.folder / "old.jpg"
        Image.new("RGB", (12, 12)).save(path)
        job = open_library(self.folder, {".jpg"})
        item = job.data["items"][0]
        item.update(inspected=True, draft={"title": "", "description": "old", "keywords": ["photo"]})
        job.save()
        fields = {"title": "Recovered title", "description": "IPTC", "keywords": ["photo"]}
        with patch("studio_library.embedded_fields", return_value=fields):
            job = open_library(self.folder, {".jpg"})
            self.assertEqual(job.data["items"][0]["metadata"], fields)
            edit_fields(job, {item["id"]}, {"title": ""})
            job.data["items"][0]["inspected"] = True
            job.save()
            item = open_library(self.folder, {".jpg"}).data["items"][0]
            self.assertIsNone(item["metadata"])
            self.assertEqual(item["draft"]["title"], "")

    def test_only_final_model_output_becomes_metadata(self):
        draft = '{"title":"draft","keywords":["draft"]}'
        final = '{"title":"final","keywords":["final"]}'
        for opening in ("", "<think>"):
            self.assertEqual(parse_metadata_response(opening + draft + "</think>" + final)[0], "final")
        self.assertEqual(parse_metadata_response("<think>" + draft)[2], [])
        reply = {"candidates": [{"content": {"parts": [
            {"text": draft, "thought": True}, {"text": final[:12]}, {"text": final[12:]}]}}]}
        self.assertEqual(json.loads(gemini_answer(reply))["title"], "final")

    def test_stop_wakes_creative_polling(self):
        stop = threading.Event()
        def poll(*_args, **_kwargs):
            stop.set()
            return Mock(status_code=202)
        posted = Mock(status_code=200, headers={})
        posted.json.return_value = {"id": "test"}
        with patch("requests.post", return_value=posted), patch("requests.get", side_effect=poll) as get:
            with self.assertRaises(InterruptedError):
                stability_upscale(Image.new("RGB", (32, 32)), api_key="test",
                                  model_choice="creative", stop_event=stop)
        self.assertEqual(get.call_count, 1)

    def test_thinking_generator_never_accepts_truncated_reasoning(self):
        path = self.folder / "image.jpg"
        Image.new("RGB", (16, 32)).save(path)
        generator = OfflineMetadataGenerator()
        generator._load = Mock()
        generator._processor = MagicMock()
        tensor = MagicMock()
        tensor.shape = (1, 5)
        tensor.to.return_value = tensor
        generator._processor.return_value = {"input_ids": tensor}
        generator._model = MagicMock()
        generator._model.parameters.side_effect = lambda: iter([Mock(device="cpu")])
        final = '{"title":"correct","description":"d","keywords":["x"]}'
        with patch.dict(sys.modules, {"torch": MagicMock()}):
            generator._processor.batch_decode.return_value = ['{"title":"draft","keywords":["x"]}</think>' + final + '<|im_end|>']
            self.assertEqual(generator.analyze(path, "Qwen/Qwen3-VL-2B-Thinking"), final)
            self.assertGreater(generator._model.generate.call_args.kwargs["max_new_tokens"], 700)
            generator._processor.batch_decode.return_value = [final]
            with self.assertRaises(OfflineMetadataFormatError) as failure:
                generator.analyze(path, "Qwen/Qwen3-VL-2B-Thinking")
            self.assertFalse(failure.exception.retryable)

    def test_offline_generation_stop_between_diffusion_steps(self):
        stop = threading.Event()
        generator = OfflineImageGenerator()
        generator.resolve_device = Mock(return_value="cpu")
        generator.device_description = Mock(return_value="CPU")
        generator._torch = MagicMock()
        def pipeline(**kwargs):
            stop.set()
            kwargs["callback_on_step_end"](None, 0, 0, {})
            self.fail("A cancelled diffusion step must stop the pipeline")
        generator._load_pipeline = Mock(return_value=pipeline)
        with self.assertRaises(InterruptedError):
            generator.generate(prompt="test", seed=1, output_dir=self.folder, stop_event=stop)
        self.assertFalse(list(self.folder.glob("*.jpg")))

    def test_stop_reuses_offline_pipeline_and_reports_already_saved_images(self):
        stop = threading.Event()
        generator = OfflineImageGenerator()
        generator._torch = MagicMock()
        generator.resolve_device = Mock(return_value="cpu")
        generator.device_description = Mock(return_value="CPU")
        result = SimpleNamespace(images=[Image.new("RGB", (16, 16))])
        def interrupt(**kwargs):
            stop.set()
            kwargs["callback_on_step_end"](None, 0, 0, {})
        steps = iter((lambda **_: result, interrupt, lambda **_: result))
        pipe = MagicMock(side_effect=lambda **kwargs: next(steps)(**kwargs))
        generator._pipeline = pipe
        generator._pipeline_key = ("local", "cpu", False, False)
        generator._import_runtime = Mock(return_value=(generator._torch, Mock()))
        worker = Mock()
        worker.image_generator, worker.generation_stop = generator, stop
        worker.run_on_ui.side_effect = lambda fn: fn()
        worker.t.side_effect = lambda k: "saved {}/{} {}" if k == "generation_partial" else k
        options = dict(mode="Offline", provider="", api_key="", model_source="local", prompt="test", seed=1,
                       output_dir=self.folder, count=3)
        Studio._image_generation_worker(worker, options.copy())
        first, = self.folder.glob("*.jpg")
        worker._show_generated_preview.assert_called_once_with(str(first))
        worker.log.assert_any_call(f"saved 1/3 {first}")
        pipe.maybe_free_model_hooks.assert_called_once()
        self.assertIs(generator._pipeline, pipe)
        stop.clear()
        Studio._image_generation_worker(worker, dict(options, count=1))
        self.assertEqual(pipe.call_count, 3)
        self.assertEqual(len(list(self.folder.glob("*.jpg"))), 2)

    def test_upscale_stop_cleans_staging_without_error_log(self):
        path = self.folder / "source.jpg"
        Image.new("RGB", (16, 16)).save(path)
        self.worker.stop_event.set()
        with patch("app.stability_upscale", side_effect=InterruptedError("Upscale stopped.")):
            with self.assertRaises(InterruptedError):
                Studio.gui_process_image_ai(self.worker, path, True, None, None,
                                            online_upscale_options={"model": "fast", "api_key": "test"})
        self.assertFalse(list((self.folder / "JPG-v3").iterdir()))
        self.assertFalse(any("[!]" in str(call) for call in self.worker.log.call_args_list))

    def test_trends_honour_retry_after_and_return_only_data_rows(self):
        worker = Mock()
        worker.trends_stop.wait.return_value = False
        worker.run_on_ui.side_effect = lambda fn: fn()
        limited = Mock(status_code=429, headers={"Retry-After": "17"}, text="Rate limited")
        success = Mock(status_code=200)
        success.json.return_value = {"candidates": [{"content": {"parts": [
            {"text": "draft", "thought": True}, {"text": '[{"platform":"Adobe","phrase":"coffee"}]'}]}}]}
        with patch("app.interruptible_request", side_effect=[limited, success]):
            Studio.photo_trends_worker(worker, {"api_key": "test", "model": "test", "provider": "Google Gemini"})
        worker.trends_stop.wait.assert_called_once_with(17)
        worker.tree.insert.assert_called_once_with("", "end", values=("Adobe", "coffee"))
        self.assertFalse(worker.running_trends)
