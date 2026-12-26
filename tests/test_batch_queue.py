import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from PIL import Image

from batch_queue import BatchQueue, clean_metadata
from microstock_utils import parse_metadata_response, publish_new_file, safe_output_path
import test_processing_workflow as workflow_tests


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.files = [self.folder / "a.jpg", self.folder / "b.jpg"]
        for path in self.files:
            Image.new("RGB", (16, 12), "blue").save(path)
        self.job = BatchQueue.create(self.folder, {"mode": "2", "google_api_key": "secret"}, self.files)

    def completed(self):
        states = self.job.states()
        for state in states:
            target = safe_output_path(state["source"])
            target.write_bytes(b"prepared")
            self.job.update(state, output=target, target=target, done=True, status="review",
                            metadata=clean_metadata("Original title", "Description", "first, second"))
        return states

    def test_credentials_are_not_persisted(self):
        self.assertNotIn("secret", self.job.path.read_text())
        self.assertEqual(BatchQueue.load(self.job.path).data["options"], {"mode": "2", "folder": str(self.folder.resolve())})

    def test_recovery_recognizes_atomic_output_saved_before_checkpoint(self):
        state = self.job.states()[0]
        target = safe_output_path(state["source"])
        self.job.update(state, target=target, status="preparing")
        target.write_bytes(b"prepared")
        recovered = BatchQueue.load(self.job.path).states()[0]
        self.assertEqual(recovered["output"], target)
        self.assertFalse(recovered["done"])

    def test_missing_output_is_reprocessed(self):
        states = self.completed()
        Path(states[1]["output"]).unlink()
        recovered = BatchQueue.load(self.job.path).states()
        self.assertTrue(recovered[0]["done"])
        self.assertTrue(not recovered[1]["done"] and recovered[1]["output"] is None
                        and recovered[1]["metadata"] is None)

    def test_failed_conversion_does_not_adopt_another_sources_jpg_on_resume(self):
        fixture, _, _, _ = self.worker_fixture()
        broken, valid = self.folder / "photo.bmp", self.folder / "photo.png"
        broken.write_bytes(b"damaged")
        valid.write_bytes(b"valid")
        job = BatchQueue.create(self.folder, fixture.options, [broken, valid])
        fixture.options["_batch_path"] = str(job.path)
        def prepare(source, *args, output_path):
            if source == broken:
                raise ValueError("Damaged bitmap")
            output_path.write_bytes(source.read_bytes())
            return output_path
        fixture.app.gui_process_image_ai = prepare
        for _ in range(2):
            fixture.app.process_worker(fixture.options)
            failed, ready = BatchQueue.load(job.path).data["items"]
            self.assertFalse(failed["done"])
            self.assertIsNone(failed["output"])
            self.assertEqual(Path(ready["output"]).read_bytes(), b"valid")
        with patch("batch_queue.write_embedded_metadata"):
            csv = BatchQueue.load(job.path).export()[0].read_text()
        self.assertEqual(len(csv.splitlines()), 2)

    def test_legacy_duplicate_paths_are_reconciled_before_export(self):
        a, b = self.completed()
        self.job.update(a, output=None, target=b["output"], done=False, status="failed")
        recovered = BatchQueue.load(self.job.path)
        first, second = recovered.states()
        self.assertIsNone(first["target"])
        self.assertEqual(second["output"], Path(b["output"]))
        self.job.update(a, output=b["output"], done=True, status="review")
        self.job.edit([a["id"]], "My title", "", "mine")
        ambiguous = BatchQueue.load(self.job.path)
        self.assertTrue(all(not i["done"] and not i["output"] for i in ambiguous.data["items"]))
        self.assertEqual(ambiguous.data["items"][0]["metadata"]["title"], "My title")
        self.assertIsNone(ambiguous.data["items"][1]["metadata"])
        with self.assertRaises(ValueError):
            ambiguous.export()

    def test_interrupted_publication_recovers_only_the_rows_own_pixels(self):
        for interrupted_after_publish in (False, True):
            with self.subTest(after_publish=interrupted_after_publish):
                job = BatchQueue.create(self.folder, {"mode": "2"}, self.files)
                state = job.states()[0]
                def prepare(source, target):
                    target.write_bytes(b"our image")
                def interrupt(staged, target):
                    if interrupted_after_publish:
                        publish_new_file(staged, target)
                    else:
                        target.write_bytes(b"another batch")
                    raise InterruptedError()
                with patch("batch_queue.publish_new_file", side_effect=interrupt):
                    with self.assertRaises(InterruptedError):
                        job.prepare_output(state, prepare)
                reserved = Path(state["target"])
                restored = BatchQueue.load(job.path).states()[0]
                self.assertEqual(restored["output"].read_bytes(), b"our image")
                if not interrupted_after_publish:
                    self.assertEqual(reserved.read_bytes(), b"another batch")
                    self.assertNotEqual(reserved, restored["output"])

    def test_changed_source_of_unfinished_row_is_reprocessed(self):
        state = self.job.states()[0]
        target = safe_output_path(state["source"])
        target.write_bytes(b"prepared")
        self.job.update(state, output=target, target=target, status="prepared")
        self.files[0].write_bytes(b"changed source")
        recovered = BatchQueue.load(self.job.path).states()[0]
        self.assertTrue(not recovered["done"] and recovered["output"] is None)

    def test_finished_rows_survive_changed_or_missing_sources(self):
        self.completed()
        self.files[0].write_bytes(b"changed source")
        self.files[1].unlink()
        recovered = BatchQueue.load(self.job.path).states()
        self.assertTrue(all(s["done"] and s["metadata"] and s["status"] == "review" for s in recovered))
        with patch("batch_queue.write_embedded_metadata") as writer:
            paths = self.job.export()
        self.assertEqual(writer.call_count, 2)
        self.assertEqual(self.job.export_errors, [])
        self.assertEqual(len(paths), 2)

    def test_export_skips_only_the_row_that_cannot_be_written(self):
        states = self.completed()
        Path(states[0]["output"]).unlink()
        with patch("batch_queue.write_embedded_metadata"):
            paths = self.job.export()
        self.assertEqual([name for name, _ in self.job.export_errors], ["a.jpg"])
        text = paths[0].read_text()
        self.assertIn("b.jpg", text)
        self.assertNotIn("a.jpg", text)
        self.assertEqual([i["status"] for i in self.job.data["items"]], ["review", "exported"])
        self.assertTrue(self.job.data["items"][0]["error"])

    def test_moved_folder_is_followed(self):
        self.completed()
        moved = self.folder.with_name(self.folder.name + "-moved")
        self.folder.rename(moved)
        self.addCleanup(lambda: moved.exists() and moved.rename(self.folder))
        job = BatchQueue.load(BatchQueue.latest(moved))
        self.assertEqual(job.data["folder"], str(moved.resolve()))
        states = job.states()
        self.assertTrue(all(s["done"] and s["output"].is_file() for s in states))
        self.assertTrue(all(s["output"].parent == moved.resolve() / "JPG-v3" for s in states))
        with patch("batch_queue.write_embedded_metadata"):
            self.assertEqual(len(job.export()), 2)

    def test_adobe_csv_keeps_at_most_49_keywords(self):
        states = self.completed()
        words = ", ".join(f"word{i}" for i in range(50))
        self.job.edit([s["id"] for s in states], "Title", "Description", words)
        with patch("batch_queue.write_embedded_metadata"):
            paths = {p.name.split("_2")[0]: p for p in self.job.export()}
        adobe = paths["metadata_adobe_stock"].read_text()
        shutterstock = paths["metadata_shutterstock"].read_text()
        self.assertIn("word48", adobe)
        self.assertNotIn("word49", adobe)
        self.assertIn("word49", shutterstock)

    def test_keyword_bulk_edit_preserves_titles_and_order(self):
        states = self.completed()
        self.job.edit([s["id"] for s in states], "Ignored", "Ignored", "second\nfirst\nSECOND", keywords_only=True)
        reloaded = BatchQueue.load(self.job.path)
        for item in reloaded.data["items"]:
            self.assertEqual(item["metadata"]["keywords"], ["second", "first"])
            self.assertEqual(item["metadata"]["title"], "Original title")

    def test_manual_metadata_and_selected_export_without_ai(self):
        from PIL import Image
        for file in self.files:
            Image.new("RGB", (32, 24), "blue").save(file)
        self.job = BatchQueue.create(self.folder, {"mode": "2"}, self.files)
        originals = [file.read_bytes() for file in self.files]
        ids = [i["id"] for i in self.job.data["items"]]
        self.job.edit([ids[0]], "Manual A", "Description A", "first, blue")
        self.job.edit([ids[1]], "Manual B", "Description B", "second, blue")
        with patch("batch_queue.write_embedded_metadata") as writer:
            paths = self.job.export(selected=[ids[1]])
        self.assertEqual(writer.call_count, 1)
        self.assertIn("b.jpg", paths[0].read_text())
        self.assertNotIn("a.jpg", paths[0].read_text())
        saved = BatchQueue.load(self.job.path)
        self.assertIsNone(saved.data["items"][0]["output"])
        self.assertEqual(saved.data["items"][1]["status"], "exported")
        with Image.open(saved.data["items"][1]["output"]) as image:
            self.assertEqual(image.size, (32, 24))
        with patch("batch_queue.write_embedded_metadata") as writer:
            paths = saved.export()
        self.assertEqual(writer.call_count, 2)
        self.assertIn("a.jpg", paths[0].read_text())
        self.assertIn("b.jpg", paths[0].read_text())
        self.assertEqual(originals, [file.read_bytes() for file in self.files])

    def test_empty_export_selection_does_not_export_all(self):
        self.completed()
        with patch("batch_queue.write_embedded_metadata") as writer:
            with self.assertRaises(ValueError):
                self.job.export(selected=[])
        writer.assert_not_called()

    def test_invalid_edit_does_not_change_any_row(self):
        states = self.completed()
        before = self.job.snapshot()
        with self.assertRaises(ValueError):
            self.job.edit([s["id"] for s in states], "", "", "word")
        self.assertEqual(self.job.snapshot(), before)

    def test_bulk_keyword_edit_keeps_distinct_existing_titles_and_descriptions(self):
        from studio_library import edit_fields
        states = self.completed()
        ids = [item["id"] for item in states]
        edit_fields(self.job, {ids[0]}, {"title": "First", "description": "A"})
        edit_fields(self.job, {ids[1]}, {"title": "Second", "description": "B"})
        edit_fields(self.job, set(ids), {"keywords": "new, keywords"})
        items = BatchQueue.load(self.job.path).data["items"]
        self.assertEqual([(i["metadata"]["title"], i["metadata"]["description"]) for i in items],
                         [("First", "A"), ("Second", "B")])
        self.assertTrue(all(i["metadata"]["keywords"] == ["new", "keywords"] for i in items))

    def test_export_uses_reviewed_values_and_does_not_overwrite_old_csv(self):
        source_bytes = self.files[0].read_bytes()
        states = self.completed()
        self.job.edit([states[0]["id"]], "Edited title", "Edited description", "priority, subject")
        with patch("batch_queue.write_embedded_metadata") as writer:
            first = self.job.export()
            second = self.job.export()
        self.assertEqual(writer.call_args_list[0].kwargs["xmp_data"]["Xmp.dc.title"], "Edited title")
        self.assertIn("Edited title", first[0].read_text())
        self.assertTrue(set(first).isdisjoint(second))
        self.assertTrue(all(p.exists() for p in first + second))
        self.assertEqual(self.files[0].read_bytes(), source_bytes)

    def test_failed_jpg_write_publishes_no_csv_and_retains_review(self):
        self.completed()
        with patch("batch_queue.write_embedded_metadata", side_effect=OSError("locked")):
            with self.assertRaises(OSError):
                self.job.export()
        self.assertEqual(list((self.folder / "JPG-v3").glob("*.csv")), [])
        self.assertEqual(self.job.data["items"][0]["error"], "locked")
        self.assertIsNotNone(self.job.data["items"][0]["metadata"])

    def test_job_rejects_outputs_outside_jpg_folder(self):
        self.completed()
        self.job.data["items"][0]["output"] = str(self.files[0])
        self.job.save()
        with self.assertRaises(ValueError):
            BatchQueue.load(self.job.path)

    def worker_fixture(self):
        fixture = workflow_tests.WorkflowTests()
        fixture.setUp()
        fixture.options.update(folder=str(self.folder), complete_create_enabled=False)
        job = BatchQueue.create(self.folder, fixture.options, self.files)
        fixture.options["_batch_path"] = str(job.path)
        globals_ = fixture.app._process_worker.__func__.__globals__
        globals_.update(BatchQueue=BatchQueue, safe_output_path=safe_output_path,
                        parse_metadata_response=parse_metadata_response, clean_metadata=clean_metadata)
        prepared, analyzed = [], []
        def prepare(path, *args, output_path=None):
            prepared.append(path.name)
            Path(output_path).write_bytes(b"prepared image")
            return output_path
        def analyze(path, *args):
            analyzed.append(Path(path).name)
            return json.dumps({"title": "Generated title", "description": "Description", "keywords": ["word"]})
        fixture.app.gui_process_image_ai = prepare
        fixture.app.offline_metadata_generator.analyze = analyze
        return fixture, job, prepared, analyzed

    def test_stop_reopen_resume_skips_prepared_images_and_defers_export(self):
        fixture, job, prepared, analyzed = self.worker_fixture()
        original = fixture.app.gui_process_image_ai
        def stop_after_prepare(*args, **kwargs):
            result = original(*args, **kwargs)
            fixture.app.stop_event.set()
            return result
        fixture.app.gui_process_image_ai = stop_after_prepare
        fixture.app.process_worker(fixture.options)
        self.assertEqual(prepared, ["a.jpg"])
        self.assertEqual(analyzed, [])
        # A new worker load reads only durable state, as after restarting the app.
        fixture.app.stop_event.clear()
        fixture.app.gui_process_image_ai = original
        fixture.app.process_worker(fixture.options)
        self.assertEqual(prepared, ["a.jpg", "b.jpg"])
        self.assertEqual(analyzed, ["a.jpg", "b.jpg"])
        self.assertEqual(fixture.exports, [])
        saved = BatchQueue.load(job.path)
        self.assertTrue(all(i["done"] and i["status"] == "review" for i in saved.data["items"]))
        fixture.app.process_worker(fixture.options)
        self.assertEqual(len(prepared), 2)
        self.assertEqual(len(analyzed), 2)

    def test_retry_only_selected_failed_item(self):
        fixture, job, prepared, analyzed = self.worker_fixture()
        fixture.options["_selected"] = [job.data["items"][1]["id"]]
        fixture.app.process_worker(fixture.options)
        self.assertEqual(prepared, ["b.jpg"])
        self.assertEqual(analyzed, ["b.jpg"])
        saved = BatchQueue.load(job.path)
        self.assertFalse(saved.data["items"][0]["done"])
        self.assertTrue(saved.data["items"][1]["done"])

    def test_creation_checkpoint_failure_does_not_schedule_regeneration(self):
        for failure in ("registration", "checkpoint"):
            with self.subTest(failure=failure):
                fixture, job, _, _ = self.worker_fixture()
                fixture.options["complete_create_enabled"] = True
                fixture.app.collect_image_files = lambda _: self.files
                original_save = BatchQueue.save
                def save(batch):
                    if batch.data["creation"] == "done":
                        raise OSError("checkpoint unavailable")
                    return original_save(batch)
                if failure == "registration":
                    failing = patch.object(BatchQueue, "add_files", side_effect=OSError("registration failed"))
                else:
                    failing = patch.object(BatchQueue, "save", save)
                with failing:
                    fixture.app.process_worker(fixture.options)
                recovered = BatchQueue.load(job.path)
                self.assertEqual(recovered.data["creation"], "running")
                self.assertEqual(fixture.events.count("generate"), 1)
                # Same adoption performed by the queue recovery UI.
                recovered.add_files(self.files)
                recovered.data["creation"] = "done"
                recovered.save()
                fixture.app.process_worker(fixture.options)
                self.assertEqual(fixture.events.count("generate"), 1)

    def test_failed_generation_can_still_be_retried(self):
        fixture, job, _, _ = self.worker_fixture()
        fixture.options["complete_create_enabled"] = True
        fixture.raise_at = "generate"
        fixture.app.process_worker(fixture.options)
        self.assertEqual(BatchQueue.load(job.path).data["creation"], "pending")

    def test_new_batch_keeps_hand_written_metadata(self):
        states = self.completed()                       # AI-style rows, not edited by hand
        self.job.edit([states[0]["id"]], "My title", "My description", "mine, words")
        fresh = BatchQueue.create(self.folder, {"mode": "2"}, self.files, inherit=self.job)
        first, second = fresh.data["items"]
        self.assertEqual(first["metadata"]["title"], "My title")
        self.assertTrue(first["done"] and first["manual"] and first["status"] == "review")
        self.assertEqual(first["output"], self.job.data["items"][0]["output"])
        self.assertTrue(second["metadata"] is None and not second["done"])
        self.files[0].write_bytes(b"a different picture")
        changed = BatchQueue.create(self.folder, {"mode": "2"}, self.files, inherit=self.job)
        self.assertIsNone(changed.data["items"][0]["metadata"])

    def test_complete_process_upscales_inherited_manual_rows(self):
        for existing_output in (False, True):
            with self.subTest(existing_output=existing_output):
                fixture, previous, prepared, analyzed = self.worker_fixture()
                if existing_output:
                    fixture.app.process_worker(fixture.options)
                    previous = BatchQueue.load(previous.path)
                    prepared.clear()
                    analyzed.clear()
                previous.edit([i["id"] for i in previous.data["items"]],
                              "Hand written", "My description", "mine, words")
                fresh = BatchQueue.create(self.folder, fixture.options, self.files, inherit=previous)
                fixture.options["_batch_path"] = str(fresh.path)
                fixture.app.process_worker(fixture.options)
                saved = BatchQueue.load(fresh.path)
                self.assertEqual(prepared, ["a.jpg", "b.jpg"])
                self.assertEqual(analyzed, [])
                self.assertTrue(all(i["done"] and Path(i["output"]).is_file() for i in saved.data["items"]))
                self.assertTrue(all(i["metadata"]["title"] == "Hand written" and i["manual"] for i in saved.data["items"]))

    def test_missing_jpg_recovery_keeps_manual_metadata_without_ai(self):
        fixture, job, prepared, analyzed = self.worker_fixture()
        fixture.app.process_worker(fixture.options)
        job = BatchQueue.load(job.path)
        ident = job.data["items"][0]["id"]
        job.edit([ident], "Unique title", "Unique description", "mine, words")
        Path(job.data["items"][0]["output"]).unlink()
        prepared.clear()
        analyzed.clear()
        fixture.app.process_worker(fixture.options)
        saved = BatchQueue.load(job.path)
        self.assertEqual(prepared, ["a.jpg"])
        self.assertEqual(analyzed, [])
        self.assertEqual(saved.data["items"][0]["metadata"],
                         clean_metadata("Unique title", "Unique description", "mine, words"))
        self.assertTrue(saved.data["items"][0]["done"])
        with patch("batch_queue.write_embedded_metadata"):
            paths = saved.export()
        self.assertIn("Unique title", paths[0].read_text())

    def test_complete_process_prepares_manual_rows_in_same_batch(self):
        fixture, job, prepared, analyzed = self.worker_fixture()
        job.edit([i["id"] for i in job.data["items"]], "Manual", "Description", "manual")
        fixture.app.process_worker(fixture.options)
        self.assertEqual(prepared, ["a.jpg", "b.jpg"])
        self.assertEqual(analyzed, [])

    def test_resume_after_manual_export_runs_upscale_once_and_keeps_original_export(self):
        from PIL import Image
        fixture, job, _, analyzed = self.worker_fixture()
        source = self.files[0]
        Image.new("RGB", (80, 40), "red").save(source)
        job = BatchQueue.create(self.folder, fixture.options, [source])
        fixture.options["_batch_path"] = str(job.path)
        job.edit([job.data["items"][0]["id"]], "Manual title", "", "red")
        with patch("batch_queue.write_embedded_metadata"):
            job.export()
        item = job.data["items"][0]
        original = Path(item["output"])
        before = original.read_bytes()
        fixture.app.gui_process_image_ai = Mock(side_effect=OSError("Upscaler unavailable"))
        fixture.app.process_worker(fixture.options)
        failed = BatchQueue.load(job.path)
        self.assertEqual(failed.data["items"][0]["output"], str(original))
        self.assertTrue(failed.data["items"][0]["done"])
        self.assertEqual(failed.data["items"][0]["status"], "exported")
        with patch("batch_queue.write_embedded_metadata"):
            self.assertIn("Manual title", failed.export()[0].read_text())
        calls = []
        def upscale(path, enabled, *args, output_path):
            self.assertTrue(enabled)
            calls.append(path)
            with Image.open(path) as image:
                image.resize((160, 80)).save(output_path, "JPEG")
            return output_path
        fixture.app.gui_process_image_ai = upscale
        for _ in range(2):
            fixture.app.process_worker(fixture.options)
        saved = BatchQueue.load(job.path).data["items"][0]
        self.assertEqual(calls, [source])
        self.assertEqual(analyzed, [])
        self.assertTrue(saved["done"])
        self.assertEqual(saved["metadata"]["title"], "Manual title")
        self.assertEqual(original.read_bytes(), before)
        with Image.open(saved["output"]) as image:
            self.assertEqual(image.size, (160, 80))

    def test_legacy_manual_export_keeps_enlarged_images_and_schedules_plain_copies(self):
        from PIL import Image
        for source in self.files:
            Image.new("RGB", (80, 40)).save(source)
        job = BatchQueue.create(self.folder, {"mode": "3", "complete_upscale_enabled": True}, self.files)
        job.edit([i["id"] for i in job.data["items"]], "Manual", "", "word")
        for item, size in zip(job.data["items"], [(80, 40), (160, 80)]):
            target = safe_output_path(item["source"])
            Image.new("RGB", size).save(target)
            job.update(item, output=target, target=target, status="exported")
        copy, enlarged = BatchQueue.load(job.path).states(require_upscale=True)
        self.assertFalse(copy["done"])
        self.assertIsNone(copy["output"])
        self.assertTrue(enlarged["done"])
        self.assertTrue(enlarged["output"].is_file())

    def test_workspace_reupscale_stop_failure_and_retry_keep_the_last_export(self):
        fixture, job, prepared, _ = self.worker_fixture()
        ident = job.data["items"][0]["id"]
        fixture.options.update(_workspace=True, _selected=[ident])
        fixture.app.process_worker(fixture.options)
        first = BatchQueue.load(job.path)
        with patch("batch_queue.write_embedded_metadata"):
            first.export([ident])
        original = first.data["items"][0]
        previous = Path(original["output"])
        fixture.options["upscale_multiplier"] = "4x"
        fixture.raise_at = "load"
        fixture.app.process_worker(fixture.options)
        fixture.raise_at = None
        prepare = fixture.app.gui_process_image_ai
        def stop(*args, **kwargs):
            fixture.app.stop_event.set()
            raise InterruptedError()
        for action in ("failed", "stopped"):
            if action == "stopped":
                fixture.app.gui_process_image_ai = stop
                fixture.app.process_worker(fixture.options)
            saved = BatchQueue.load(job.path)
            row = saved.data["items"][0]
            for key in ("done", "status", "metadata", "output", "upscale_profile"):
                self.assertEqual(row[key], original[key])
            with patch("batch_queue.write_embedded_metadata"):
                self.assertEqual(len(saved.export([ident])), 2)
        fixture.app.stop_event.clear()
        fixture.app.gui_process_image_ai = prepare
        fixture.app.process_worker(fixture.options)
        fixture.app.process_worker(fixture.options)
        new = BatchQueue.load(job.path).data["items"][0]
        self.assertEqual(prepared, ["a.jpg", "a.jpg"])
        self.assertEqual(new["upscale_profile"][2], 4)
        self.assertNotEqual(new["output"], str(previous))
        self.assertTrue(previous.is_file())

    def test_stopping_first_upscale_keeps_manual_text_exportable(self):
        fixture, job, prepared, _ = self.worker_fixture()
        job.path = job.path.with_name("workspace.json")
        ident = job.data["items"][0]["id"]
        job.edit([ident], "Hand written", "Details", ["blue"])
        fixture.options.update(_workspace=True, _selected=[ident], _batch_path=str(job.path))
        fixture.stop_at = "load"
        fixture.app.process_worker(fixture.options)
        saved = BatchQueue.load(job.path)
        self.assertEqual(prepared, [])
        self.assertTrue(saved.data["items"][0]["done"])
        with patch("batch_queue.write_embedded_metadata"):
            self.assertIn("Hand written", saved.export([ident])[0].read_text())

    def test_replaced_source_never_reaches_preparation_or_analysis(self):
        fixture, job, prepared, analyzed = self.worker_fixture()
        job.path = job.path.with_name("workspace.json")
        job.save()
        fixture.options.update(_workspace=True, _batch_path=str(job.path))
        original = fixture.app.gui_process_image_ai
        sentinel = self.files[0].read_bytes()

        def substitute(source, *args, **kwargs):
            self.assertNotEqual(source, self.files[0])
            self.files[0].write_bytes(b"new first")
            self.files[1].write_bytes(b"new second")
            self.assertEqual(source.read_bytes(), sentinel)
            return original(source, *args, **kwargs)

        fixture.app.gui_process_image_ai = substitute
        fixture.app.process_worker(fixture.options)
        self.assertEqual(prepared, ["a.jpg"])
        self.assertEqual(analyzed, ["a.jpg"])
        self.assertIn("Source changed", BatchQueue.load(job.path).data["items"][1]["error"])

    def test_metadata_generation_skips_unresolved_imports_and_continues_batch(self):
        for issue in ("ambiguous_iptc", "inspection_error"):
            for regenerate in (False, True):
                with self.subTest(issue=issue, regenerate=regenerate):
                    fixture, job, prepared, analyzed = self.worker_fixture()
                    job.path = job.path.with_name("workspace.json")
                    first = job.data["items"][0]
                    first.update(error="Check original metadata")
                    first[issue] = True if issue == "ambiguous_iptc" else first["error"]
                    job.save()
                    fixture.options.update(_workspace=True, _batch_path=str(job.path),
                                           complete_upscale_enabled=False, _regenerate=regenerate)
                    fixture.app.process_worker(fixture.options)
                    self.assertEqual(prepared, ["b.jpg"])
                    skipped, finished = BatchQueue.load(job.path).data["items"]
                    self.assertEqual(analyzed, [Path(finished["output"]).name])
                    self.assertEqual(skipped, first)
                    self.assertTrue(finished["metadata"])
                    fixture.app.reset_ui.assert_called_once_with(success=False)

    def test_locked_output_does_not_prevent_processing_other_photos(self):
        fixture, job, prepared, analyzed = self.worker_fixture()
        job.path = job.path.with_name("workspace.json")
        first = job.data["items"][0]
        job.prepare_output(first, job._copy_jpg)
        job.edit([first["id"]], "Keep title", "Keep description", ["blue"])
        output = Path(first["output"])
        check_output = BatchQueue._check_output

        def lock_one(queue, state, target, **kwargs):
            if target == output:
                raise PermissionError("locked JPEG")
            return check_output(queue, state, target, **kwargs)

        fixture.options.update(_workspace=True, _batch_path=str(job.path))
        with patch.object(BatchQueue, "_check_output", lock_one):
            fixture.app.process_worker(fixture.options)
        self.assertEqual(prepared, ["b.jpg"])
        self.assertEqual(analyzed, ["b.jpg"])
        skipped, finished = BatchQueue.load(job.path).data["items"]
        self.assertIn("locked JPEG", skipped["error"])
        for key in ("metadata", "done", "output", "output_sha256", "status"):
            self.assertEqual(skipped[key], first[key])
        self.assertTrue(finished["done"])
        fixture.app.reset_ui.assert_called_once_with(success=False)

    def test_workspace_missing_upscale_preserves_ai_text_without_silent_downscale(self):
        fixture, job, prepared, analyzed = self.worker_fixture()
        job.path = job.path.with_name("workspace.json")
        job.save()
        ident = job.data["items"][0]["id"]
        fixture.options.update(_workspace=True, _batch_path=str(job.path), _selected=[ident])
        fixture.app.process_worker(fixture.options)
        previous = BatchQueue.load(job.path).data["items"][0]
        Path(previous["output"]).unlink()
        restored = BatchQueue.load(job.path)
        self.assertEqual(restored.data["items"][0]["metadata"], previous["metadata"])
        with self.assertRaisesRegex(FileNotFoundError, "Upscaled JPEG"):
            restored.export([ident])
        fixture.app.process_worker(fixture.options)
        self.assertEqual(prepared, ["a.jpg", "a.jpg"])
        self.assertEqual(analyzed, ["a.jpg"])
        current = BatchQueue.load(job.path).data["items"][0]
        self.assertEqual(current["metadata_revision"], previous["metadata_revision"])

    def test_workspace_reserves_missing_names_and_recovers_copies(self):
        other = self.folder / "a.png"
        Image.new("RGB", (16, 12), "red").save(other)
        self.job.path = self.job.path.with_name("workspace.json")
        self.job.add_files([other])
        blue, _, red = self.job.data["items"]
        self.job.edit([blue["id"]], "Blue", "", ["blue"])
        self.job.edit([red["id"]], "Red", "", ["red"])
        with patch("batch_queue.write_embedded_metadata"):
            self.job.export([blue["id"]])
            Path(blue["output"]).unlink()
            self.job.export([red["id"]])
            self.assertNotEqual(blue["output"], red["output"])
            job = BatchQueue.load(self.job.path)
            self.assertEqual(job.data["items"][0]["status"], "review")
            job.export()
            self.assertEqual(job.exported_count, 2)
            for row, channel in zip(job.data["items"][::2], [2, 0]):
                with Image.open(row["output"]) as image:
                    self.assertGreater(image.getpixel((0, 0))[channel], 240)

    def test_workspace_refuses_replaced_output_and_preserves_foreign_file(self):
        self.job.path = self.job.path.with_name("workspace.json")
        row = self.job.data["items"][0]
        self.job.edit([row["id"]], "Blue", "", ["blue"])
        with patch("batch_queue.write_embedded_metadata"):
            self.job.export()
            previous = Path(row["output"])
            previous.write_bytes(b"someone else's image")
            with self.assertRaisesRegex(ValueError, "JPEG changed"):
                with self.job.verified_output(row):
                    self.fail("A foreign image was accepted for AI analysis")
            self.job.export()
            self.assertNotEqual(previous, Path(row["output"]))
            self.assertEqual(previous.read_bytes(), b"someone else's image")

    def test_workspace_checks_directory_before_publication_and_detaches_unsafe_paths(self):
        self.job.path = self.job.path.with_name("workspace.json")
        row = self.job.data["items"][0]
        self.job.edit([row["id"]], "Safe title", "", ["blue"])
        destination = self.folder.resolve() / "JPG-v3"
        elsewhere = self.folder.resolve() / "elsewhere"
        resolve = Path.resolve

        def redirect(path, *args, **kwargs):
            if path == destination or path.parent == destination:
                return elsewhere / path.relative_to(destination)
            return resolve(path, *args, **kwargs)

        prepare = Mock()
        with patch.object(Path, "resolve", redirect):
            with self.assertRaisesRegex(ValueError, "redirected"):
                self.job.export([row["id"]], prepare)
            prepare.assert_not_called()
            self.assertFalse(destination.exists())
            self.job.update(row, output=destination / "old.jpg", target=destination / "old.jpg")
            reopened = BatchQueue.load(self.job.path).data["items"][0]
            self.assertIsNone(reopened["output"])
            self.assertEqual(reopened["metadata"]["title"], "Safe title")

    def test_csv_failed_after_writing_jpeg_keeps_current_hash_and_review(self):
        self.job.path = self.job.path.with_name("workspace.json")
        row = self.job.data["items"][0]
        self.job.edit([row["id"]], "Safe title", "", ["blue"])
        def write(path, **kwargs):
            staged = path.with_suffix(".stage")
            staged.write_bytes(b"tagged image")
            kwargs["before_replace"](path, staged)
            staged.replace(path)
        with patch("batch_queue.write_embedded_metadata", side_effect=write), \
                patch("batch_queue.write_stock_csv_files", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "1 JPEG saved"):
                self.job.export()
        recovered = BatchQueue.load(self.job.path)
        item = recovered.data["items"][0]
        self.assertEqual(item["status"], "review")
        self.assertFalse(recovered.data["exports"])
        with recovered.verified_output(item) as snapshot:
            self.assertEqual(snapshot.read_bytes(), b"tagged image")

    def test_interrupted_export_recovers_only_expected_upscaled_jpeg(self):
        replace = os.replace
        for point in ("before_replace", "after_replace", "foreign"):
            with self.subTest(point=point):
                job = BatchQueue.create(self.folder, {}, self.files[:1])
                job.path = job.path.with_name("workspace.json")
                row, = job.data["items"]
                job.prepare_output(row, lambda src, dest: Image.new("RGB", (32, 24), "blue").save(dest, "JPEG"),
                                   upscale=True)
                job.edit([row["id"]], "Title", "", ["blue"])
                target = Path(row["output"])
                original = target.read_bytes()

                def interrupt(staged, destination):
                    if Path(destination) != target:
                        return replace(staged, destination)
                    if point != "before_replace":
                        replace(staged, destination)
                    if point == "foreign":
                        target.write_bytes(b"unrelated")
                    raise KeyboardInterrupt

                with patch("embedded_metadata.os.replace", side_effect=interrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        job.export()
                if point == "after_replace":
                    self.assertNotEqual(target.read_bytes(), original)
                elif point == "before_replace":
                    self.assertEqual(target.read_bytes(), original)
                loaded = BatchQueue.load(job.path)
                restored, = loaded.data["items"]
                self.assertEqual(restored["status"], "review")
                if point == "foreign":
                    with self.assertRaisesRegex(FileNotFoundError, "Upscaled JPEG"):
                        loaded.export()
                    self.assertEqual(target.read_bytes(), b"unrelated")
                else:
                    self.assertEqual(len(loaded.export()), 2)
                    self.assertEqual(Path(restored["output"]), target)
                    with Image.open(target) as exported:
                        self.assertEqual(exported.size, (32, 24))

    def test_old_online_profile_ignores_only_offline_controls(self):
        state = self.completed()[0]
        profile = ["Online", "Stable Fast Upscale", 2, 0.75, True]
        self.job.update(state, output_kind="upscaled", upscale_profile=profile)
        for limit, prepared in [(True, True), (False, False)]:
            candidate = ["Online", "Stable Fast Upscale", None, None, limit]
            item, = self.job.states([state["id"]], require_upscale=True, upscale_profile=candidate)
            self.assertEqual(item["done"], prepared)

    def test_publication_checkpoints_the_completed_online_order(self):
        state = self.job.states()[0]
        profile = ["Online", "Stable Creative Upscale", None, None, True]
        self.job.update(state, stability_job={"id": "test", "model": profile[1],
                                              "source_sha256": state["source_sha256"]})
        self.job.prepare_output(state, lambda src, dest: dest.write_bytes(b"finished"),
                                upscale=True, upscale_profile=profile)
        item = BatchQueue.load(self.job.path).data["items"][0]
        self.assertIsNone(item.get("stability_job"))
        self.assertEqual(Path(item["output"]).read_bytes(), b"finished")

    def test_latest_can_pick_the_newest_batch_of_one_mode(self):
        complete = BatchQueue.create(self.folder, {"mode": "3"}, self.files)
        self.assertEqual(BatchQueue.latest(self.folder, mode="2"), self.job.path)
        self.assertEqual(BatchQueue.latest(self.folder, mode="3"), complete.path)
        self.assertIsNone(BatchQueue.latest(self.folder, mode="1"))
        (self.folder / ".microstockforge-v3" / "broken.json").write_text("not json")
        self.assertEqual(BatchQueue.latest(self.folder, mode="3"), complete.path)

    def test_gallery_recovers_two_of_four_legacy_descriptions_across_modes(self):
        files = self.files + [self.folder / "c.jpg", self.folder / "d.jpg"]
        for source in files[2:]:
            source.write_bytes(b"photo")
        complete = BatchQueue.create(self.folder, {"mode": "3", "complete_upscale_enabled": True}, files)
        for item in complete.data["items"][:2]:
            output = safe_output_path(item["source"])
            output.write_bytes(b"upscaled")
            item.update(metadata=clean_metadata(Path(item["source"]).stem, "Details", ["one", "two"]),
                        manual=False, status="exported", done=True, output=str(output), target=str(output))
        complete.save()  # a legacy batch without per-image edit times
        saved_complete = complete.path.read_bytes()
        metadata = BatchQueue.open_gallery(self.folder, {"mode": "2"}, files)
        self.assertEqual(metadata.path, self.job.path)
        rows = metadata.data["items"]
        self.assertEqual([r["metadata"]["title"] if r["metadata"] else None for r in rows], ["a", "b", None, None])
        self.assertFalse(any(r.get("manual") or r.get("output") for r in rows))
        self.assertEqual(complete.path.read_bytes(), saved_complete)
        with patch("batch_queue.write_embedded_metadata"):
            csv = metadata.export()[0].read_text()
        self.assertEqual(len(csv.splitlines()), 3)
        self.assertTrue(set(r["output"] for r in rows[:2]).isdisjoint(
            r["output"] for r in complete.data["items"][:2]))
        self.assertEqual(complete.path.read_bytes(), saved_complete)

        metadata.edit([rows[0]["id"]], "Edited in Metadata", "", "edited, first")
        reopened = BatchQueue.open_gallery(self.folder, {"mode": "3"}, files)
        first, second = reopened.data["items"][:2]
        self.assertEqual(first["metadata"], clean_metadata("Edited in Metadata", "", "edited, first"))
        self.assertEqual(first["output"], complete.data["items"][0]["output"])
        self.assertEqual(first["status"], "review")
        self.assertEqual(second["status"], "exported")
        # An explicitly accepted regeneration is newer than the hand edit.
        reopened.update(first, metadata=clean_metadata("Regenerated", "", "new"), manual=False)
        after_restart = BatchQueue.open_gallery(self.folder, {"mode": "2"}, files)
        self.assertEqual(after_restart.data["items"][0]["metadata"]["title"], "Regenerated")
        self.assertFalse(after_restart.data["items"][0]["manual"])
        self.assertFalse(after_restart.sync_folder_metadata())

    def test_gallery_skips_replaced_source_and_prefers_legacy_hand_edits(self):
        older = BatchQueue.create(self.folder, {"mode": "3"}, self.files)
        for row in older.data["items"]:
            row.update(metadata=clean_metadata("Hand edit", "", "word"), manual=True)
        older.save()
        newer = BatchQueue.create(self.folder, {"mode": "3"}, self.files)
        for row in newer.data["items"]:
            row.update(metadata=clean_metadata("AI description", "", "other"))
        newer.save()
        self.files[1].write_bytes(b"different photo")
        gallery = BatchQueue.open_gallery(self.folder, {"mode": "2"}, self.files)
        first, replaced = gallery.data["items"]
        self.assertEqual(first["metadata"]["title"], "Hand edit")
        self.assertTrue(first["manual"])
        self.assertIsNone(replaced["metadata"])

    def test_shared_ai_metadata_does_not_skip_upscale_or_repeat_analysis(self):
        fixture, complete, prepared, analyzed = self.worker_fixture()
        self.completed()
        complete = BatchQueue.open_gallery(self.folder, fixture.options, self.files, current=complete)
        self.assertTrue(all(i["metadata"] and not i["done"] for i in complete.data["items"]))
        with patch("batch_queue.write_embedded_metadata"):
            complete.export(selected=[complete.data["items"][0]["id"]])
        self.assertFalse(complete.data["items"][0]["done"])
        fixture.app.process_worker(fixture.options)
        rows = BatchQueue.load(complete.path).data["items"]
        self.assertEqual(prepared, ["a.jpg", "b.jpg"])
        self.assertEqual(analyzed, [])
        self.assertTrue(all(i["done"] and i["output_kind"] == "upscaled" for i in rows))
        self.assertTrue(all(i["metadata"]["title"] == "Original title" for i in rows))

    def regeneration_fixture(self):
        fixture, job, prepared, analyzed = self.worker_fixture()
        fixture.app.process_worker(fixture.options)     # first run: both rows finished
        ids = [i["id"] for i in job.data["items"]]
        fixture.options.update(_selected=ids, _regenerate=True)
        fixture.app.reset_ui.reset_mock()
        return fixture, job

    def test_stopped_regeneration_keeps_rows_finished_and_exportable(self):
        fixture, job = self.regeneration_fixture()
        def stop(path, *args):
            fixture.app.stop_event.set()
            raise RuntimeError("stopped")
        fixture.app.offline_metadata_generator.analyze = stop
        fixture.app.process_worker(fixture.options)
        saved = BatchQueue.load(job.path)
        self.assertEqual([(i["done"], i["status"], i["error"], i["metadata"]["title"]) for i in saved.data["items"]],
                         [(True, "review", "", "Generated title")] * 2)
        with patch("batch_queue.write_embedded_metadata"):
            saved.export()
        self.assertEqual(saved.export_errors, [])
        self.assertEqual([i["status"] for i in saved.data["items"]], ["exported", "exported"])

    def test_failed_regeneration_keeps_previous_metadata_and_reports_error(self):
        fixture, job = self.regeneration_fixture()
        def fail(path, *args):
            raise RuntimeError("API down")
        fixture.app.offline_metadata_generator.analyze = fail
        fixture.app.process_worker(fixture.options)
        saved = BatchQueue.load(job.path).data["items"]
        self.assertTrue(all(i["done"] and i["status"] == "review" for i in saved))
        self.assertTrue(all(i["metadata"]["title"] == "Generated title" for i in saved))
        self.assertTrue(all("API down" in i["error"] for i in saved))
        fixture.app.reset_ui.assert_called_once_with(success=False)

    def test_selected_regeneration_keeps_other_manual_metadata(self):
        fixture, job, prepared, analyzed = self.worker_fixture()
        ids = [i["id"] for i in job.data["items"]]
        job.edit(ids, "Manual", "Description", "manual")
        fixture.options.update(_selected=[ids[0]], _regenerate=True)
        fixture.app.process_worker(fixture.options)
        saved = BatchQueue.load(job.path)
        self.assertEqual(prepared, ["a.jpg"])
        self.assertEqual(analyzed, ["a.jpg"])
        self.assertEqual(saved.data["items"][0]["metadata"]["title"], "Generated title")
        self.assertEqual(saved.data["items"][1]["metadata"]["title"], "Manual")

    def test_stop_during_metadata_leaves_row_waiting_not_failed(self):
        fixture, job, prepared, analyzed = self.worker_fixture()
        def analyze_then_stop(path, *args):
            fixture.app.stop_event.set()
            raise RuntimeError("stopped")
        fixture.app.offline_metadata_generator.analyze = analyze_then_stop
        fixture.app.process_worker(fixture.options)
        saved = BatchQueue.load(job.path).data["items"]
        self.assertEqual([i["status"] for i in saved], ["prepared", "prepared"])
        self.assertEqual([i["error"] for i in saved], ["", ""])

    def test_missing_source_keeps_batch_incomplete(self):
        fixture, job, prepared, analyzed = self.worker_fixture()
        self.files[0].unlink()
        fixture.app.process_worker(fixture.options)
        self.assertEqual(prepared, ["b.jpg"])
        self.assertEqual(analyzed, ["b.jpg"])
        fixture.app.reset_ui.assert_called_once_with(success=False)
        self.assertEqual(BatchQueue.load(job.path).data["items"][0]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
