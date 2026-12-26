"""Exercise paid request recovery and redaction using only synthetic local images."""
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import requests

from app import FinalStockAIEnhancerApp as Studio
from ai_backends import APIError, generate_online_image, safe_api_error
from batch_queue import BatchQueue


class Worker:
    _process_worker = Studio._process_worker
    gui_process_image_ai = Studio.gui_process_image_ai
    gui_analyze_image_core = Studio.gui_analyze_image_core
    load_image_path = Studio.load_image_path
    _split_profile = staticmethod(Studio._split_profile)
    offline_metadata_generator = image_generator = None

    def __init__(self):
        self.stop_event = threading.Event()
        self.log = Mock()
        self.t = lambda key: key
        self.set_progress = Mock()
        self._pause = Mock(return_value=True)
        self.gemini_pacer = Mock()


class OnlineSafetyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.worker = Worker()
        for stub in (patch("app.release_accelerator_memory"), patch("app.transfer_metadata"),
                     patch("requests.sessions.Session.send", side_effect=AssertionError("Unexpected network"))):
            stub.start()
            self.addCleanup(stub.stop)
        src = self.folder / "photo.jpg"
        Image.new("RGB", (32, 32), "red").save(src)
        self.job = BatchQueue.create(self.folder, {}, [src])
        self.job.path = self.job.path.with_name("workspace.json")
        self.job.save()
        self.options = dict(
            _workspace=True, _batch_path=str(self.job.path), mode="3", language="English",
            folder=str(self.folder), provider="OpenAI", model="test", complete_create_enabled=False,
            complete_upscale_enabled=True, complete_upscale_mode="Online", complete_metadata_enabled=False,
            complete_upscale_model="Stable Creative Upscale", complete_metadata_mode="Online",
            complete_metadata_model="OpenAI | test", upscale_multiplier="2x", face_fix_weight=.25,
            limit_file_size=False, google_api_key="test-key", openai_api_key="test-key",
            stability_api_key="test-key",
        )
        self.accepted = Mock(status_code=200, headers={})
        self.accepted.json.return_value = {"id": "result-1"}
        self.delivered = Mock(status_code=200, content=src.read_bytes())

    def rows(self):
        return BatchQueue.load(self.job.path).data["items"]

    def add_second_image(self):
        second = self.folder / "other.jpg"
        second.write_bytes(self.delivered.content)
        self.job.add_files([second])
        self.job.save()

    def test_retry_resumes_same_job_across_network_and_server_errors(self):
        polls = [requests.Timeout("test-key"), Mock(status_code=503), self.delivered]
        with patch("requests.post", return_value=self.accepted) as post, patch("requests.get", side_effect=polls) as get:
            self.assertTrue(self.worker._process_worker(self.options))
        post.assert_called_once()
        self.assertEqual(len(get.call_args_list), 3)
        self.assertTrue(all(call.args[0].endswith("/results/result-1") for call in get.call_args_list))
        self.assertNotIn("test-key", str(self.worker.log.call_args_list))
        self.assertIsNone(self.rows()[0].get("stability_job"))

    def test_stop_after_submission_persists_id_before_polling(self):
        def accepted(*args, **kwargs):
            self.worker.stop_event.set()
            return self.accepted

        with patch("requests.post", side_effect=accepted) as post, patch("requests.get", return_value=self.delivered) as get:
            self.assertFalse(self.worker._process_worker(self.options))
            self.assertEqual(self.rows()[0]["stability_job"]["id"], "result-1")
            get.assert_not_called()
            self.worker = Worker()
            self.assertTrue(self.worker._process_worker(self.options))
            post.assert_called_once()
            get.assert_called_once()

    def test_lost_post_response_requires_explicit_new_order(self):
        with patch("requests.post", side_effect=requests.Timeout("lost")) as post:
            self.assertFalse(self.worker._process_worker(self.options))
            self.assertFalse(self.worker._process_worker(self.options))
            post.assert_called_once()
        row, = self.rows()
        self.assertTrue(row["stability_job"]["confirm"])
        self.options["_confirmed_orders"] = {row["id"]}
        with patch("requests.post", return_value=self.accepted), patch("requests.get", return_value=self.delivered):
            self.assertTrue(self.worker._process_worker(self.options))

    def test_missing_result_cannot_trigger_automatic_reorder(self):
        with patch("requests.post", return_value=self.accepted) as post, patch("requests.get", return_value=Mock(status_code=404)):
            self.assertFalse(self.worker._process_worker(self.options))
            self.assertFalse(self.worker._process_worker(self.options))
            post.assert_called_once()
        self.worker._pause.assert_not_called()
        self.assertTrue(self.rows()[0]["stability_job"]["confirm"])

    def test_hidden_offline_settings_do_not_reorder_online_upscale(self):
        with patch("requests.post", return_value=self.accepted) as post, patch("requests.get", return_value=self.delivered):
            self.assertTrue(self.worker._process_worker(self.options))
            self.options.update(upscale_multiplier="4x", face_fix_weight=.95)
            self.assertTrue(self.worker._process_worker(self.options))
            old = BatchQueue.load(self.job.path)
            old.data["items"][0]["upscale_profile"][2:4] = [3, .7]
            old.save()
            self.assertTrue(self.worker._process_worker(self.options))
            post.assert_called_once()

    def test_invalid_regeneration_keeps_manual_text_and_revision(self):
        row, = self.job.data["items"]
        self.job.edit([row["id"]], "My text", "Original", ["red"])
        revision = row["metadata_revision"]
        self.options.update(complete_upscale_enabled=False, complete_metadata_enabled=True, _regenerate=True)
        response = Mock(status_code=200)
        response.json.return_value = {"choices": [{"message": {
            "content": '{"title":null,"description":null,"keywords":[null,{}]}'
        }}]}
        with patch("requests.post", return_value=response) as post:
            self.assertFalse(self.worker._process_worker(self.options))
        post.assert_called_once()
        self.worker._pause.assert_not_called()
        saved, = self.rows()
        self.assertTrue(saved["manual"] and saved["done"])
        self.assertEqual(saved["metadata"], row["metadata"])
        self.assertEqual(saved["metadata_revision"], revision)

    def test_auth_failure_does_not_repeat_or_echo_raw_response(self):
        self.add_second_image()
        self.options.update(complete_upscale_enabled=False, complete_metadata_enabled=True)
        with patch("requests.post", return_value=Mock(status_code=401, text="Raw response test-key")) as post:
            self.assertFalse(self.worker._process_worker(self.options))
            post.assert_called_once()
        self.worker._pause.assert_not_called()
        self.assertTrue(all("401" in row["error"] for row in self.rows()))
        for value in ("test-key", "Raw response"):
            self.assertNotIn(value, self.job.path.read_text(encoding="utf-8"))
            self.assertNotIn(value, str(self.worker.log.call_args_list))

    def test_bad_request_is_local_to_one_image(self):
        self.add_second_image()
        self.options.update(complete_upscale_enabled=False, complete_metadata_enabled=True,
                            complete_metadata_model="Google Gemini | test")
        response = Mock(status_code=200)
        response.json.return_value = {"candidates": [{"content": {"parts": [
            {"text": '{"title":"Red","keywords":["red"]}'}]}}]}
        with patch("requests.post", side_effect=[Mock(status_code=400), response]) as post:
            self.assertFalse(self.worker._process_worker(self.options))
        self.assertEqual(post.call_count, 2)
        self.worker._pause.assert_not_called()
        first, second = self.rows()
        self.assertIn("400", first["error"])
        self.assertEqual(second["metadata"]["title"], "Red")

    def test_invalid_key_never_reaches_network_logs_or_batch(self):
        self.add_second_image()
        self.options.update(stability_api_key="test-key\n")
        with patch("requests.post") as post:
            self.assertFalse(self.worker._process_worker(self.options))
            with self.assertRaises(APIError):
                generate_online_image(provider="OpenAI", model_choice="test", api_key="test-key\n", prompt="p")
            post.assert_not_called()
        self.worker._pause.assert_not_called()
        self.assertNotIn("test-key", self.job.path.read_text(encoding="utf-8"))
        self.assertNotIn("test-key", str(self.worker.log.call_args_list))
        self.assertNotIn("test-key", safe_api_error(requests.exceptions.InvalidHeader("Bearer test-key")))

    def test_metadata_retries_only_transient_errors_in_one_budget(self):
        self.options.update(complete_upscale_enabled=False, complete_metadata_enabled=True)
        limited = Mock(status_code=429, text="", headers={"retry-after": "9"})
        with patch("requests.post", return_value=limited) as post:
            self.assertFalse(self.worker._process_worker(self.options))
        self.assertEqual(post.call_count, 5)
        self.assertEqual([call.args[0] for call in self.worker._pause.call_args_list], [9] * 4)
        self.assertIn("429", self.rows()[0]["error"])

    def test_stability_forbidden_prevents_requests_for_remaining_images(self):
        self.add_second_image()
        with patch("requests.post", return_value=Mock(status_code=403, text="test-key")) as post:
            self.assertFalse(self.worker._process_worker(self.options))
            post.assert_called_once()
        self.worker._pause.assert_not_called()
        self.assertTrue(all("403" in row["error"] and not row.get("stability_job") for row in self.rows()))
        self.assertNotIn("test-key", self.job.path.read_text(encoding="utf-8"))
