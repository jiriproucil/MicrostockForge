"""Compute engine, face restoration, upscaling and output helpers."""

import base64
import io
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import ai_backends
from ai_backends import generate_online_image, nearest_aspect_ratio, stability_upscale
from microstock_utils import (
    blend_face_restoration,
    canonical_compute_engine,
    parse_trend_rows,
    write_json_atomic,
)

try:
    import numpy as np
except ImportError:  # the helper itself needs numpy; skip its tests without it
    np = None


def _jpeg_bytes(size=(8, 8), color="blue"):
    output = io.BytesIO()
    Image.new("RGB", size, color).save(output, "JPEG")
    return output.getvalue()


class FakeResponse:
    def __init__(self, status_code=200, *, content=b"", json_data=None, content_type=""):
        self.status_code = status_code
        self.content = content
        self.text = ""
        self.headers = {"content-type": content_type} if content_type else {}
        self._json = json_data

    def json(self):
        return self._json


class ComputeEngineTests(unittest.TestCase):
    def test_czech_automatic_label_maps_to_auto(self):
        self.assertEqual(canonical_compute_engine("Automaticky"), "Auto")
        self.assertEqual(canonical_compute_engine("  automaticky "), "Auto")

    def test_english_and_empty_values_map_to_auto(self):
        self.assertEqual(canonical_compute_engine("Auto"), "Auto")
        self.assertEqual(canonical_compute_engine(""), "Auto")
        self.assertEqual(canonical_compute_engine(None), "Auto")

    def test_explicit_engines_are_left_unchanged(self):
        for label in ("CUDA (Nvidia GPU)", "CPU", "MPS (Apple)", "NPU / AMD (DirectML)"):
            self.assertEqual(canonical_compute_engine(label), label)


@unittest.skipIf(np is None, "numpy is not installed")
class FaceRestorationBlendTests(unittest.TestCase):
    def setUp(self):
        self.original = np.zeros((4, 4, 3), dtype=np.uint8)
        self.restored = np.full((4, 4, 3), 200, dtype=np.uint8)

    def test_full_strength_returns_restored_image(self):
        self.assertTrue(np.array_equal(blend_face_restoration(self.original, self.restored, 1.0), self.restored))

    def test_zero_strength_returns_original_image(self):
        self.assertTrue(np.array_equal(blend_face_restoration(self.original, self.restored, 0.0), self.original))

    def test_intermediate_strength_mixes_both_images(self):
        mixed = blend_face_restoration(self.original, self.restored, 0.25)
        self.assertEqual(mixed.dtype, np.uint8)
        self.assertTrue((mixed == 50).all())

    def test_out_of_range_strength_is_clamped(self):
        self.assertTrue(np.array_equal(blend_face_restoration(self.original, self.restored, 7), self.restored))
        self.assertTrue(np.array_equal(blend_face_restoration(self.original, self.restored, -1), self.original))

    def test_missing_or_mismatched_result_is_handled(self):
        self.assertIs(blend_face_restoration(self.original, None, 0.5), self.original)
        other_size = np.full((2, 2, 3), 9, dtype=np.uint8)
        self.assertIs(blend_face_restoration(self.original, other_size, 0.5), other_size)


class StabilityUpscaleTests(unittest.TestCase):
    def test_stop_with_delivered_image_keeps_fast_and_creative_results(self):
        for mode in ("fast", "creative", "conservative"):
            with self.subTest(mode=mode):
                stop = threading.Event()
                def delivered(*args, **kwargs):
                    stop.set()
                    return FakeResponse(content=_jpeg_bytes((9, 7)), content_type="image/jpeg")
                def submit(*args, **kwargs):
                    return FakeResponse(json_data={"id": "id"}) if mode == "creative" else delivered()
                with patch("requests.post", side_effect=submit), patch("requests.get", side_effect=delivered) as get:
                    result = stability_upscale(Image.new("RGB", (4, 4)), api_key="test", model_choice=mode,
                                               stop_event=stop)
                self.assertEqual(result.size, (9, 7))
                self.assertEqual(get.call_count, int(mode == "creative"))

    def _run(self, mode, post_response, get_responses=(), image_size=(8, 8)):
        calls = {"post": [], "get": []}
        pending = list(get_responses)

        def post(url, **kwargs):
            calls["post"].append((url, kwargs))
            return post_response

        def get(url, **kwargs):
            calls["get"].append((url, kwargs))
            return pending.pop(0)

        fake_requests = types.SimpleNamespace(post=post, get=get)
        with patch.dict(sys.modules, {"requests": fake_requests}), patch.object(ai_backends.time, "sleep"):
            image = stability_upscale(Image.new("RGB", image_size), api_key="key", model_choice=mode)
        return image, calls

    def test_fast_upscale_returns_the_image_bytes(self):
        image, calls = self._run("Stable Fast Upscale", FakeResponse(content=_jpeg_bytes((6, 6))))
        self.assertEqual(image.size, (6, 6))
        self.assertTrue(calls["post"][0][0].endswith("/upscale/fast"))

    def test_conservative_upscale_accepts_an_immediate_json_image(self):
        encoded = base64.b64encode(_jpeg_bytes((5, 5))).decode()
        response = FakeResponse(json_data={"image": encoded, "finish_reason": "SUCCESS"})
        image, calls = self._run("Stable Conservative Upscale", response)
        self.assertEqual(image.size, (5, 5))
        self.assertEqual(calls["get"], [])

    def test_conservative_upscale_accepts_raw_image_bytes(self):
        response = FakeResponse(content=_jpeg_bytes((7, 7)), content_type="image/jpeg")
        image, _ = self._run("Stable Conservative Upscale", response)
        self.assertEqual(image.size, (7, 7))

    def test_creative_upscale_polls_until_the_result_is_ready(self):
        response = FakeResponse(json_data={"id": "abc123"})
        polls = [FakeResponse(202), FakeResponse(content=_jpeg_bytes((9, 9)))]
        image, calls = self._run("Stable Creative Upscale", response, polls)
        self.assertEqual(image.size, (9, 9))
        self.assertEqual(len(calls["get"]), 2)
        self.assertTrue(calls["get"][0][0].endswith("/results/abc123"))

    def test_response_without_image_or_id_is_reported(self):
        with self.assertRaises(RuntimeError):
            self._run("Stable Creative Upscale", FakeResponse(json_data={"status": "ok"}))

    def test_fast_and_creative_reject_inputs_above_one_megapixel_before_uploading(self):
        for mode in ("Stable Fast Upscale", "Stable Creative Upscale"):
            with self.subTest(mode=mode):
                fake_requests = types.SimpleNamespace(
                    post=lambda *a, **k: self.fail("The oversized image must not be uploaded."),
                    get=lambda *a, **k: self.fail("No polling expected."),
                )
                with patch.dict(sys.modules, {"requests": fake_requests}):
                    with self.assertRaisesRegex(ValueError, "Conservative"):
                        stability_upscale(Image.new("RGB", (1200, 900)), api_key="key", model_choice=mode)

    def test_conservative_upscale_is_not_limited_to_one_megapixel(self):
        encoded = base64.b64encode(_jpeg_bytes((4, 4))).decode()
        response = FakeResponse(json_data={"image": encoded})
        image, _ = self._run("Stable Conservative Upscale", response, image_size=(1200, 900))
        self.assertEqual(image.size, (4, 4))


class AspectRatioTests(unittest.TestCase):
    def test_ui_resolutions_map_to_supported_ratios(self):
        expected = {
            (1024, 1024): "1:1",
            (768, 768): "1:1",
            (1216, 832): "3:2",
            (832, 1216): "2:3",
            (1920, 1080): "16:9",
            (1080, 1920): "9:16",
        }
        for size, ratio in expected.items():
            with self.subTest(size=size):
                self.assertEqual(nearest_aspect_ratio(*size), ratio)

    def _capture_post(self, provider, model_choice, aspect_ratio):
        captured = {}
        image_bytes = _jpeg_bytes()
        if provider == "OpenAI":
            response = FakeResponse(json_data={"data": [{"b64_json": base64.b64encode(image_bytes).decode()}]})
        elif provider == "Google Gemini":
            response = FakeResponse(json_data={"output_image": {"data": base64.b64encode(image_bytes).decode()}})
        else:
            response = FakeResponse(content=image_bytes)

        def post(url, **kwargs):
            captured.update(kwargs)
            return response

        with patch.dict(sys.modules, {"requests": types.SimpleNamespace(post=post)}):
            generate_online_image(
                provider=provider, model_choice=model_choice, api_key="key",
                prompt="test", aspect_ratio=aspect_ratio,
            )
        return captured

    def test_unsupported_ratio_is_replaced_for_stability(self):
        captured = self._capture_post("Stability AI", "Stable Image Core", "19:13")
        self.assertEqual(captured["data"]["aspect_ratio"], "3:2")

    def test_unsupported_ratio_is_replaced_for_gemini(self):
        captured = self._capture_post("Google Gemini", "Gemini 3.1 Flash Image", "13:19")
        self.assertEqual(captured["json"]["response_format"]["aspect_ratio"], "2:3")

    def test_openai_uses_landscape_and_portrait_sizes_for_nearby_ratios(self):
        landscape = self._capture_post("OpenAI", "GPT Image 2.5 Flare (fast)", "19:13")
        portrait = self._capture_post("OpenAI", "GPT Image 2.5 Flare (fast)", "13:19")
        square = self._capture_post("OpenAI", "GPT Image 2.5 Flare (fast)", "1:1")
        self.assertEqual(landscape["json"]["size"], "1536x1024")
        self.assertEqual(portrait["json"]["size"], "1024x1536")
        self.assertEqual(square["json"]["size"], "1024x1024")

    def test_garbage_ratio_falls_back_to_square(self):
        captured = self._capture_post("Stability AI", "Stable Image Core", "wide")
        self.assertEqual(captured["data"]["aspect_ratio"], "1:1")


class TrendRowParsingTests(unittest.TestCase):
    def test_plain_json_array(self):
        raw = '[{"platform": "Adobe Stock", "phrase": "remote work"}, {"platform": "Shutterstock", "phrase": "ai ethics"}]'
        self.assertEqual(
            parse_trend_rows(raw),
            [("Adobe Stock", "remote work"), ("Shutterstock", "ai ethics")],
        )

    def test_markdown_fence_and_surrounding_text(self):
        raw = 'Here you go:\n```json\n[{"platform": "Adobe", "phrase": "solar farm"}]\n```\nHope it helps!'
        self.assertEqual(parse_trend_rows(raw), [("Adobe", "solar farm")])

    def test_object_wrapping_the_list(self):
        raw = '{"trends": [{"platform": "Adobe", "phrase": "urban gardening"}]}'
        self.assertEqual(parse_trend_rows(raw), [("Adobe", "urban gardening")])

    def test_invalid_rows_are_skipped_instead_of_raising(self):
        raw = '[{"platform": "Adobe", "phrase": "ok"}, "text", 5, null, {"platform": "X"}, {"phrase": "no platform"}]'
        self.assertEqual(parse_trend_rows(raw), [("Adobe", "ok"), ("", "no platform")])

    def test_trend_export_skips_structured_errors_and_non_text_fields(self):
        raw = ('[{"platform":"Adobe","phrase":{"error":"quota"}}, {"phrase":true}, '
               '{"platform":["unknown"],"phrase":"skip"}, {"agency":" Adobe ","keyword":" forest "}]')
        self.assertEqual(parse_trend_rows(raw), [("Adobe", "forest")])

    def test_unusable_answers_give_no_rows(self):
        for raw in ("", "   ", None, "Sorry, I cannot do that.", "[1, 2, 3]", "{\"error\": \"quota\"}", 42):
            with self.subTest(raw=raw):
                self.assertEqual(parse_trend_rows(raw), [])

    def test_single_object_answer_is_accepted(self):
        self.assertEqual(parse_trend_rows('{"platform": "Adobe", "phrase": "single"}'), [("Adobe", "single")])


class AtomicJsonWriteTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name)
        self.target = self.folder / "stock_ai_config.json"

    def _names(self):
        return sorted(item.name for item in self.folder.iterdir())

    def test_writes_readable_json_and_leaves_no_temporary_file(self):
        write_json_atomic(self.target, {"language": "Čeština", "face_fix_weight": 0.3})
        self.assertEqual(json.loads(self.target.read_text(encoding="utf-8")), {"language": "Čeština", "face_fix_weight": 0.3})
        self.assertEqual(self._names(), ["stock_ai_config.json"])

    def test_replaces_an_existing_file(self):
        self.target.write_text('{"old": true}', encoding="utf-8")
        write_json_atomic(self.target, {"new": True})
        self.assertEqual(json.loads(self.target.read_text(encoding="utf-8")), {"new": True})

    def test_unserializable_data_keeps_the_old_file_and_cleans_up(self):
        self.target.write_text('{"old": true}', encoding="utf-8")
        with self.assertRaises(TypeError):
            write_json_atomic(self.target, {"bad": object()})
        self.assertEqual(self.target.read_text(encoding="utf-8"), '{"old": true}')
        self.assertEqual(self._names(), ["stock_ai_config.json"])

    def test_failed_replacement_keeps_the_old_file_and_cleans_up(self):
        self.target.write_text('{"old": true}', encoding="utf-8")
        with patch("microstock_utils.os.replace", side_effect=PermissionError("locked")):
            with self.assertRaises(PermissionError):
                write_json_atomic(self.target, {"new": True})
        self.assertEqual(self.target.read_text(encoding="utf-8"), '{"old": true}')
        self.assertEqual(self._names(), ["stock_ai_config.json"])


if __name__ == "__main__":
    unittest.main()
