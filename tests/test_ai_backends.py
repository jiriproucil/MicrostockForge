import base64
import io
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from ai_backends import (
    OFFLINE_IMAGE_MODELS,
    OFFLINE_METADATA_MODELS,
    ONLINE_IMAGE_MODELS,
    ONLINE_METADATA_MODELS,
    ONLINE_UPSCALE_MODELS,
    _find_base64_image,
    generate_online_image,
)


class BackendProfilesTests(unittest.TestCase):
    def test_every_task_has_multiple_models(self):
        self.assertGreaterEqual(len(OFFLINE_METADATA_MODELS), 5)
        self.assertGreaterEqual(len(OFFLINE_IMAGE_MODELS), 5)
        self.assertGreaterEqual(len(ONLINE_UPSCALE_MODELS), 3)
        self.assertTrue(all(len(models) >= 2 for models in ONLINE_IMAGE_MODELS.values()))

    def test_offline_generation_includes_flux_schnell_profiles(self):
        labels = list(OFFLINE_IMAGE_MODELS)
        sources = list(OFFLINE_IMAGE_MODELS.values())
        self.assertTrue(any("FLUX.1 Schnell 4-bit" in label for label in labels))
        self.assertIn("black-forest-labs/FLUX.1-schnell", sources)
        self.assertIn("flux-bnb4://black-forest-labs/FLUX.1-schnell", sources)

    def test_offline_metadata_choices_use_qwen3_commercial_family(self):
        self.assertTrue(OFFLINE_METADATA_MODELS)
        self.assertTrue(all("Qwen3-VL" in model for model in OFFLINE_METADATA_MODELS.values()))
        self.assertFalse(any("Qwen2.5" in model for model in OFFLINE_METADATA_MODELS.values()))

    def test_online_metadata_choices_do_not_include_shut_down_previews(self):
        model_ids = [model for models in ONLINE_METADATA_MODELS.values() for model in models.values()]
        self.assertIn("gemini-3.5-flash-lite", model_ids)
        self.assertIn("gemini-3.6-flash", model_ids)
        self.assertFalse(any("preview" in model for model in model_ids))

    def test_app_exposes_direct_backend_switches_and_complete_custom_metadata(self):
        source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
        drawer = (Path(__file__).resolve().parents[1] / "studio_ui.py").read_text(encoding="utf-8")
        self.assertIn("app.complete_upscale_mode, app.complete_upscale_model", drawer)
        self.assertIn("app.complete_metadata_mode, app.complete_metadata_model", drawer)
        self.assertIn('"Google Gemini | Custom model..."', source)
        self.assertIn('final_model = options["custom_model"]', source)
        self.assertEqual(source.count('"menu_generate": " 🎨 AI GENERATE IMAGE"'), 2)

    def test_complete_offline_upscale_model_syncs_with_shared_settings(self):
        source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
        self.assertIn(
            'self.complete_upscale_model.trace_add("write", self._sync_complete_upscale_model)',
            source,
        )
        self.assertIn('if self.complete_upscale_mode.get() != "Offline":', source)
        self.assertIn("self.upscale_model.set(selected_model)", source)
        self.assertIn('"card_upscale_settings_title": "Upscale Settings (Offline)"', source)
        self.assertIn('"card_upscale_settings_title": "Nastavení zvětšení (offline)"', source)

    def test_nested_gemini_image_payload_is_found(self):
        encoded = "a" * 128
        payload = {"outputs": [{"content": {"inlineData": {"data": encoded}}}]}
        self.assertEqual(_find_base64_image(payload), encoded)

    def test_missing_image_payload_is_rejected(self):
        with self.assertRaises(ValueError):
            _find_base64_image({"status": "complete"})

    @staticmethod
    def _jpeg_bytes():
        output = io.BytesIO()
        Image.new("RGB", (8, 8), "blue").save(output, "JPEG")
        return output.getvalue()

    def test_openai_generation_uses_selected_model_and_supported_size(self):
        captured = {}

        class Response:
            status_code = 200
            text = ""

            def json(self):
                return {"data": [{"b64_json": base64.b64encode(self_bytes).decode()}]}

        self_bytes = self._jpeg_bytes()

        def post(url, **kwargs):
            captured.update(url=url, **kwargs)
            return Response()

        fake_requests = types.SimpleNamespace(post=post)
        with patch.dict(sys.modules, {"requests": fake_requests}):
            image = generate_online_image(
                provider="OpenAI",
                model_choice="GPT Image 2.5 Flare (fast)",
                api_key="test-key",
                prompt="test",
                aspect_ratio="16:9",
            )
        self.assertEqual(image.size, (8, 8))
        self.assertEqual(captured["json"]["model"], "gpt-image-2.5-flare")
        self.assertEqual(captured["json"]["size"], "1536x1024")

    def test_gemini_generation_uses_interactions_payload(self):
        captured = {}
        encoded = base64.b64encode(self._jpeg_bytes()).decode()

        class Response:
            status_code = 200
            text = ""

            def json(self):
                return {"output_image": {"data": encoded}}

        def post(url, **kwargs):
            captured.update(url=url, **kwargs)
            return Response()

        fake_requests = types.SimpleNamespace(post=post)
        with patch.dict(sys.modules, {"requests": fake_requests}):
            image = generate_online_image(
                provider="Google Gemini",
                model_choice="Gemini 3.1 Flash Image",
                api_key="test-key",
                prompt="test",
                aspect_ratio="1:1",
            )
        self.assertEqual(image.size, (8, 8))
        self.assertTrue(captured["url"].endswith("/v1beta/interactions"))
        self.assertEqual(captured["json"]["model"], "gemini-3.1-flash-image")
        self.assertEqual(captured["headers"]["x-goog-api-key"], "test-key")


if __name__ == "__main__":
    unittest.main()

