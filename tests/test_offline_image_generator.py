import tempfile
import unittest
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from pathlib import Path

from PIL import Image

from offline_image_generator import (
    OfflineImageGenerator,
    choose_device,
    is_flux_model,
    prompt_slug,
    recommended_dimensions,
    split_model_profile,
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

    def test_bundled_models_use_safe_native_dimensions(self):
        self.assertEqual(recommended_dimensions("stabilityai/stable-diffusion-xl-base-1.0"), (1024, 1024))
        self.assertEqual(recommended_dimensions("stabilityai/sdxl-turbo"), (512, 512))
        self.assertEqual(recommended_dimensions("SG161222/Realistic_Vision_V5.1_noVAE"), (512, 512))
        self.assertEqual(recommended_dimensions("Lykon/dreamshaper-7"), (512, 512))
        self.assertEqual(
            recommended_dimensions("flux-bnb4://black-forest-labs/FLUX.1-schnell"),
            (1024, 1024),
        )

    def test_flux_low_vram_profile_resolves_to_official_model(self):
        source, use_4bit = split_model_profile(
            "flux-bnb4://black-forest-labs/FLUX.1-schnell"
        )
        self.assertEqual(source, "black-forest-labs/FLUX.1-schnell")
        self.assertTrue(use_4bit)
        self.assertTrue(is_flux_model(source))

    def test_flux_generation_forces_schnell_sampling_settings(self):
        captured = {}

        class FakeGenerator:
            def __init__(self, device=None):
                self.device = device

            def manual_seed(self, seed):
                self.seed = seed
                return self

        class FakeTorch:
            Generator = FakeGenerator

            @staticmethod
            def seed():
                return 123

        class FakePipeline:
            def __call__(self, **kwargs):
                captured.update(kwargs)
                return type("Result", (), {"images": [Image.new("RGB", (16, 16), "blue")]})()

        generator = OfflineImageGenerator()
        generator.resolve_device = lambda _requested: "cuda"
        generator.device_description = lambda _requested: "test CUDA"

        def load_pipeline(_source, _device, _offline_only):
            generator._torch = FakeTorch
            return FakePipeline()

        generator._load_pipeline = load_pipeline
        with tempfile.TemporaryDirectory() as directory:
            paths = generator.generate(
                prompt="test flux image",
                negative_prompt="must be ignored by schnell",
                model_source="flux-bnb4://black-forest-labs/FLUX.1-schnell",
                output_dir=directory,
                device="cuda",
                steps=30,
                guidance_scale=7.0,
            )
        self.assertEqual(len(paths), 1)
        self.assertEqual(captured["num_inference_steps"], 4)
        self.assertEqual(captured["guidance_scale"], 0.0)
        self.assertEqual(captured["max_sequence_length"], 256)
        self.assertNotIn("negative_prompt", captured)

    def test_switching_flux_profiles_reloads_but_same_profile_reuses_pipeline(self):
        source = "black-forest-labs/FLUX.1-schnell"
        factory = MagicMock()
        factory.from_pretrained.side_effect = lambda *a, **kw: MagicMock()
        torch = MagicMock()
        torch.cuda.get_device_properties.return_value.total_memory = 40 * 1024**3
        modules = {
            "diffusers": SimpleNamespace(
                FluxPipeline=factory, FluxTransformer2DModel=MagicMock(),
                BitsAndBytesConfig=MagicMock(),
            ),
            "transformers": SimpleNamespace(
                T5EncoderModel=MagicMock(), BitsAndBytesConfig=MagicMock(),
            ),
            "bitsandbytes": SimpleNamespace(),
        }
        generator = OfflineImageGenerator()
        generator._import_runtime = lambda: (torch, factory)
        with patch.dict(sys.modules, modules), patch("offline_image_generator.release_accelerator_memory"):
            standard = generator._load_pipeline(source, "cuda", False)
            self.assertIs(generator._load_pipeline(source, "cuda", False), standard)
            quantized = generator._load_pipeline("flux-bnb4://" + source, "cuda", False)
            self.assertIsNot(quantized, standard)
            self.assertIs(generator._load_pipeline("flux-bnb4://" + source, "cuda", False), quantized)
            standard_again = generator._load_pipeline(source, "cuda", False)
            self.assertIsNot(standard_again, quantized)
        self.assertEqual(factory.from_pretrained.call_count, 3)
        self.assertIn("transformer", factory.from_pretrained.call_args_list[1].kwargs)
        self.assertNotIn("transformer", factory.from_pretrained.call_args_list[2].kwargs)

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
