"""Offline-capable text-to-image generation for MicrostockForge.

Heavy dependencies are imported lazily so the main GUI can still start and show
an actionable installation error when Diffusers is not installed yet.
"""

from __future__ import annotations

import re
import os
import tempfile
import time
from pathlib import Path
from typing import Callable
from microstock_utils import publish_unique, release_accelerator_memory, save_stock_jpeg


DEFAULT_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
TURBO_MODEL = "stabilityai/sdxl-turbo"
FLUX_SCHNELL_MODEL = "black-forest-labs/FLUX.1-schnell"
FLUX_4BIT_PREFIX = "flux-bnb4://"
SUPPORTED_DEVICES = ("auto", "cuda", "mps", "cpu")


def split_model_profile(model_source: str) -> tuple[str, bool]:
    """Return the real model ID and whether the FLUX bitsandbytes profile was selected."""
    source = (model_source or "").strip()
    if source.startswith(FLUX_4BIT_PREFIX):
        return source[len(FLUX_4BIT_PREFIX):], True
    return source, False


def is_flux_model(model_source: str) -> bool:
    source, _ = split_model_profile(model_source)
    return "flux.1-schnell" in source.casefold()


def recommended_dimensions(model_source: str) -> tuple[int, int]:
    """Return a safe native square size for a bundled generation model."""
    normalized = split_model_profile(model_source)[0].casefold()
    if "flux.1-schnell" in normalized:
        return 1024, 1024
    if "stable-diffusion-xl-base" in normalized:
        return 1024, 1024
    if any(
        marker in normalized
        for marker in ("turbo", "stable-diffusion-v1-5", "realistic_vision", "dreamshaper")
    ):
        return 512, 512
    return 1024, 1024


class DeviceUnavailableError(RuntimeError):
    retryable = False


def choose_device(
    requested: str,
    *,
    cuda_available: bool,
    mps_available: bool,
) -> str:
    """Resolve a requested compute backend without importing PyTorch."""
    normalized = (requested or "auto").strip().lower()
    if normalized not in SUPPORTED_DEVICES:
        raise ValueError(f"Unsupported device: {requested}")
    if normalized == "auto":
        if cuda_available:
            return "cuda"
        if mps_available:
            return "mps"
        return "cpu"
    if normalized == "cuda" and not cuda_available:
        raise DeviceUnavailableError("CUDA was selected, but no compatible NVIDIA GPU is available.")
    if normalized == "mps" and not mps_available:
        raise DeviceUnavailableError("MPS was selected, but Apple GPU acceleration is not available.")
    return normalized


def validate_dimensions(width: int, height: int) -> tuple[int, int]:
    """Validate dimensions accepted by latent diffusion pipelines."""
    width, height = int(width), int(height)
    if width < 256 or height < 256 or width > 2048 or height > 2048:
        raise ValueError("Width and height must be between 256 and 2048 pixels.")
    if width % 8 or height % 8:
        raise ValueError("Width and height must be divisible by 8.")
    return width, height


def prompt_slug(prompt: str, limit: int = 48) -> str:
    """Create a portable filename stem from a prompt."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", prompt.strip()).strip("_").lower()
    return (slug[:limit].rstrip("_") or "generated_image")


def unique_output_path(output_dir: str | Path, prompt: str, index: int = 1) -> Path:
    """Return a non-existing JPEG path without overwriting previous output."""
    folder = Path(output_dir).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    stem = prompt_slug(prompt)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    suffix = f"_{index:02d}" if index > 1 else ""
    candidate = folder / f"{stamp}_{stem}{suffix}.jpg"
    counter = 2
    while os.path.lexists(candidate):
        candidate = folder / f"{stamp}_{stem}{suffix}_{counter}.jpg"
        counter += 1
    return candidate


def check_generation_directory(output_dir):
    """Test actual file creation before submitting a billable request."""
    if not str(output_dir).strip():
        raise ValueError("Choose an output folder. / Vyberte výstupní složku.")
    folder = Path(output_dir).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".write-check-"):
        pass


def save_generated_image(image, output_dir, prompt, index=1, *, online=False):
    """Publish a complete file exclusively. Rescue a paid result on a late I/O error."""
    def save(folder):
        target = unique_output_path(folder, prompt, index)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".generate-") as work:
            staged = Path(work) / "image.jpg"
            save_stock_jpeg(image, staged)
            return publish_unique(staged, target)

    try:
        return save(output_dir)
    except OSError as exc:
        if not online:
            raise
        # Stop ordering further images and tell the user where to copy this one.
        recovery = Path(tempfile.mkdtemp(prefix="MicrostockForge-"))
        saved = save(recovery)
        raise OSError(
            f"Cannot save in the selected folder. Copy the recovered image from {saved} / "
            f"Do vybrané složky nelze zapisovat. Zkopírujte zachráněný obrázek z {saved} ({exc})"
        ) from exc


class OfflineImageGenerator:
    """Load a Diffusers pipeline and generate images on CUDA, MPS, or CPU."""

    def __init__(self, logger: Callable[[str], None] | None = None):
        self.logger = logger or (lambda _message: None)
        self._pipeline = None
        self._pipeline_key: tuple[str, str, bool, bool] | None = None
        self._torch = None

    def _import_runtime(self):
        try:
            import torch
            from diffusers import AutoPipelineForText2Image
        except ImportError as exc:
            raise RuntimeError(
                "Text-to-image components are missing. Install requirements.txt "
                "(diffusers, transformers, accelerate and safetensors)."
            ) from exc
        self._torch = torch
        return torch, AutoPipelineForText2Image

    @staticmethod
    def _mps_available(torch_module) -> bool:
        backend = getattr(getattr(torch_module, "backends", None), "mps", None)
        return bool(backend and backend.is_available())

    def resolve_device(self, requested: str = "auto") -> str:
        torch, _ = self._import_runtime()
        return choose_device(
            requested,
            cuda_available=bool(torch.cuda.is_available()),
            mps_available=self._mps_available(torch),
        )

    def device_description(self, requested: str = "auto") -> str:
        device = self.resolve_device(requested)
        torch = self._torch
        if device == "cuda":
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            return f"CUDA — {name} ({vram:.1f} GB VRAM)"
        if device == "mps":
            return "MPS — Apple GPU"
        return "CPU — compatible fallback (slow)"

    def _load_pipeline(self, model_source: str, device: str, offline_only: bool):
        torch, pipeline_class = self._import_runtime()
        profile_source, flux_4bit = split_model_profile(model_source)
        source = (
            str(Path(profile_source).expanduser())
            if Path(profile_source).expanduser().exists()
            else profile_source
        )
        if not source:
            raise ValueError("Enter a Hugging Face model ID or a local model folder.")

        flux_model = is_flux_model(source)
        if flux_4bit and not flux_model:
            raise ValueError("The 4-bit profile is supported only for FLUX.1 Schnell.")
        if flux_4bit and device != "cuda":
            raise RuntimeError(
                "FLUX 4-bit requires an NVIDIA CUDA GPU. On Apple Silicon choose "
                "FLUX.1 Schnell Standard and use MPS."
            )

        key = (source, device, bool(offline_only), flux_4bit)
        if self._pipeline is not None and self._pipeline_key == key:
            return self._pipeline

        self.release()
        dtype = (
            torch.bfloat16
            if flux_model and device in {"cuda", "mps"}
            else torch.float16 if device in {"cuda", "mps"} else torch.float32
        )
        self.logger(f"Loading model: {source}")
        if offline_only:
            self.logger("Offline-only mode enabled; network downloads are disabled.")

        already_dispatched = False
        if flux_4bit:
            try:
                from diffusers import (
                    BitsAndBytesConfig as DiffusersBitsAndBytesConfig,
                    FluxPipeline,
                    FluxTransformer2DModel,
                )
                from transformers import (
                    BitsAndBytesConfig as TransformersBitsAndBytesConfig,
                    T5EncoderModel,
                )
                import bitsandbytes  # noqa: F401 - validates the optional CUDA runtime
            except ImportError as exc:
                raise RuntimeError(
                    "FLUX 4-bit requires bitsandbytes. Run install_dependencies.py "
                    "with the application's venv Python to install the Windows/Linux NVIDIA dependencies."
                ) from exc

            self.logger("FLUX low-VRAM profile: loading transformer and T5 encoder in NF4 4-bit.")
            transformer_config = DiffusersBitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            text_config = TransformersBitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            transformer = FluxTransformer2DModel.from_pretrained(
                source,
                subfolder="transformer",
                quantization_config=transformer_config,
                torch_dtype=torch.bfloat16,
                local_files_only=bool(offline_only),
            )
            text_encoder_2 = T5EncoderModel.from_pretrained(
                source,
                subfolder="text_encoder_2",
                quantization_config=text_config,
                torch_dtype=torch.bfloat16,
                local_files_only=bool(offline_only),
            )
            pipeline = FluxPipeline.from_pretrained(
                source,
                transformer=transformer,
                text_encoder_2=text_encoder_2,
                torch_dtype=torch.bfloat16,
                local_files_only=bool(offline_only),
                device_map="balanced",
            )
            already_dispatched = True
        else:
            if flux_model:
                from diffusers import FluxPipeline
                pipeline_class = FluxPipeline
            pipeline = pipeline_class.from_pretrained(
                source,
                torch_dtype=dtype,
                local_files_only=bool(offline_only),
            )

        if hasattr(pipeline, "enable_attention_slicing"):
            pipeline.enable_attention_slicing("max")
        if hasattr(pipeline, "enable_vae_slicing"):
            pipeline.enable_vae_slicing()

        if already_dispatched:
            self.logger("FLUX components distributed between CUDA and system RAM.")
        elif device == "cuda":
            total_vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if flux_model and total_vram < 32 and hasattr(pipeline, "enable_sequential_cpu_offload"):
                self.logger("FLUX low-VRAM CUDA mode enabled (sequential CPU offload).")
                pipeline.enable_sequential_cpu_offload()
                vae = getattr(pipeline, "vae", None)
                if vae is not None and hasattr(vae, "enable_tiling"):
                    vae.enable_tiling()
            elif total_vram < 12 and hasattr(pipeline, "enable_model_cpu_offload"):
                self.logger("Low-VRAM CUDA mode enabled (model CPU offload).")
                pipeline.enable_model_cpu_offload()
            else:
                pipeline.to("cuda")
        elif device == "mps":
            pipeline.to("mps")
        else:
            pipeline.to("cpu")

        if hasattr(pipeline, "set_progress_bar_config"):
            pipeline.set_progress_bar_config(disable=True)
        self._pipeline = pipeline
        self._pipeline_key = key
        return pipeline

    def generate(
        self,
        *,
        prompt: str,
        negative_prompt: str = "",
        model_source: str = DEFAULT_MODEL,
        output_dir: str | Path,
        device: str = "auto",
        offline_only: bool = False,
        width: int = 1024,
        height: int = 1024,
        steps: int = 25,
        guidance_scale: float = 7.0,
        seed: int = -1,
        count: int = 1,
        progress: Callable[[float, str], None] | None = None,
        stop_event=None,
    ) -> list[Path]:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Prompt cannot be empty.")
        width, height = validate_dimensions(width, height)
        steps = max(1, min(int(steps), 100))
        count = max(1, min(int(count), 20))
        guidance_scale = float(guidance_scale)
        def check_stop():
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("Generation stopped.")

        def after_step(_pipeline, _step, _timestep, values):
            check_stop()
            return values

        check_stop()
        resolved_device = self.resolve_device(device)
        try:
            pipeline = self._load_pipeline(model_source, resolved_device, offline_only)
        except OSError as exc:
            if is_flux_model(model_source):
                raise RuntimeError(
                    "FLUX.1 Schnell requires one-time access approval at "
                    "https://huggingface.co/black-forest-labs/FLUX.1-schnell. "
                    "Accept the conditions, then authenticate this computer with "
                    "'hf auth login' and try again."
                ) from exc
            raise
        torch = self._torch

        is_turbo = "turbo" in model_source.casefold()
        is_flux = is_flux_model(model_source)
        if is_turbo:
            steps = min(steps, 4)
            guidance_scale = 0.0
        elif is_flux:
            steps = min(steps, 4)
            guidance_scale = 0.0

        seed = int(seed)
        if seed < 0:
            seed = int(torch.seed() % (2**31 - 1))
        self.logger(f"Device: {self.device_description(resolved_device)}")
        self.logger(f"Seed: {seed} | Size: {width}×{height} | Steps: {steps}")

        paths: list[Path] = []
        for index in range(1, count + 1):
            check_stop()
            image_seed = seed + index - 1
            generator = torch.Generator(device="cpu").manual_seed(image_seed)
            call_args = {
                "prompt": prompt,
                "num_inference_steps": steps,
                "guidance_scale": guidance_scale,
                "width": width,
                "height": height,
                "generator": generator,
            }
            if is_flux:
                call_args["max_sequence_length"] = 256
            if negative_prompt and not is_turbo and not is_flux:
                call_args["negative_prompt"] = negative_prompt.strip()
            if stop_event is not None:
                call_args["callback_on_step_end"] = after_step
            try:
                result = pipeline(**call_args)
            except InterruptedError:
                # Diffusers normally resets stateful caches and offload hooks on return.
                cleanup = getattr(pipeline, "maybe_free_model_hooks", None)
                if cleanup is not None:
                    cleanup()
                raise
            check_stop()
            image = result.images[0].convert("RGB")
            target = save_generated_image(image, output_dir, prompt, index)
            paths.append(target)
            if progress:
                progress(index / count, str(target))
        return paths

    def release(self):
        """Release the current pipeline and any CUDA cache."""
        self._pipeline = None
        self._pipeline_key = None
        release_accelerator_memory()

