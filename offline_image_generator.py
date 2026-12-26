"""Offline-capable text-to-image generation for MicrostockForge.

Heavy dependencies are imported lazily so the main GUI can still start and show
an actionable installation error when Diffusers is not installed yet.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Callable


DEFAULT_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
TURBO_MODEL = "stabilityai/sdxl-turbo"
SUPPORTED_DEVICES = ("auto", "cuda", "mps", "cpu")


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
        raise RuntimeError("CUDA was selected, but no compatible NVIDIA GPU is available.")
    if normalized == "mps" and not mps_available:
        raise RuntimeError("MPS was selected, but Apple GPU acceleration is not available.")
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
    while candidate.exists():
        candidate = folder / f"{stamp}_{stem}{suffix}_{counter}.jpg"
        counter += 1
    return candidate


class OfflineImageGenerator:
    """Load a Diffusers pipeline and generate images on CUDA, MPS, or CPU."""

    def __init__(self, logger: Callable[[str], None] | None = None):
        self.logger = logger or (lambda _message: None)
        self._pipeline = None
        self._pipeline_key: tuple[str, str, bool] | None = None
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
        source = str(Path(model_source).expanduser()) if Path(model_source).expanduser().exists() else model_source.strip()
        if not source:
            raise ValueError("Enter a Hugging Face model ID or a local model folder.")

        key = (source, device, bool(offline_only))
        if self._pipeline is not None and self._pipeline_key == key:
            return self._pipeline

        self.release()
        dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
        self.logger(f"Loading model: {source}")
        if offline_only:
            self.logger("Offline-only mode enabled; network downloads are disabled.")

        pipeline = pipeline_class.from_pretrained(
            source,
            torch_dtype=dtype,
            local_files_only=bool(offline_only),
        )

        if hasattr(pipeline, "enable_attention_slicing"):
            pipeline.enable_attention_slicing("max")
        if hasattr(pipeline, "enable_vae_slicing"):
            pipeline.enable_vae_slicing()

        if device == "cuda":
            total_vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if total_vram < 12 and hasattr(pipeline, "enable_model_cpu_offload"):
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
    ) -> list[Path]:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Prompt cannot be empty.")
        width, height = validate_dimensions(width, height)
        steps = max(1, min(int(steps), 100))
        count = max(1, min(int(count), 20))
        guidance_scale = float(guidance_scale)
        resolved_device = self.resolve_device(device)
        pipeline = self._load_pipeline(model_source, resolved_device, offline_only)
        torch = self._torch

        is_turbo = "turbo" in model_source.casefold()
        if is_turbo:
            steps = min(steps, 4)
            guidance_scale = 0.0

        seed = int(seed)
        if seed < 0:
            seed = int(torch.seed() % (2**31 - 1))
        self.logger(f"Device: {self.device_description(resolved_device)}")
        self.logger(f"Seed: {seed} | Size: {width}×{height} | Steps: {steps}")

        paths: list[Path] = []
        for index in range(1, count + 1):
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
            if negative_prompt and not is_turbo:
                call_args["negative_prompt"] = negative_prompt.strip()
            result = pipeline(**call_args)
            image = result.images[0].convert("RGB")
            target = unique_output_path(output_dir, prompt, index)
            image.save(target, "JPEG", quality=100, subsampling=0, dpi=(300, 300))
            paths.append(target)
            if progress:
                progress(index / count, str(target))
        return paths

    def release(self):
        """Release the current pipeline and any CUDA cache."""
        self._pipeline = None
        self._pipeline_key = None
        torch = self._torch
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

