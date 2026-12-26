"""Online and offline AI backends used by MicrostockForge."""

from __future__ import annotations

import base64
import io
import json
import math
import re
import time
from pathlib import Path

from PIL import Image
from microstock_utils import ImageLimitError, interruptible_request, metadata_preview, parse_metadata_response, release_accelerator_memory
from offline_image_generator import choose_device


OFFLINE_METADATA_MODELS = {
    "Qwen3-VL 2B (recommended)": "Qwen/Qwen3-VL-2B-Instruct",
    "Qwen3-VL 2B Thinking (careful / slower)": "Qwen/Qwen3-VL-2B-Thinking",
    "Qwen3-VL 4B (quality)": "Qwen/Qwen3-VL-4B-Instruct",
    "Qwen3-VL 4B Thinking (quality / slower)": "Qwen/Qwen3-VL-4B-Thinking",
    "Qwen3-VL 8B (best quality / high RAM)": "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen3-VL 8B Thinking (best / very high RAM)": "Qwen/Qwen3-VL-8B-Thinking",
}

ONLINE_METADATA_MODELS = {
    "Google Gemini": {
        "Gemini 3.5 Flash-Lite (fast / economical)": "gemini-3.5-flash-lite",
        "Gemini 3.5 Flash (balanced)": "gemini-3.5-flash",
        "Gemini 3.6 Flash (best detail)": "gemini-3.6-flash",
    },
    "OpenAI": {
        "GPT-4o mini (fast / economical)": "gpt-4o-mini",
        "GPT-4o (quality)": "gpt-4o",
    },
}

DEFAULT_ONLINE_METADATA_MODEL = next(iter(ONLINE_METADATA_MODELS["Google Gemini"].values()))

ONLINE_IMAGE_MODELS = {
    "Stability AI": {
        "Stable Image Core": "stable-image-core",
        "Stable Image Ultra": "stable-image-ultra",
    },
    "OpenAI": {
        "GPT Image 2.5 Flare (fast)": "gpt-image-2.5-flare",
        "GPT Image 2.5 Sunburst (quality)": "gpt-image-2.5-sunburst",
        "GPT Image 2": "gpt-image-2",
    },
    "Google Gemini": {
        "Gemini 3.1 Flash Image": "gemini-3.1-flash-image",
        "Gemini 3 Pro Image": "gemini-3-pro-image",
        "Gemini 3.1 Flash Lite Image": "gemini-3.1-flash-lite-image",
    },
}

OFFLINE_IMAGE_MODELS = {
    "SDXL Base 1.0 (quality)": "stabilityai/stable-diffusion-xl-base-1.0",
    "SDXL Turbo (fast)": "stabilityai/sdxl-turbo",
    "FLUX.1 Schnell 4-bit (RTX 4060 / commercial)": "flux-bnb4://black-forest-labs/FLUX.1-schnell",
    "FLUX.1 Schnell Standard (high RAM / commercial)": "black-forest-labs/FLUX.1-schnell",
    "Stable Diffusion 1.5 (low VRAM)": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "Realistic Vision 5.1 (photorealistic)": "SG161222/Realistic_Vision_V5.1_noVAE",
    "DreamShaper 7 (creative)": "Lykon/dreamshaper-7",
}

ONLINE_UPSCALE_MODELS = {
    "Stable Fast Upscale": "fast",
    "Stable Conservative Upscale": "conservative",
    "Stable Creative Upscale": "creative",
}

# Stability AI documents Fast and Creative Upscale inputs of up to about one
# megapixel (1,048,576 px); Conservative accepts much larger images. Checking
# this locally gives a clear message instead of an HTTP 400 after the upload.
STABILITY_SMALL_INPUT_MAX_PIXELS = 1_048_576

# Aspect ratios accepted by both Stability AI and Gemini image generation.
# Other ratios (for example 19:13 from a 1216 x 832 canvas) make the API fail
# or, for OpenAI, silently fall back to a square image.
SUPPORTED_ASPECT_RATIOS = ("1:1", "2:3", "3:2", "4:5", "5:4", "9:16", "16:9", "21:9")


def _ratio_value(ratio: str) -> float:
    numerator, denominator = ratio.split(":")
    return int(numerator) / int(denominator)


def nearest_aspect_ratio(width: int, height: int) -> str:
    """Return the supported aspect ratio closest to ``width`` x ``height``."""
    target = math.log(max(int(width), 1) / max(int(height), 1))
    return min(
        SUPPORTED_ASPECT_RATIOS,
        key=lambda ratio: abs(math.log(_ratio_value(ratio)) - target),
    )


def _normalize_aspect_ratio(aspect_ratio: str) -> str:
    if aspect_ratio in SUPPORTED_ASPECT_RATIOS:
        return aspect_ratio
    try:
        width, height = (int(part) for part in str(aspect_ratio).split(":"))
        return nearest_aspect_ratio(width, height)
    except (ValueError, ZeroDivisionError):
        return "1:1"


def _openai_size(aspect_ratio: str) -> str:
    ratio = _ratio_value(_normalize_aspect_ratio(aspect_ratio))
    if ratio >= 1.2:
        return "1536x1024"
    if ratio <= 1 / 1.2:
        return "1024x1536"
    return "1024x1024"


def _resolve(mapping: dict[str, str], value: str) -> str:
    return mapping.get(value, value)


class OfflineMetadataFormatError(ValueError):
    retryable = False


class OfflineMetadataGenerator:
    """Generate stock metadata with a local vision-language model."""

    def __init__(self, logger=None):
        self.logger = logger or (lambda _message: None)
        self._model = None
        self._processor = None
        self._model_key = None
        self._device = "cpu"

    def _load(self, model_choice: str, device_choice: str = "Auto"):
        model_id = _resolve(OFFLINE_METADATA_MODELS, model_choice)
        key = (model_id, device_choice)
        if self._model is not None and self._model_key == key:
            return
        self.release()
        try:
            import torch
            from transformers import AutoProcessor
            try:
                from transformers import AutoModelForMultimodalLM as AutoVisionModel
            except ImportError:  # compatibility with slightly older Transformers builds
                from transformers import AutoModelForImageTextToText as AutoVisionModel
        except ImportError as exc:
            raise RuntimeError(
                "Offline metadata requires transformers and accelerate from requirements.txt."
            ) from exc

        requested = (device_choice or "Auto").lower()
        if requested.startswith("auto"):  # "Auto" or the Czech "Automaticky"
            requested = "auto"
        backend = requested.split()[0] if requested else "auto"
        device = choose_device(backend if backend in {"auto", "cuda", "mps"} else "cpu",
                               cuda_available=torch.cuda.is_available(),
                               mps_available=hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        dtype = torch.float32 if device == "cpu" else torch.float16

        self.logger(f"Loading offline metadata model: {model_id}")
        processor = AutoProcessor.from_pretrained(model_id, local_files_only=False)
        kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": True}
        if device == "cuda" and any(size in model_id for size in ("4B", "8B")):
            kwargs["device_map"] = "auto"
        model = AutoVisionModel.from_pretrained(model_id, **kwargs)
        if "device_map" not in kwargs:
            model.to(device)
        model.eval()
        self._model, self._processor = model, processor
        self._model_key, self._device = key, device

    def release(self):
        """Drop model references before releasing the accelerator cache."""
        self._model = None
        self._processor = None
        self._model_key = None
        self._device = "cpu"
        release_accelerator_memory()

    def analyze(self, image_path: str | Path, model_choice: str, device_choice: str = "Auto") -> str:
        self._load(model_choice, device_choice)
        import torch

        prompt = (
            "Analyze this image for a professional microstock submission. Return only valid JSON "
            'with exactly this schema: {"title":"max 70 characters",'
            '"description":"max 250 characters","keywords":["up to 50 distinct English keywords"]}. '
            "Do not use markdown. Do not identify private individuals or claim unsupported facts."
        )
        image = metadata_preview(image_path)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(text=[text], images=[image], return_tensors="pt")
        target = next(self._model.parameters()).device
        inputs = {name: value.to(target) for name, value in inputs.items()}
        thinking = "thinking" in _resolve(OFFLINE_METADATA_MODELS, model_choice).casefold()
        budget = 4096 if thinking else 700
        with torch.inference_mode():
            output = self._model.generate(**inputs, max_new_tokens=budget, do_sample=False)
        generated = output[:, inputs["input_ids"].shape[1]:]
        answer = self._processor.batch_decode(generated, skip_special_tokens=not thinking)[0]
        if thinking:
            _, separator, answer = answer.rpartition("</think>")
            if not separator:
                raise OfflineMetadataFormatError("Qwen did not finish reasoning. Try an Instruct model. / "
                                                 "Qwen nedokončil úvahu. Zkuste model Instruct.")
            answer = answer.removesuffix("<|im_end|>").strip()
        if not parse_metadata_response(answer)[2]:
            raise OfflineMetadataFormatError("Qwen returned incomplete metadata. / Qwen vrátil neúplná metadata.")
        return answer.strip()


class APIError(RuntimeError):
    """Public error message with explicit retry and batch authorization policy."""

    def __init__(self, message, *, retryable=False, authorization=False):
        super().__init__(message)
        self.retryable = retryable
        self.authorization = authorization


def validate_api_key(key):
    # requests.InvalidHeader includes the entire header value in its message.
    if not isinstance(key, str) or not re.fullmatch(r"[!-~]+", key):
        raise APIError("Invalid API key. Check Settings. / Neplatný API klíč. Zkontrolujte Nastavení.",
                       authorization=True)


def safe_api_error(error, *keys):
    """Keep raw HTTP details (which can echo headers) out of logs and workspaces."""
    from requests.exceptions import RequestException
    if isinstance(error, RequestException):
        return f"HTTP request failed / Chyba HTTP požadavku ({type(error).__name__})"
    text = str(error)
    for key in keys:
        if isinstance(key, str) and key.strip():
            text = text.replace(key.strip(), "[redacted]")
    return re.sub(r"(?i)(authorization|x-goog-api-key|bearer)\b[^\r\n]*", r"\1 [redacted]", text)


def check_api_response(response, provider):
    status = response.status_code
    if status < 400:
        return
    authorization = status in (401, 403)
    retryable = status in (408, 425, 429) or 500 <= status < 600
    # Raw response bodies may include the request, API key, or private input.
    detail = " Check API key and permissions. / Zkontrolujte API klíč a oprávnění." if authorization else ""
    raise APIError(f"{provider} API error {status}.{detail}", retryable=retryable,
                   authorization=authorization)


def generate_online_image(
    *, provider: str, model_choice: str, api_key: str, prompt: str,
    aspect_ratio: str = "1:1", output_size: str = "1K", timeout: int = 180,
) -> Image.Image:
    """Generate one image through Stability, OpenAI, or Gemini REST APIs."""
    if not api_key:
        raise ValueError(f"Missing {provider} API key.")
    validate_api_key(api_key)
    if provider not in ONLINE_IMAGE_MODELS:
        raise ValueError("Unknown image provider. / Neznámý poskytovatel obrázků.")
    import requests
    model = _resolve(ONLINE_IMAGE_MODELS.get(provider, {}), model_choice)
    aspect_ratio = _normalize_aspect_ratio(aspect_ratio)

    if provider == "OpenAI":
        response = requests.post(
            "https://api.openai.com/v1/images/generations",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "prompt": prompt, "size": _openai_size(aspect_ratio), "output_format": "jpeg"},
            timeout=timeout,
        )
        check_api_response(response, "OpenAI")
        raw = base64.b64decode(response.json()["data"][0]["b64_json"])
        return Image.open(io.BytesIO(raw)).convert("RGB")

    if provider == "Google Gemini":
        response = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/interactions",
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json={
                "model": model,
                "input": prompt,
                "response_format": {"type": "image", "mime_type": "image/jpeg", "aspect_ratio": aspect_ratio, "image_size": output_size},
            },
            timeout=timeout,
        )
        check_api_response(response, "Gemini")
        payload = response.json()
        encoded = _find_base64_image(payload)
        return Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")

    endpoint = {
        "stable-image-core": "core",
        "stable-image-ultra": "ultra",
    }.get(model, model)
    response = requests.post(
        f"https://api.stability.ai/v2beta/stable-image/generate/{endpoint}",
        headers={"Authorization": f"Bearer {api_key}", "Accept": "image/*"},
        files={"none": ("", b"")},
        data={"prompt": prompt, "aspect_ratio": aspect_ratio, "output_format": "jpeg"},
        timeout=timeout,
    )
    check_api_response(response, "Stability AI")
    return Image.open(io.BytesIO(response.content)).convert("RGB")


def stability_upscale(
    image: Image.Image, *, api_key: str, model_choice: str,
    prompt: str = "Preserve the original image faithfully with natural fine detail.",
    timeout: int = 360, stop_event=None, generation_id=None, save_job=None,
) -> Image.Image:
    """Upscale an image with Stability AI Fast, Conservative, or Creative."""
    validate_api_key(api_key)
    import requests
    mode = _resolve(ONLINE_UPSCALE_MODELS, model_choice)
    if generation_id is not None:
        return _poll_stability(generation_id, api_key, timeout, stop_event, save_job)
    width, height = image.size
    if mode in {"fast", "creative"} and width * height > STABILITY_SMALL_INPUT_MAX_PIXELS:
        raise ImageLimitError(
            f"The image is {width}x{height} px ({width * height / 1_000_000:.1f} MP), but Stability "
            f"{mode.capitalize()} Upscale accepts at most about 1 MP. Choose Stable Conservative "
            "Upscale or the offline Real-ESRGAN upscaler for larger images."
        )
    source = io.BytesIO()
    image.convert("RGB").save(source, "JPEG", quality=95)
    source.seek(0)
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "image/*" if mode == "fast" else "application/json"}
    data = {"output_format": "jpeg"}
    if mode in {"conservative", "creative"}:
        data["prompt"] = prompt
    if stop_event is not None and stop_event.is_set():
        raise InterruptedError("Upscale stopped.")
    # A missing POST reply is ambiguous. Record that fact before sending and
    # wait for an accepted Creative job's ID even if STOP arrives meanwhile.
    if save_job:
        save_job({"confirm": True})
    response = requests.post(
        f"https://api.stability.ai/v2beta/stable-image/upscale/{mode}",
        headers=headers,
        files={"image": ("image.jpg", source.getvalue(), "image/jpeg")},
        data=data,
        timeout=timeout,
    )
    if save_job and 400 <= response.status_code < 500 and response.status_code != 408:
        save_job(None)  # Submission was explicitly rejected.
    check_api_response(response, "Stability AI")
    if mode == "fast":
        return Image.open(io.BytesIO(response.content)).convert("RGB")

    # Conservative answers immediately (JSON with a base64 image, or raw image
    # bytes); Creative answers with a generation ID that has to be polled.
    content_type = str((getattr(response, "headers", None) or {}).get("content-type", "")).lower()
    if content_type.startswith("image/"):
        return Image.open(io.BytesIO(response.content)).convert("RGB")
    payload = response.json()
    encoded = payload.get("image") if isinstance(payload, dict) else None
    if isinstance(encoded, str) and encoded:
        return Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")
    generation_id = payload.get("id") if isinstance(payload, dict) else None
    if not isinstance(generation_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", generation_id):
        raise APIError("Stability AI returned neither an image nor a valid generation ID.")
    if save_job:
        save_job({"id": generation_id})
    return _poll_stability(generation_id, api_key, timeout, stop_event, save_job)


def _poll_stability(generation_id, api_key, timeout, stop_event, save_job):
    import requests
    if not isinstance(generation_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", generation_id):
        raise APIError("Invalid Stability AI result ID.")
    result_url = f"https://api.stability.ai/v2beta/results/{generation_id}"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("Upscale stopped.")
        result = interruptible_request(
            stop_event, requests.get, result_url,
            headers={"Authorization": f"Bearer {api_key}", "Accept": "image/*"},
            timeout=60,
        )
        if result.status_code == 202:
            if stop_event is None:
                time.sleep(5)
            else:
                stop_event.wait(5)
            continue
        if save_job and result.status_code in (404, 410):
            save_job({"id": generation_id, "confirm": True})
        check_api_response(result, "Stability AI")
        return Image.open(io.BytesIO(result.content)).convert("RGB")
    raise TimeoutError("Stability AI upscale timed out.")


def _find_base64_image(payload) -> str:
    """Find an image payload across compatible Gemini response shapes."""
    if isinstance(payload, dict):
        for key in ("data", "bytesBase64Encoded", "b64_json"):
            value = payload.get(key)
            if isinstance(value, str) and len(value) > 100:
                return value
        inline = payload.get("inlineData") or payload.get("inline_data")
        if isinstance(inline, dict) and isinstance(inline.get("data"), str):
            return inline["data"]
        for value in payload.values():
            try:
                return _find_base64_image(value)
            except ValueError:
                pass
    elif isinstance(payload, list):
        for value in payload:
            try:
                return _find_base64_image(value)
            except ValueError:
                pass
    raise ValueError("The API response did not contain an image.")
