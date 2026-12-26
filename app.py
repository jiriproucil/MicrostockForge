import os 
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# --- Python 3.12+ and OS Compatibility Hotfixes ---
try:
    import setuptools  # Provides distutils compatibility for Python 3.12+
except ImportError:
    pass

import collections
import collections.abc
for type_name in ['Container', 'Iterable', 'Mapping', 'MutableMapping', 'Callable', 'Set']:
    if not hasattr(collections, type_name):
        setattr(collections, type_name, getattr(collections.abc, type_name))

import sys
try:
    from torchvision.transforms import functional
    sys.modules["torchvision.transforms.functional_tensor"] = functional
except ImportError:
    pass
# ------------------------------------------------
import time 
import base64 
import math
import requests 
import io 
import re 
import shutil
import tempfile
import threading 
import json 
import sys 
import traceback
from pathlib import Path 
import tkinter as tk 
from tkinter import filedialog, ttk, messagebox 
import customtkinter as ctk 
 
import numpy as np 
import torch 
import pyexiv2 
from PIL import Image, ImageOps
from realesrgan import RealESRGANer 
from basicsr.archs.rrdbnet_arch import RRDBNet 
from basicsr.archs.srvgg_arch import SRVGGNetCompact 
from gfpgan import GFPGANer 
from batch_queue import BatchQueue, clean_metadata
from queue_ui import QueueWindow
from queue import Empty, Queue 
from microstock_utils import (
    RAW_EXTENSIONS,
    RequestPacer,
    blend_face_restoration,
    canonical_compute_engine,
    parse_metadata_response,
    parse_retry_delay,
    parse_trend_rows,
    profiled_rgb,
    publish_new_file,
    read_embedded_metadata,
    release_accelerator_memory,
    safe_output_path,
    write_embedded_metadata,
    write_json_atomic,
    write_stock_csv_files,
)

# 2.2: pacing and retry policy for online metadata.
GEMINI_MIN_REQUEST_INTERVAL = 4.0   # 15 requests/minute free tier -> one request every 4 s
API_ATTEMPTS_PER_REQUEST = 5
FAILED_FILE_RETRY_ROUNDS = 3        # extra passes over failed files at the end of a batch
FAILED_FILE_RETRY_PAUSE = 60        # seconds before each extra pass (per-minute quota resets)
from offline_image_generator import (
    DEFAULT_MODEL,
    OfflineImageGenerator,
    recommended_dimensions,
    unique_output_path,
)
from ai_backends import (
    DEFAULT_ONLINE_METADATA_MODEL,
    OFFLINE_IMAGE_MODELS,
    OFFLINE_METADATA_MODELS,
    ONLINE_IMAGE_MODELS,
    ONLINE_METADATA_MODELS,
    ONLINE_UPSCALE_MODELS,
    OfflineMetadataGenerator,
    generate_online_image,
    nearest_aspect_ratio,
    stability_upscale,
)
 
try:
    import rawpy
except ImportError:
    rawpy = None

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass
 
ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")

APP_DIR = Path(__file__).resolve().parent
CONFIG_FILE = APP_DIR / "stock_ai_config.json"
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp",
    ".heic", ".heif",
} | RAW_EXTENSIONS
ACCENT_COLOR = "#2563eb"
ACCENT_HOVER = "#1d4ed8"
ACCENT_GREEN = "#10b981"
ACCENT_GREEN_HOVER = "#059669"
ACCENT_BLUE = "#3b82f6"
ACCENT_BLUE_HOVER = "#2563eb"
SIDEBAR_BG = ("#f1f5f9", "#0f172a")
CARD_BG = ("#ffffff", "#1e293b")
CARD_BORDER = ("#e2e8f0", "#334155")
APP_VERSION = "2.3"
APP_AUTHOR = "jiriproucil <j.proucil@gmail.com>"
MAX_JPEG_BYTES = 46 * 1024 * 1024
DEFAULT_ONLINE_METADATA_PROFILE = f"Google Gemini | {DEFAULT_ONLINE_METADATA_MODEL}"

TRANSLATIONS = {
    "English": {
        "window_title": "MicrostockForge - Automation Tool",
        "sidebar_title": "MicrostockForge",
        "sidebar_subtitle": "Stock Automation Suite",
        "menu_upscale": " ⚡ UPSCALE",
        "menu_metadata": " 📝 METADATA",
        "menu_complete": " 🚀 COMPLETE PROCESS",
        "menu_trends": " 📈 MARKET TRENDS",
        "menu_generate": " 🎨 AI GENERATE IMAGE",
        "menu_settings": " ⚙️ SETTINGS",
        "menu_about": " ℹ️ ABOUT",
        
        "status_ready": "Ready",
        "status_done": "Done",
        "status_processing": "Processing...",
        
        "mode_upscale_only": "MODE: Upscale Only + Face Fix",
        "mode_metadata_only": "MODE: Generate & Write MetaData Only",
        "mode_complete": "MODE: Complete Process (Upscale + MetaData)",
        
        "card_data_source_title": "Data Source",
        "card_data_source_sub": "Folder with JPG, PNG, WEBP and other supported images",
        "btn_browse": "Browse...",
        "placeholder_select_folder": "Select image folder...",
        
        "card_upscale_settings_title": "Upscale Settings (Offline)",
        "card_upscale_settings_sub": "Local GPU/CPU engine, Real-ESRGAN model, tile size and face restoration strength",
        "card_direct_backend_title": "Online / Offline Processing",
        "card_upscale_backend_sub": "Choose the processing mode here; no need to open Settings",
        "card_metadata_backend_sub": "Choose processing mode, provider and metadata model here",
        "lbl_processing_mode": "PROCESSING MODE",
        "lbl_online_model": "ONLINE MODEL",
        "card_complete_pipeline": "Complete Process Pipeline",
        "complete_create": "1. CREATE IMAGES",
        "complete_upscale": "2. UPSCALE",
        "complete_metadata": "3. METADATA",
        "complete_prompt": "Text prompt for optional image creation...",
        
        "lbl_compute_engine": "COMPUTE ENGINE",
        "lbl_upscale_model": "UPSCALE MODEL",
        "lbl_upscale_multiplier": "UPSCALE MULTIPLIER",
        "lbl_tile_size": "TILE SIZE (VRAM)",
        "lbl_face_fix": "FACE FIX STRENGTH",
        "lbl_limit_file_size": "LIMIT FILE SIZE TO 46MB",
        
        "btn_start_action": "START ACTION",
        "btn_working": "Working on tasks...",
        "btn_stop": "STOP",
        "btn_queue": "IMAGES & METADATA",
        "msg_no_images": "No supported image files found in the selected folder.",
        "btn_stopping": "Stopping...",
        "log_stop_requested": "[■] Stop requested. Processing stops after the current step; finished files are kept.",
        "log_stopped": "Stopped by user: {} file(s) were not processed.",
        "log_retry_round": "\n>> Retry round {}/{}: {} failed file(s) will be processed again in {} s...",
        "log_retry_metadata_only": "   (upscaled JPG already exists - only metadata is retried)",
        "log_still_failed": "[!] Still failed after all retry rounds:",
        "log_csv_written": "[OK] CSV for stock agencies saved: {}",
        "log_csv_failed": "[!] CSV export failed: {}",
        "log_rate_wait": "   [i] {} rate limit (429) - waiting {} s as requested by the API (attempt {}/{})...",
        
        "card_activity_log_title": "Activity Log",
        "card_activity_log_sub": "Processing output and API messages",
        "btn_clear_log": "Clear log",
        
        "settings_title": "AI Tools Configuration",
        "card_provider_settings_title": "Provider Settings",
        "lbl_platform": "PLATFORM",
        "lbl_api_key": "API KEY",
        "placeholder_api_key": "Enter secret API key...",
        "placeholder_multiplier": "e.g. 2 or 2.5",
        
        "card_model_config_title": "Model Configuration",
        "card_backend_title": "Online / Offline AI Backends",
        "lbl_metadata_mode": "METADATA MODE",
        "lbl_offline_metadata_model": "OFFLINE METADATA MODEL",
        "lbl_stability_key": "STABILITY AI API KEY",
        "lbl_upscale_mode": "UPSCALE MODE",
        "lbl_model": "MODEL",
        "lbl_custom_model": "MANUAL MODEL ENTRY (ADVANCED):",
        "placeholder_custom_model": "Enter exact identifier (e.g. gemini-3.1-flash-lite-preview)",
        
        "card_app_settings_title": "App Settings",
        "lbl_language": "INTERFACE LANGUAGE",
        
        "trends_title": "AI Market Ideas",
        "card_scanner_controls_title": "Idea Generator",
        "btn_scan_market": "GENERATE IDEAS",
        "btn_export_trends": "EXPORT IDEAS TO TEXT FILE",
        "card_trends_data_title": "Suggested Commercial Topics",
        "tree_col_platform": "Stock Agency",
        "tree_col_phrase": "Keyword / Phrase (What to shoot)",
        "trends_empty_hint": "No ideas yet — click GENERATE IDEAS. Suggestions are AI-generated, not verified live search data.",

        "generate_title": "Generate Images from Text Prompts",
        "generate_model_card": "Image Model & Backend",
        "generate_prompt_card": "Text Prompt",
        "generate_options_card": "Generation Settings",
        "generate_output_card": "Output & Preview",
        "lbl_generation_device": "COMPUTE DEVICE",
        "lbl_generation_model": "MODEL ID OR LOCAL MODEL FOLDER",
        "lbl_generation_output": "OUTPUT FOLDER",
        "lbl_prompt": "PROMPT",
        "lbl_negative_prompt": "NEGATIVE PROMPT",
        "lbl_resolution": "RESOLUTION",
        "lbl_steps": "STEPS",
        "lbl_guidance": "GUIDANCE",
        "lbl_seed": "SEED (-1 = RANDOM)",
        "lbl_count": "NUMBER OF IMAGES",
        "offline_only": "Offline only (use an already downloaded/local model)",
        "btn_generate_images": "GENERATE IMAGES",
        "btn_generating_images": "GENERATING...",
        "generation_ready": "Ready for image generation",
        "generation_first_download": "Offline models download once; online models use the selected provider API.",
        "generation_saved": "Saved: {}",
        "generation_error": "Image generation failed: {}",
        
        "status_upscale": "Upscale mode",
        "status_metadata": "Metadata mode",
        "status_complete": "Complete mode",
        "status_trends": "AI market ideas",
        "status_generate": "Image generation",
        "status_settings": "Settings",
        "status_about": "About",
        
        "msg_error_folder": "Error: Enter or select a valid folder.",
        "msg_error_apikey": "Error: API key missing in SETTINGS section.",
        "msg_error_custom_model": "Error: You selected custom model, but the field is empty!",
        "msg_success_process": "All files successfully processed!",
        "msg_trends_success": "Success",
        "msg_trends_saved": "Keywords successfully saved to:\n",
        "msg_trends_error_save": "Failed to save keywords: ",
        "msg_trends_start": "Generating commercial microstock ideas...",
        "msg_trends_done": "Done",
        "msg_trends_api_error": "API Key is required to summarize trends.",
        "msg_trends_empty": "No items found to analyze.",
        
        "log_engines_start": ">> Starting AI engines on unit: ",
        "log_engines_ready": "[OK] AI engines ({}) ready.",
        "log_engines_failed": "[!] Engine start failed for {}: {}",
        "log_found_images": ">> Found {} image(s) to process.",
        "log_file_start": "File: ",
        "log_gen_tags": "   [AI] Generating tags via {}...",
        "log_tags_invalid": "   [!] Network API did not return valid data.",
        
        "opt_compute_engine": ["Auto", "CUDA (Nvidia GPU)", "CPU", "MPS (Apple)", "NPU / AMD (DirectML)"],
        "opt_tile_size": ["Small memory (Tile 128)", "Medium Memory (Tile 256)", "Large memory (Tile 512)"],
        
        "about_title": "Help & About",
        "card_models_title": "Model Guide: Generation, Upscale & Metadata",
        "card_models_sub": "Purpose, hardware, approximate memory and commercial-use guidance",
        
        "card_settings_title": "Hardware & Complete Process Guide",
        "card_settings_sub": "Simple presets for NVIDIA, Apple Silicon and CPU-only computers",
        
        "card_app_title": "About Application",
        "card_app_sub": "Version and system information",
        
        "about_models_desc": (
            "MEMORY VALUES ARE APPROXIMATE. Resolution, operating system, open applications and model revisions can change them.\n\n"
            "IMAGE GENERATION — OFFLINE\n"
            "• FLUX.1 Schnell 4-bit: recommended FLUX profile for an NVIDIA RTX 4060 8 GB. It quantizes the official model with bitsandbytes, "
            "uses CUDA plus system-RAM offload and generates in 1–4 steps. Allow roughly 25–35 GB of model cache and expect slower loading on a 16 GB PC. "
            "Windows or Linux with NVIDIA for this 4-bit profile. Apache 2.0 permits commercial use.\n"
            "• FLUX.1 Schnell Standard: the original BF16 model for high-memory CUDA, MPS or CPU systems. FLUX components can require about "
            "50 GB combined RAM/VRAM before memory optimizations, so it is not recommended on a 16 GB computer. Apache 2.0 permits commercial use.\n"
            "• SDXL Base 1.0: highest general quality; best for detailed 1024 px images. CUDA/MPS/CPU; about 7–8 GB VRAM "
            "with CPU offload on an 8 GB RTX 4060, 16 GB RAM minimum, roughly 7 GB download. Stability Community License: "
            "commercial use is free for individuals and organizations below USD 1M annual revenue; larger organizations need an enterprise license.\n"
            "• SDXL Turbo: fastest SDXL previews (1–4 steps), native 512 px; upscale afterwards. CUDA/MPS/CPU; about 5–7 GB "
            "VRAM, 16 GB RAM, roughly 7 GB download. Same Stability Community License conditions as SDXL Base.\n"
            "• Stable Diffusion 1.5: legacy low-memory model; about 3–4 GB VRAM, 8 GB RAM and 5 GB disk. CreativeML Open RAIL-M, "
            "but its model card describes research-oriented use. Treat as a compatibility option and verify the license before commercial publication.\n"
            "• Realistic Vision 5.1: photorealistic people and scenes; about 4–6 GB VRAM, 12–16 GB RAM and 6 GB disk. "
            "CreativeML Open RAIL-M; commercial output is generally permitted subject to its restrictions and any included VAE/asset licenses.\n"
            "• DreamShaper 7: versatile creative, illustration and semi-realistic style; about 4–6 GB VRAM, 12–16 GB RAM and "
            "5 GB disk. CreativeML Open RAIL-M; commercial output is generally permitted subject to the license restrictions.\n\n"
            "IMAGE GENERATION — ONLINE\n"
            "• Stability Core/Ultra: Core balances price and speed; Ultra favors detail. • OpenAI GPT Image: fast/quality choices. "
            "• Google Gemini Image: fast, Pro and Lite choices. They need internet, an API key and provider credits, but use almost no local VRAM. "
            "Commercial rights and stock acceptance depend on the provider's current terms; check them before publishing.\n\n"
            "UPSCALING — OFFLINE (Real-ESRGAN family; CUDA/MPS/CPU)\n"
            "• RealESRGAN_x2plus: recommended 2× photo enlargement; usually about 2–4 GB VRAM.\n"
            "• RealESRGAN_x4plus: detailed 4× general/photo enlargement; usually about 4–8 GB VRAM.\n"
            "• RealESRNet_x4plus: smoother result with fewer invented textures; good for products, skin and flat areas.\n"
            "• realesr-general-wdn-x4v3: denoises JPEG artifacts and grain while enlarging; recommended for noisy photos.\n"
            "• realesr-general-x4v3: lightweight and fast general 4× model.\n"
            "• RealESRGAN_x4plus_anime_6B: low-memory choice for drawings, anime and flat illustrations, not photographs.\n"
            "All local upscale models are practical on an RTX 4060; choose Tile 128 after an Out of Memory error. GFPGAN adds face "
            "restoration and extra memory use. The integrated Real-ESRGAN/GFPGAN code is BSD-3-Clause; downloaded weights may have their own notices.\n"
            "• Stability Fast/Conservative/Creative Upscale (online): Fast is faithful, Conservative adds controlled detail, Creative can change the image most. "
            "No local VRAM is required; Stability API key, credits and current service terms apply.\n\n"
            "METADATA — OFFLINE (Qwen3-VL, Apache 2.0; commercial use allowed under that license)\n"
            "• 2B Instruct: recommended and fastest; titles, descriptions and keywords. About 4–6 GB VRAM or 8–12 GB RAM.\n"
            "• 2B Thinking: similar memory, slower and more deliberate; use for visually ambiguous images.\n"
            "• 4B Instruct / Thinking: better visual detail; about 8 GB VRAM with offload or 16–24 GB RAM.\n"
            "• 8B Instruct / Thinking: strongest local choice but usually needs 16+ GB VRAM or 24–32 GB system/unified RAM. "
            "Not recommended on an 8 GB RTX 4060 or a 16 GB Mac. CPU is supported for all sizes but can be very slow.\n"
            "• Google Gemini 3.5 Flash-Lite / 3.5 Flash / 3.6 Flash and OpenAI GPT-4o mini / GPT-4o metadata (online): "
            "fastest on weak computers and no local model download; the image preview is sent to the chosen provider. "
            "API key, credits, privacy policy and current provider terms apply."
        ),
        "about_settings_desc": (
            "WHAT ONLINE/OFFLINE MEANS\n"
            "• Offline: after the first model download, processing stays on this computer. It costs no API credits but needs RAM/VRAM and disk space.\n"
            "• Online: easier on the computer and usually faster, but requires internet, an API key and paid provider credits; the relevant prompt/image is uploaded.\n"
            "• Auto hardware picks CUDA on NVIDIA, MPS on Apple Silicon, otherwise CPU. MPS does not work on Intel Macs. DirectML/AMD is experimental and not installed automatically.\n\n"
            "RECOMMENDED COMPLETE-PROCESS PRESETS\n"
            "• RTX 4060 8 GB: Offline FLUX.1 Schnell 4-bit for best prompt following, or Realistic Vision/SDXL Turbo for lower memory and faster loading "
            "→ offline RealESRGAN_x2plus (Tile 256; use 128 if needed) → offline Qwen3-VL 2B Instruct. Close other applications before loading FLUX.\n"
            "• Apple Silicon Mac with 16 GB unified memory: Offline SDXL Turbo or DreamShaper → RealESRGAN_x2plus → Qwen3-VL 2B Instruct. "
            "Use MPS/Auto; avoid Qwen 8B. A 24/32 GB Mac has more room for SDXL Base and Qwen 4B.\n"
            "• CPU-only or older computer: choose online generation, online upscale and online metadata. Offline upscale alone remains possible but slow.\n"
            "• Maximum privacy: choose Offline for all three stages, disable Online, and after every required model has downloaded enable Offline only in Generation.\n\n"
            "HOW COMPLETE WORKS\n"
            "Each Create, Upscale and Metadata stage has its own enable checkbox, Online/Offline switch and model. Stages may be mixed freely. "
            "An API key is needed only for an enabled online stage. If Create is disabled, Complete processes the existing images in the selected folder.\n\n"
            "QUALITY CONTROLS\n"
            "• Tile Size trades speed for VRAM: 512 is faster, 128 uses less memory. • GFPGAN Strength blends the restored face with the original; inspect faces at 100%. "
            "• AI models can invent details and metadata. Inspect the final image, remove irrelevant keywords, and verify trademarks, people, anatomy and property releases. "
            "Mark generated images as generative AI where the stock agency requires it.\n\n"
            "FIRST START\n"
            "Start.bat (Windows), Start.command (macOS) or Start.sh (Linux) creates a private venv and installs program libraries automatically. You still need Python 3.10–3.12, "
            "internet, free disk space and a current NVIDIA driver for CUDA. Linux also needs Tk, venv and a graphical desktop. Model weights are not bundled: each selected offline model downloads once on first use."
        ),
        "card_formats_title": "Supported Formats & Storage",
        "card_formats_sub": "Information about supported input files and output storage structure",
        "about_formats_desc": (
            "• Supported Input Formats:\n"
            "  - RAW Photos: .cr2, .nef, .arw, .dng, .orf, .rw2, .pef, .raf, .crw, .erf, .kdc, .mrw, .sr2, .srf\n"
            "  - HEIF/HEIC: Apple HEIC and standard HEIF (.heic, .heif)\n"
            "  - Standard: JPG, JPEG, PNG, WebP, TIFF (.tif, .tiff), BMP (.bmp)\n\n"
            "• Output Format & Quality:\n"
            "  - The output is always a JPEG image saved with maximum quality (quality=100, subsampling=0) "
            "to prevent loss of detail or color depth.\n\n"
            "• Target Directory & File Replacement:\n"
            "  - Dedicated Subfolder: All processed JPEGs are saved in a subfolder named 'JPG' inside "
            "the selected source folder, keeping raw negatives and metadata outputs cleanly organized.\n"
            "  - Preservation (RAW, HEIF, TIFF): Original master files in these formats are always preserved and "
            "never deleted from the source folder.\n"
            "  - Preservation (JPG, PNG, WebP, BMP): These source files are also kept. A safely named result is "
            "written to the 'JPG' subfolder and an existing output is never overwritten."
        ),
        
        "about_app_name": "Name",
        "about_app_version": "Version",
        "about_app_author": "Author",
        "about_app_face": "Face Restoration Model",
        "about_app_meta": "Metadata Engine",
        "about_app_env": "Runtime Environment"
    },
    "Čeština": {
        "window_title": "MicrostockForge - Automatizační nástroj",
        "sidebar_title": "MicrostockForge",
        "sidebar_subtitle": "Automatizační sada pro fotobanky",
        "menu_upscale": " ⚡ ZVĚTŠENÍ",
        "menu_metadata": " 📝 METADATA",
        "menu_complete": " 🚀 KOMPLETNÍ PROCES",
        "menu_trends": " 📈 TRENDY NA TRHU",
        "menu_generate": " 🎨 AI GENERATE IMAGE",
        "menu_settings": " ⚙️ NASTAVENÍ",
        "menu_about": " ℹ️ O PROGRAMU",
        
        "status_ready": "Připraven",
        "status_done": "Hotovo",
        "status_processing": "Zpracovávám...",
        
        "mode_upscale_only": "REŽIM: Pouze zvětšení + retuš obličejů",
        "mode_metadata_only": "REŽIM: Pouze generování a zápis metadat",
        "mode_complete": "REŽIM: Kompletní proces (Zvětšení + Metadata)",
        
        "card_data_source_title": "Zdroj dat",
        "card_data_source_sub": "Složka s obrázky ve formátu JPG, PNG, WEBP a dalšími podporovanými",
        "btn_browse": "Procházet...",
        "placeholder_select_folder": "Vyberte složku s obrázky...",
        
        "card_upscale_settings_title": "Nastavení zvětšení (offline)",
        "card_upscale_settings_sub": "Lokální GPU/CPU, model Real-ESRGAN, velikost dlaždice a síla retuše obličejů",
        "card_direct_backend_title": "Online / offline zpracování",
        "card_upscale_backend_sub": "Zvolte způsob zpracování přímo zde; není nutné otevírat Nastavení",
        "card_metadata_backend_sub": "Zvolte zde způsob zpracování, poskytovatele a model metadat",
        "lbl_processing_mode": "ZPŮSOB ZPRACOVÁNÍ",
        "lbl_online_model": "ONLINE MODEL",
        "card_complete_pipeline": "Kroky kompletního procesu",
        "complete_create": "1. TVORBA OBRÁZKŮ",
        "complete_upscale": "2. ZVĚTŠENÍ",
        "complete_metadata": "3. METADATA",
        "complete_prompt": "Textový prompt pro volitelnou tvorbu obrázků...",
        
        "lbl_compute_engine": "VÝPOČETNÍ JEDNOTKA",
        "lbl_upscale_model": "MODEL ZVĚTŠENÍ",
        "lbl_upscale_multiplier": "NÁSOBEK ZVĚTŠENÍ",
        "lbl_tile_size": "VELIKOST DLAŽDICE (VRAM)",
        "lbl_face_fix": "SÍLA RETUŠE OBLIČEJŮ",
        "lbl_limit_file_size": "OMEZIT VELIKOST SOUBORU NA 46MB",
        
        "btn_start_action": "SPUSTIT AKCI",
        "btn_working": "Zpracovávám úlohy...",
        "btn_stop": "STOP",
        "btn_queue": "OBRÁZKY A METADATA",
        "msg_no_images": "Ve vybrané složce nebyly nalezeny žádné podporované soubory obrázků.",
        "btn_stopping": "Zastavuji...",
        "log_stop_requested": "[■] Požadavek na zastavení. Zpracování skončí po aktuálním kroku, hotové soubory zůstanou.",
        "log_stopped": "Zastaveno uživatelem: {} soubor(ů) nebylo zpracováno.",
        "log_retry_round": "\n>> Opakování {}/{}: {} neúspěšných souborů se zpracuje znovu za {} s...",
        "log_retry_metadata_only": "   (zvětšený JPG už existuje - opakují se jen metadata)",
        "log_still_failed": "[!] Ani po všech opakováních se nepodařilo zpracovat:",
        "log_csv_written": "[OK] CSV pro fotobanky uloženo: {}",
        "log_csv_failed": "[!] Export CSV se nezdařil: {}",
        "log_rate_wait": "   [i] {} limit požadavků (429) - čekám {} s podle pokynu API (pokus {}/{})...",
        
        "card_activity_log_title": "Provozní deník",
        "card_activity_log_sub": "Výstupy zpracování a zprávy z API",
        "btn_clear_log": "Vymazat deník",
        
        "settings_title": "Konfigurace nástrojů AI",
        "card_provider_settings_title": "Nastavení poskytovatele",
        "lbl_platform": "PLATFORMA",
        "lbl_api_key": "API KLÍČ",
        "placeholder_api_key": "Zadejte tajný API klíč...",
        "placeholder_multiplier": "např. 2 nebo 2.5",
        
        "card_model_config_title": "Konfigurace modelu",
        "card_backend_title": "Online / offline AI moduly",
        "lbl_metadata_mode": "REŽIM METADAT",
        "lbl_offline_metadata_model": "OFFLINE MODEL METADAT",
        "lbl_stability_key": "API KLÍČ STABILITY AI",
        "lbl_upscale_mode": "REŽIM ZVĚTŠENÍ",
        "lbl_model": "MODEL",
        "lbl_custom_model": "RUČNÍ ZADÁNÍ MODELU (POKROČILÉ):",
        "placeholder_custom_model": "Zadejte přesný identifikátor (např. gemini-3.1-flash-lite-preview)",
        
        "card_app_settings_title": "Nastavení aplikace",
        "lbl_language": "JAZYK ROZHRANÍ",
        
        "trends_title": "Nápady AI pro fotobanky",
        "card_scanner_controls_title": "Generátor nápadů",
        "btn_scan_market": "VYGENEROVAT NÁPADY",
        "btn_export_trends": "EXPORTOVAT NÁPADY DO TEXTU",
        "card_trends_data_title": "Navržená komerční témata",
        "tree_col_platform": "Fotobanka",
        "tree_col_phrase": "Klíčové slovo / Téma (Co fotit)",
        "trends_empty_hint": "Zatím žádné nápady — klikněte na VYGENEROVAT NÁPADY. Jde o návrhy AI, ne ověřená živá data vyhledávání.",

        "generate_title": "Generovat obrázky z textových promptů",
        "generate_model_card": "Model obrázků a způsob zpracování",
        "generate_prompt_card": "Textový prompt",
        "generate_options_card": "Nastavení generování",
        "generate_output_card": "Výstup a náhled",
        "lbl_generation_device": "VÝPOČETNÍ JEDNOTKA",
        "lbl_generation_model": "ID MODELU NEBO MÍSTNÍ SLOŽKA MODELU",
        "lbl_generation_output": "VÝSTUPNÍ SLOŽKA",
        "lbl_prompt": "PROMPT",
        "lbl_negative_prompt": "NEGATIVNÍ PROMPT",
        "lbl_resolution": "ROZLIŠENÍ",
        "lbl_steps": "POČET KROKŮ",
        "lbl_guidance": "SÍLA PROMPTU",
        "lbl_seed": "SEED (-1 = NÁHODNÝ)",
        "lbl_count": "POČET OBRÁZKŮ",
        "offline_only": "Pouze offline (použít již stažený nebo místní model)",
        "btn_generate_images": "GENEROVAT OBRÁZKY",
        "btn_generating_images": "GENERUJI...",
        "generation_ready": "Připraveno ke generování obrázků",
        "generation_first_download": "Offline model se stáhne jednou; online model používá API vybraného poskytovatele.",
        "generation_saved": "Uloženo: {}",
        "generation_error": "Generování obrázku selhalo: {}",
        
        "status_upscale": "Režim zvětšení",
        "status_metadata": "Režim metadat",
        "status_complete": "Kompletní režim",
        "status_trends": "Nápady AI pro fotobanky",
        "status_generate": "Generování obrázků",
        "status_settings": "Nastavení",
        "status_about": "O programu",
        
        "msg_error_folder": "Chyba: Zadejte nebo vyberte platnou složku.",
        "msg_error_apikey": "Chyba: V sekci NASTAVENÍ chybí API klíč.",
        "msg_error_custom_model": "Chyba: Vybrali jste vlastní model, ale pole je prázdné!",
        "msg_success_process": "Všechny soubory byly úspěšně zpracovány!",
        "msg_trends_success": "Úspěch",
        "msg_trends_saved": "Klíčová slova byla úspěšně uložena do:\n",
        "msg_trends_error_save": "Nepodařilo se uložit klíčová slova: ",
        "msg_trends_start": "Generuji komerční nápady pro fotobanky...",
        "msg_trends_done": "Hotovo",
        "msg_trends_api_error": "Pro shrnutí trendů je vyžadován API klíč.",
        "msg_trends_empty": "Nebyly nalezeny žádné položky k analýze.",
        
        "log_engines_start": ">> Spouštím AI moduly na jednotce: ",
        "log_engines_ready": "[OK] AI moduly ({}) připraveny.",
        "log_engines_failed": "[!] Spuštění modulu pro {} selhalo: {}",
        "log_found_images": ">> Nalezeno {} obrázků ke zpracování.",
        "log_file_start": "Soubor: ",
        "log_gen_tags": "   [AI] Generování štítků přes {}...",
        "log_tags_invalid": "   [!] Síťové API nevrátilo platná data.",
        
        "opt_compute_engine": ["Automaticky", "CUDA (Nvidia GPU)", "CPU", "MPS (Apple)", "NPU / AMD (DirectML)"],
        "opt_tile_size": ["Malá paměť (Dlaždice 128)", "Střední paměť (Dlaždice 256)", "Velká paměť (Dlaždice 512)"],
        
        "about_title": "Nápověda a informace",
        "card_models_title": "Průvodce modely: generování, zvětšení a metadata",
        "card_models_sub": "Použití, hardware, přibližná paměť a podmínky komerčního využití",
        
        "card_settings_title": "Průvodce hardwarem a Kompletním procesem",
        "card_settings_sub": "Jednoduchá doporučení pro NVIDIA, Apple Silicon a počítače pouze s CPU",
        
        "card_app_title": "O aplikaci",
        "card_app_sub": "Informace o verzi a systému",
        
        "about_models_desc": (
            "ÚDAJE O PAMĚTI JSOU ORIENTAČNÍ. Mění se podle rozlišení, systému, otevřených programů a revize modelu.\n\n"
            "GENEROVÁNÍ OBRÁZKŮ — OFFLINE\n"
            "• FLUX.1 Schnell 4-bit: doporučený profil FLUX pro NVIDIA RTX 4060 8 GB. Oficiální model kvantuje přes bitsandbytes, "
            "používá CUDA s odkládáním do systémové RAM a generuje v 1–4 krocích. Počítejte asi s 25–35 GB mezipaměti modelu a pomalejším načítáním na PC se 16 GB RAM. "
            "Tento 4bitový profil je určen pro Windows nebo Linux s NVIDIA. Licence Apache 2.0 dovoluje komerční použití.\n"
            "• FLUX.1 Schnell Standard: původní model BF16 pro systémy CUDA, MPS nebo CPU s velkou pamětí. Komponenty FLUX mohou před optimalizací "
            "vyžadovat přibližně 50 GB kombinované RAM/VRAM, proto není doporučen pro počítač se 16 GB. Licence Apache 2.0 dovoluje komerční použití.\n"
            "• SDXL Base 1.0: nejvyšší univerzální kvalita, vhodný pro detailní obrázky 1024 px. CUDA/MPS/CPU; přibližně 7–8 GB VRAM "
            "s odkládáním do RAM na RTX 4060 8 GB, nejméně 16 GB RAM, stažení asi 7 GB. Licence Stability Community: "
            "komerčně zdarma pro jednotlivce a organizace s ročním příjmem pod 1 milion USD; větší firmy potřebují podnikovou licenci.\n"
            "• SDXL Turbo: nejrychlejší náhledy SDXL (1–4 kroky), nativně 512 px; potom obrázek zvětšete. CUDA/MPS/CPU; asi 5–7 GB VRAM, "
            "16 GB RAM a 7 GB ke stažení. Stejné podmínky Stability Community License jako u SDXL Base.\n"
            "• Stable Diffusion 1.5: starší model pro slabší grafiky; asi 3–4 GB VRAM, 8 GB RAM a 5 GB na disku. CreativeML Open RAIL-M, "
            "ale karta modelu uvádí zaměření na výzkum. Berte jej jako kompatibilní zálohu a před komerčním zveřejněním ověřte licenci.\n"
            "• Realistic Vision 5.1: fotorealističtí lidé a scény; asi 4–6 GB VRAM, 12–16 GB RAM a 6 GB na disku. "
            "CreativeML Open RAIL-M; komerční výstup je obecně povolen při dodržení omezení licence a licencí přiloženého VAE či dalších prvků.\n"
            "• DreamShaper 7: univerzální kreativní, ilustrační a polorealistický styl; asi 4–6 GB VRAM, 12–16 GB RAM a 5 GB na disku. "
            "CreativeML Open RAIL-M; komerční výstup je obecně povolen při dodržení omezení licence.\n\n"
            "GENEROVÁNÍ OBRÁZKŮ — ONLINE\n"
            "• Stability Core/Ultra: Core vyvažuje cenu a rychlost, Ultra upřednostňuje detail. • OpenAI GPT Image: rychlé i kvalitní varianty. "
            "• Google Gemini Image: rychlé, Pro a Lite varianty. Potřebují internet, API klíč a kredit, ale téměř žádnou místní VRAM. "
            "Komerční práva a přijetí fotobankou se řídí aktuálními podmínkami poskytovatele; před publikací je ověřte.\n\n"
            "ZVĚTŠENÍ — OFFLINE (rodina Real-ESRGAN; CUDA/MPS/CPU)\n"
            "• RealESRGAN_x2plus: doporučené 2× zvětšení fotografie; obvykle asi 2–4 GB VRAM.\n"
            "• RealESRGAN_x4plus: detailní univerzální/fotografické 4× zvětšení; obvykle asi 4–8 GB VRAM.\n"
            "• RealESRNet_x4plus: hladší výsledek s méně domyšlenými texturami; vhodný pro produkty, pleť a rovné plochy.\n"
            "• realesr-general-wdn-x4v3: při zvětšení odstraňuje JPEG artefakty a zrno; doporučeno pro zašuměné fotografie.\n"
            "• realesr-general-x4v3: lehký a rychlý univerzální 4× model.\n"
            "• RealESRGAN_x4plus_anime_6B: úsporný model pro kresby, anime a ploché ilustrace, nikoli pro fotografie.\n"
            "Všechny místní modely zvětšení jsou použitelné na RTX 4060; po chybě Nedostatek paměti zvolte Dlaždice 128. GFPGAN obnovuje obličeje "
            "a spotřebu paměti zvyšuje. Integrovaný kód Real-ESRGAN/GFPGAN má licenci BSD-3-Clause; stažené váhy mohou mít vlastní upozornění.\n"
            "• Stability Fast/Conservative/Creative Upscale (online): Fast je věrný, Conservative řízeně doplňuje detail, Creative může obrázek změnit nejvíce. "
            "Místní VRAM není potřeba; platí API klíč, kredit a aktuální podmínky Stability.\n\n"
            "METADATA — OFFLINE (Qwen3-VL, Apache 2.0; komerční použití je touto licencí dovoleno)\n"
            "• 2B Instruct: doporučený a nejrychlejší; tvoří název, popis a klíčová slova. Asi 4–6 GB VRAM nebo 8–12 GB RAM.\n"
            "• 2B Thinking: podobná paměť, pomalejší a důkladnější; vhodný pro významově nejasné obrázky.\n"
            "• 4B Instruct / Thinking: lepší vizuální detail; asi 8 GB VRAM s odkládáním nebo 16–24 GB RAM.\n"
            "• 8B Instruct / Thinking: nejsilnější místní volba, ale obvykle potřebuje 16+ GB VRAM nebo 24–32 GB systémové/sdílené RAM. "
            "Nedoporučeno pro RTX 4060 8 GB ani Mac s 16 GB. Všechny velikosti mohou běžet na CPU, ale velmi pomalu.\n"
            "• Google Gemini 3.5 Flash-Lite / 3.5 Flash / 3.6 Flash a OpenAI GPT-4o mini / GPT-4o metadata (online): "
            "nejrychlejší na slabém počítači a bez stahování modelu; náhled obrázku se odešle poskytovateli. "
            "Platí API klíč, kredit, zásady soukromí a aktuální podmínky poskytovatele."
        ),
        "about_settings_desc": (
            "CO ZNAMENÁ ONLINE/OFFLINE\n"
            "• Offline: po prvním stažení modelu zůstává zpracování v počítači. Neplatíte API kredity, ale potřebujete RAM/VRAM a místo na disku.\n"
            "• Online: počítač zatěžuje méně a bývá rychlejší, ale vyžaduje internet, API klíč a placený kredit; příslušný prompt/obrázek se odešle poskytovateli.\n"
            "• Automatický hardware vybere CUDA na NVIDIA, MPS na Apple Silicon, jinak CPU. MPS nefunguje na Intel Macu. DirectML/AMD je experimentální a neinstaluje se automaticky.\n\n"
            "DOPORUČENÁ NASTAVENÍ KOMPLETNÍHO PROCESU\n"
            "• RTX 4060 8 GB: offline FLUX.1 Schnell 4-bit pro nejlepší dodržení promptu, nebo Realistic Vision/SDXL Turbo pro nižší spotřebu a rychlejší načítání "
            "→ offline RealESRGAN_x2plus (Dlaždice 256, při potížích 128) → offline Qwen3-VL 2B Instruct. Před načtením FLUX zavřete ostatní programy.\n"
            "• Mac s Apple Silicon a 16 GB sdílené paměti: offline SDXL Turbo nebo DreamShaper → RealESRGAN_x2plus → Qwen3-VL 2B Instruct. "
            "Použijte MPS/Automaticky; Qwen 8B nevolte. Mac s 24/32 GB má více prostoru pro SDXL Base a Qwen 4B.\n"
            "• Počítač jen s CPU nebo starší počítač: zvolte online generování, online zvětšení a online metadata. Samotné offline zvětšení je možné, ale pomalé.\n"
            "• Nejvyšší soukromí: u všech tří kroků zvolte Offline a po prvním stažení všech potřebných modelů zapněte u Generování volbu Pouze offline.\n\n"
            "JAK FUNGUJE KOMPLETNÍ PROCES\n"
            "Každý krok Tvorba, Zvětšení a Metadata má vlastní zaškrtávátko, volbu Online/Offline a model. Kroky lze libovolně kombinovat. "
            "API klíč je potřeba jen pro zapnutý online krok. Když Tvorbu vypnete, Kompletní proces zpracuje již existující obrázky ve vybrané složce.\n\n"
            "OVLÁDÁNÍ KVALITY\n"
            "• Velikost dlaždice vyměňuje rychlost za VRAM: 512 je rychlejší, 128 spotřebuje méně paměti. • Síla GFPGAN míchá opravený obličej s původním; obličeje kontrolujte při 100 %. "
            "• AI může domyslet detaily i chybná metadata. Zkontrolujte finální obrázek, odstraňte nesouvisející klíčová slova a ověřte ochranné známky, osoby, anatomii a souhlasy vlastníků. "
            "Pokud to fotobanka vyžaduje, označte obrázek jako vytvořený generativní AI.\n\n"
            "PRVNÍ SPUŠTĚNÍ\n"
            "Start.bat (Windows), Start.command (macOS) nebo Start.sh (Linux) vytvoří vlastní prostředí venv a automaticky nainstaluje knihovny programu. Stále potřebujete Python 3.10–3.12, "
            "internet, volné místo a pro CUDA aktuální ovladač NVIDIA. Linux navíc potřebuje Tk, venv a grafické prostředí. Váhy modelů nejsou přibalené: každý vybraný offline model se při prvním použití jednou stáhne."
        ),
        "card_formats_title": "Podporované formáty a ukládání",
        "card_formats_sub": "Informace o podporovaných vstupních souborech a způsobu jejich ukládání",
        "about_formats_desc": (
            "• Podporované vstupní formáty:\n"
            "  - RAW fotografie: .cr2, .nef, .arw, .dng, .orf, .rw2, .pef, .raf, .crw, .erf, .kdc, .mrw, .sr2, .srf\n"
            "  - HEIF/HEIC: Apple HEIC a standardní HEIF (.heic, .heif)\n"
            "  - Standardní: JPG, JPEG, PNG, WebP, TIFF (.tif, .tiff), BMP (.bmp)\n\n"
            "• Výstupní formát a kvalita:\n"
            "  - Výstupem je vždy soubor typu JPEG uložený v maximální možné kvalitě (quality=100, subsampling=0), "
            "čímž se předchází jakékoli ztrátě detailů nebo barevné hloubky.\n\n"
            "• Cílový adresář a nahrazování souborů:\n"
            "  - Podsložka JPG: Všechny zpracované JPEG soubory se ukládají do podsložky s názvem 'JPG' uvnitř "
            "vybrané zdrojové složky, což udržuje originální soubory a výstupy přehledně oddělené.\n"
            "  - Zachování (RAW, HEIF, TIFF): Původní soubory těchto profesionálních formátů jsou vždy zachovány "
            "a nikdy se ze zdrojové složky nemažou.\n"
            "  - Zachování (JPG, PNG, WebP, BMP): Také tyto zdrojové soubory zůstávají zachované. Bezpečně pojmenovaný "
            "výsledek se uloží do podsložky 'JPG' a existující výstup se nikdy nepřepíše."
        ),
        
        "about_app_name": "Název",
        "about_app_version": "Verze",
        "about_app_author": "Autor",
        "about_app_face": "Model pro retuš obličejů",
        "about_app_meta": "Metadata engine",
        "about_app_env": "Běhové prostředí"
    }
}

ENGINE_MAP = {
    "English": {
        "Auto": "Auto",
        "CUDA (Nvidia GPU)": "CUDA (Nvidia GPU)",
        "CPU": "CPU",
        "MPS (Apple)": "MPS (Apple)",
        "NPU / AMD (DirectML)": "NPU / AMD (DirectML)"
    },
    "Čeština": {
        "Auto": "Automaticky",
        "CUDA (Nvidia GPU)": "CUDA (Nvidia GPU)",
        "CPU": "CPU",
        "MPS (Apple)": "MPS (Apple)",
        "NPU / AMD (DirectML)": "NPU / AMD (DirectML)"
    }
}

TILE_MAP = {
    "English": {
        "128": "Small memory (Tile 128)",
        "256": "Medium Memory (Tile 256)",
        "512": "Large memory (Tile 512)"
    },
    "Čeština": {
        "128": "Malá paměť (Dlaždice 128)",
        "256": "Střední paměť (Dlaždice 256)",
        "512": "Velká paměť (Dlaždice 512)"
    }
} 
 
 
class CardFrame(ctk.CTkFrame):
    def __init__(self, master, title=None, subtitle=None, **kwargs):
        kwargs.pop("height", None)
        super().__init__(
            master,
            fg_color=CARD_BG,
            corner_radius=14,
            border_width=1,
            border_color=CARD_BORDER,
            **kwargs,
        )
        self.title_lbl = None
        self.subtitle_lbl = None
        if title:
            header = ctk.CTkFrame(self, fg_color="transparent")
            header.pack(fill="x", padx=18, pady=(16, 0))
            self.title_lbl = ctk.CTkLabel(
                header,
                text=title,
                font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
                text_color=("gray15", "gray90"),
            )
            self.title_lbl.pack(anchor="w")
            if subtitle:
                self.subtitle_lbl = ctk.CTkLabel(
                    header,
                    text=subtitle,
                    font=ctk.CTkFont(family="Segoe UI", size=11),
                    text_color=("gray45", "gray55"),
                )
                self.subtitle_lbl.pack(anchor="w", pady=(2, 0))

        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.pack(fill="both", expand=True, padx=18, pady=(10, 16))

    def update_title_and_subtitle(self, title, subtitle=None):
        if self.title_lbl:
            self.title_lbl.configure(text=title)
        if self.subtitle_lbl:
            if subtitle:
                self.subtitle_lbl.configure(text=subtitle)
                self.subtitle_lbl.pack(anchor="w", pady=(2, 0))
            else:
                self.subtitle_lbl.pack_forget()
        elif subtitle and self.title_lbl:
            # Create subtitle if it didn't exist
            header = self.title_lbl.master
            self.subtitle_lbl = ctk.CTkLabel(
                header,
                text=subtitle,
                font=ctk.CTkFont(family="Segoe UI", size=11),
                text_color=("gray45", "gray55"),
            )
            self.subtitle_lbl.pack(anchor="w", pady=(2, 0))



class CustomStdout: 
    def __init__(self, callback): 
        self.callback = callback 
 
    def write(self, string): 
        if string.strip(): 
            self.callback(string.strip()) 
 
    def flush(self): 
        pass 
 
 
class FinalStockAIEnhancerApp(ctk.CTk): 
    def __init__(self): 
        super().__init__() 
        self._loading_config = False  # True while load_config() fills the variables
 
        self.title("MicrostockForge – Automation Engine")
        self.geometry("1250x920")
        self.minsize(1050, 680)
        self.update_idletasks()
        x = (self.winfo_screenwidth() - 1250) // 2
        y = (self.winfo_screenheight() - 920) // 2
        self.geometry(f"1250x920+{max(x, 0)}+{max(y, 0)}") 
 
        self.selected_folder = ctk.StringVar(value="")
        self.selected_folder.trace_add("write", self.save_config)

        self.api_key = ctk.StringVar(value="")
        self.api_key.trace_add("write", self.save_config) 
        self.google_api_key = ctk.StringVar(value="")
        self.openai_api_key = ctk.StringVar(value="")
        self.stability_api_key = ctk.StringVar(value="")
 
        self.ai_provider = ctk.StringVar(value="Google Gemini") 
        self.model_name = ctk.StringVar(value=DEFAULT_ONLINE_METADATA_MODEL) 
 
        self.custom_model_name = ctk.StringVar(value="") 
        self.custom_model_name.trace_add("write", self.save_config) 
 
        self.compute_engine = ctk.StringVar(value="Auto") 
        self.compute_engine.trace_add("write", self.save_config) 
 
        self.upscale_model = ctk.StringVar(value="RealESRGAN_x4plus") 
        self.upscale_model.trace_add("write", self.save_config) 
 
        self.upscale_multiplier = ctk.StringVar(value="2") 
        self.upscale_multiplier.trace_add("write", self.save_config) 
 
        self.tile_size = ctk.StringVar(value="Medium Memory (Tile 256)") 
        self.tile_size.trace_add("write", self.save_config) 
 
        self.face_fix_weight = ctk.DoubleVar(value=0.97) 
        self.face_fix_weight.trace_add("write", self.save_config) 
        
        self.limit_file_size = ctk.BooleanVar(value=True)
        self.limit_file_size.trace_add("write", self.save_config) 

        self.metadata_mode = ctk.StringVar(value="Online")
        self.offline_metadata_model = ctk.StringVar(value=next(iter(OFFLINE_METADATA_MODELS)))
        self.upscale_mode = ctk.StringVar(value="Offline")
        self.online_upscale_model = ctk.StringVar(value=next(iter(ONLINE_UPSCALE_MODELS)))

        self.image_model_source = ctk.StringVar(value=DEFAULT_MODEL)
        self.image_device = ctk.StringVar(value="Auto")
        self.image_output_folder = ctk.StringVar(value=str(APP_DIR / "generated"))
        self.image_offline_only = ctk.BooleanVar(value=False)
        self.image_resolution = ctk.StringVar(value="1024 × 1024")
        self.image_steps = ctk.StringVar(value="25")
        self.image_guidance = ctk.StringVar(value="7.0")
        self.image_seed = ctk.StringVar(value="-1")
        self.image_count = ctk.StringVar(value="1")
        self.image_mode = ctk.StringVar(value="Offline")
        self.image_online_provider = ctk.StringVar(value="Stability AI")

        self.complete_create_enabled = ctk.BooleanVar(value=False)
        self.complete_create_mode = ctk.StringVar(value="Offline")
        self.complete_create_model = ctk.StringVar(value=next(iter(OFFLINE_IMAGE_MODELS)))
        self.complete_create_prompt = ctk.StringVar(value="")
        self.complete_upscale_enabled = ctk.BooleanVar(value=True)
        self.complete_upscale_mode = ctk.StringVar(value="Offline")
        self.complete_upscale_model = ctk.StringVar(value="RealESRGAN_x4plus")
        self.complete_upscale_model.trace_add("write", self._sync_complete_upscale_model)
        self.complete_metadata_enabled = ctk.BooleanVar(value=True)
        self.complete_metadata_mode = ctk.StringVar(value="Online")
        self.complete_metadata_model = ctk.StringVar(value=DEFAULT_ONLINE_METADATA_PROFILE)
        for variable in (
            self.google_api_key,
            self.openai_api_key,
            self.stability_api_key,
            self.metadata_mode,
            self.offline_metadata_model,
            self.upscale_mode,
            self.online_upscale_model,
            self.image_model_source,
            self.image_device,
            self.image_output_folder,
            self.image_offline_only,
            self.image_resolution,
            self.image_steps,
            self.image_guidance,
            self.image_seed,
            self.image_count,
            self.image_mode,
            self.image_online_provider,
            self.complete_create_enabled,
            self.complete_create_mode,
            self.complete_create_model,
            self.complete_create_prompt,
            self.complete_upscale_enabled,
            self.complete_upscale_mode,
            self.complete_upscale_model,
            self.complete_metadata_enabled,
            self.complete_metadata_mode,
            self.complete_metadata_model,
        ):
            variable.trace_add("write", self.save_config)
 
        self.batch_queue = None
        self.queue_window = None
        self.review_exporting = False
        self.processing = False 
        self.stop_event = threading.Event()
        self.gemini_pacer = RequestPacer(GEMINI_MIN_REQUEST_INTERVAL)
        self.running_trends = False 
        self.generating_images = False
        self.image_generator = None
        self.offline_metadata_generator = None
        self.generated_preview_image = None
        self.current_mode = "3" 
        self.current_base_progress = 0.0 
        self.total_files = 1 
        self.ui_queue = Queue() 
        self.after(50, self._process_ui_queue) 
 
        self.language = ctk.StringVar(value="English")
        self.load_config() 
        self._language_cache = self.language.get()
 
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1) 
        self.grid_rowconfigure(0, weight=1) 
 
        self.sidebar_frame = ctk.CTkFrame(self, width=340, corner_radius=0, fg_color=SIDEBAR_BG)
        self.sidebar_frame.grid(row=0, column=0, sticky="ns")
        self.sidebar_frame.grid_propagate(False)
        self.sidebar_frame.grid_columnconfigure(0, weight=1)
        self.sidebar_frame.grid_rowconfigure(11, weight=1)  # spacer between nav and version 
        logo_path = APP_DIR / "Logo" / "Logo MicrostockForge.png"
        has_logo = False
        if logo_path.exists():
            try:
                pil_img = Image.open(logo_path)
                self.logo_image = ctk.CTkImage(
                    light_image=pil_img,
                    dark_image=pil_img,
                    size=(220, 73)
                )
                self.logo_label = ctk.CTkLabel(
                    self.sidebar_frame,
                    image=self.logo_image,
                    text=""
                )
                self.logo_label.grid(row=0, column=0, padx=15, pady=(20, 8), sticky="n")
                has_logo = True
            except Exception:
                pass

        if not has_logo:
            self.logo_label = ctk.CTkLabel( 
                self.sidebar_frame, 
                text="MicrostockForge", 
                font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"), 
                text_color=ACCENT_COLOR,
            ) 
            self.logo_label.grid(row=0, column=0, padx=20, pady=(28, 0), sticky="w") 
 
        self.logo_subtitle = ctk.CTkLabel( 
            self.sidebar_frame, 
            text="Stock Automation Suite", 
            font=ctk.CTkFont(family="Segoe UI", size=11), 
            text_color=("gray45", "gray55"),
        ) 
        if has_logo:
            self.logo_subtitle.grid(row=1, column=0, padx=20, pady=(2, 12), sticky="n")
        else:
            self.logo_subtitle.grid(row=1, column=0, padx=20, pady=(2, 16), sticky="w")

        ctk.CTkFrame(self.sidebar_frame, height=1, fg_color=CARD_BORDER).grid(
            row=2, column=0, sticky="ew", padx=16, pady=(0, 8)
        )

        self.btn_zveitsit = ctk.CTkButton( 
            self.sidebar_frame, 
            text=" ⚡ UPSCALE", 
            fg_color="transparent", 
            text_color=("gray20", "gray80"), 
            hover_color=("gray80", "gray20"), 
            anchor="w",
            height=40,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            command=lambda: self.select_page("1"), 
        ) 
        self.btn_zveitsit.grid(row=3, column=0, padx=12, pady=4, sticky="ew")

        self.btn_metadata = ctk.CTkButton( 
            self.sidebar_frame, 
            text=" 📝 METADATA", 
            fg_color="transparent", 
            text_color=("gray20", "gray80"), 
            hover_color=("gray80", "gray20"), 
            anchor="w", 
            height=40,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            command=lambda: self.select_page("2"), 
        ) 
        self.btn_metadata.grid(row=4, column=0, padx=12, pady=4, sticky="ew")

        self.btn_komplet = ctk.CTkButton( 
            self.sidebar_frame, 
            text=" 🚀 COMPLETE", 
            fg_color="transparent", 
            text_color=("gray20", "gray80"), 
            hover_color=("gray80", "gray20"), 
            anchor="w", 
            height=40,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            command=lambda: self.select_page("3"), 
        ) 
        self.btn_komplet.grid(row=5, column=0, padx=12, pady=4, sticky="ew")

        self.btn_photo_trends = ctk.CTkButton( 
            self.sidebar_frame, 
            text=" 📈 STOCK TRENDS", 
            fg_color="transparent", 
            text_color=("gray20", "gray80"), 
            hover_color=("gray80", "gray20"), 
            anchor="w", 
            height=40,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            command=lambda: self.select_page("photo_trends"), 
        ) 
        self.btn_photo_trends.grid(row=6, column=0, padx=12, pady=4, sticky="ew")

        self.btn_generate_images = ctk.CTkButton(
            self.sidebar_frame,
            text=" 🎨 AI GENERATE IMAGE",
            fg_color="transparent",
            text_color=("gray20", "gray80"),
            hover_color=("gray80", "gray20"),
            anchor="w",
            height=40,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            command=lambda: self.select_page("generate_images"),
        )
        self.btn_generate_images.grid(row=7, column=0, padx=12, pady=4, sticky="ew")

        ctk.CTkFrame(self.sidebar_frame, height=1, fg_color=CARD_BORDER).grid(
            row=8, column=0, sticky="ew", padx=16, pady=12
        )

        self.btn_nastaveni = ctk.CTkButton(
            self.sidebar_frame,
            text=" ⚙️ SETTINGS",
            fg_color="transparent",
            text_color=("gray20", "gray80"),
            hover_color=("gray80", "gray20"),
            anchor="w",
            height=40,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            command=lambda: self.select_page("settings"),
        )
        self.btn_nastaveni.grid(row=9, column=0, padx=12, pady=4, sticky="ew")

        self.btn_about = ctk.CTkButton(
            self.sidebar_frame,
            text=" ℹ️ ABOUT",
            fg_color="transparent",
            text_color=("gray20", "gray80"),
            hover_color=("gray80", "gray20"),
            anchor="w",
            height=40,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            command=lambda: self.select_page("about"),
        )
        self.btn_about.grid(row=10, column=0, padx=12, pady=4, sticky="ew")

        self.version_label = ctk.CTkLabel(
            self.sidebar_frame,
            text=f"v{APP_VERSION}",
            font=ctk.CTkFont(family="Segoe UI", size=10),
            text_color=("gray55", "gray45"),
        )
        self.version_label.grid(row=12, column=0, padx=20, pady=(0, 16), sticky="sw")
 
        self.content_frame = ctk.CTkFrame(self, fg_color="transparent") 
        self.content_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=20) 
        self.content_frame.grid_rowconfigure(0, weight=1)
        self.content_frame.grid_columnconfigure(0, weight=1)
 
        self.create_work_view() 
        self.create_settings_view() 
        self.create_photo_trends_view() 
        self.create_image_generation_view()
        self.create_about_view() 
 
        sys.stdout = CustomStdout(self.log_from_stdout) 
        self.select_page("3")
        self.bind("<Configure>", self._on_window_configure) 
 
        self.update_ui_language()
        self.apply_provider_ui()
        self.update_metadata_backend_ui()
        self.update_upscale_backend_ui()
        self.update_complete_model_lists()
        self.update_image_generation_models()
        self.language.trace_add("write", self.on_language_change)
 
    def create_work_view(self): 
        self.work_frame = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        self.work_frame.grid_columnconfigure(0, weight=1)
        self.work_frame.grid_rowconfigure(0, weight=1)

        self.work_scroll = ctk.CTkScrollableFrame(self.work_frame, fg_color="transparent")
        self.work_scroll.grid(row=0, column=0, sticky="nsew")

        self.work_header = ctk.CTkFrame(self.work_scroll, fg_color="transparent") 
        self.work_header.pack(fill="x", pady=(0, 20)) 

        self.work_title = ctk.CTkLabel( 
            self.work_header, text="Mode", font=ctk.CTkFont(family="Segoe UI", size=24, weight="bold") 
        ) 
        self.work_title.pack(side="left", anchor="w") 

        self.status_badge = ctk.CTkLabel( 
            self.work_header, 
            text="Ready", 
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), 
            fg_color=("gray85", "gray25"), 
            corner_radius=8, 
            text_color=("gray30", "gray70"),
            padx=12,
            pady=4,
        ) 
        self.status_badge.pack(side="right", anchor="e") 
 
        self.f_card = CardFrame(
            self.work_scroll,
            title="Data Source",
            subtitle="Folder with JPG, PNG, WEBP and other supported images",
        )
        self.f_card.pack(fill="x", pady=(0, 15)) 
        
        self.f_entry = ctk.CTkEntry( 
            self.f_card.content, 
            textvariable=self.selected_folder, 
            placeholder_text="Select image folder...", 
            height=35
        ) 
        self.f_entry.pack(side="left", fill="x", expand=True, padx=(0, 10)) 
        self.f_btn = ctk.CTkButton( 
            self.f_card.content, text="Browse...", width=100, height=35, command=self.browse_folder 
        ) 
        self.f_btn.pack(side="right") 

        # Backend controls are intentionally available in the task pages too.
        # The Settings page remains the place for API keys and global defaults.
        self.upscale_backend_work_card = CardFrame(
            self.work_scroll,
            title="Online / Offline Processing",
            subtitle="Choose the processing mode here; no need to open Settings",
        )
        upscale_backend = self.upscale_backend_work_card.content
        upscale_backend.grid_columnconfigure(1, weight=1)
        self.work_upscale_mode_label = ctk.CTkLabel(
            upscale_backend, text="PROCESSING MODE", font=ctk.CTkFont(size=12, weight="bold")
        )
        self.work_upscale_mode_label.grid(row=0, column=0, sticky="w", padx=(0, 12), pady=5)
        self.work_upscale_mode_menu = ctk.CTkOptionMenu(
            upscale_backend,
            values=["Offline", "Online"],
            variable=self.upscale_mode,
            command=lambda _value: self.update_upscale_backend_ui(),
            width=140,
        )
        self.work_upscale_mode_menu.grid(row=0, column=1, sticky="ew", pady=5)
        self.work_online_upscale_label = ctk.CTkLabel(
            upscale_backend, text="ONLINE MODEL", font=ctk.CTkFont(size=12, weight="bold")
        )
        self.work_online_upscale_label.grid(row=1, column=0, sticky="w", padx=(0, 12), pady=5)
        self.work_online_upscale_model_menu = ctk.CTkOptionMenu(
            upscale_backend, values=list(ONLINE_UPSCALE_MODELS), variable=self.online_upscale_model
        )
        self.work_online_upscale_model_menu.grid(row=1, column=1, sticky="ew", pady=5)

        self.metadata_backend_work_card = CardFrame(
            self.work_scroll,
            title="Online / Offline Processing",
            subtitle="Choose processing mode, provider and metadata model here",
        )
        metadata_backend = self.metadata_backend_work_card.content
        metadata_backend.grid_columnconfigure(1, weight=1)
        self.work_metadata_mode_label = ctk.CTkLabel(
            metadata_backend, text="PROCESSING MODE", font=ctk.CTkFont(size=12, weight="bold")
        )
        self.work_metadata_mode_label.grid(row=0, column=0, sticky="w", padx=(0, 12), pady=5)
        self.work_metadata_mode_menu = ctk.CTkOptionMenu(
            metadata_backend,
            values=["Online", "Offline"],
            variable=self.metadata_mode,
            command=lambda _value: self.update_metadata_backend_ui(),
        )
        self.work_metadata_mode_menu.grid(row=0, column=1, sticky="ew", pady=5)
        self.work_offline_metadata_label = ctk.CTkLabel(
            metadata_backend, text="OFFLINE METADATA MODEL", font=ctk.CTkFont(size=12, weight="bold")
        )
        self.work_offline_metadata_label.grid(row=1, column=0, sticky="w", padx=(0, 12), pady=5)
        self.work_offline_metadata_model_menu = ctk.CTkOptionMenu(
            metadata_backend, values=list(OFFLINE_METADATA_MODELS), variable=self.offline_metadata_model
        )
        self.work_offline_metadata_model_menu.grid(row=1, column=1, sticky="ew", pady=5)
        self.work_metadata_provider_label = ctk.CTkLabel(
            metadata_backend, text="PLATFORM", font=ctk.CTkFont(size=12, weight="bold")
        )
        self.work_metadata_provider_label.grid(row=2, column=0, sticky="w", padx=(0, 12), pady=5)
        self.work_metadata_provider_menu = ctk.CTkOptionMenu(
            metadata_backend,
            values=["Google Gemini", "OpenAI"],
            variable=self.ai_provider,
            command=self.on_provider_change,
        )
        self.work_metadata_provider_menu.grid(row=2, column=1, sticky="ew", pady=5)
        self.work_metadata_model_label = ctk.CTkLabel(
            metadata_backend, text="MODEL", font=ctk.CTkFont(size=12, weight="bold")
        )
        self.work_metadata_model_label.grid(row=3, column=0, sticky="w", padx=(0, 12), pady=5)
        self.work_metadata_model_menu = ctk.CTkOptionMenu(
            metadata_backend, values=[], variable=self.model_name, command=self.on_model_change
        )
        self.work_metadata_model_menu.grid(row=3, column=1, sticky="ew", pady=5)
        self.work_custom_model_frame = ctk.CTkFrame(metadata_backend, fg_color="transparent")
        self.work_custom_model_frame.grid_columnconfigure(0, weight=1)
        self.work_custom_model_label = ctk.CTkLabel(
            self.work_custom_model_frame,
            text="MANUAL MODEL ENTRY (ADVANCED):",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#e67e22",
        )
        self.work_custom_model_label.grid(row=0, column=0, sticky="w", pady=(5, 4))
        self.work_custom_model_entry = ctk.CTkEntry(
            self.work_custom_model_frame,
            textvariable=self.custom_model_name,
            placeholder_text="Enter exact identifier (e.g. gemini-3.1-flash-lite-preview)",
        )
        self.work_custom_model_entry.grid(row=1, column=0, sticky="ew")

        self.upscale_settings_frame = CardFrame(
            self.work_scroll,
            title="Upscale Settings (Offline)",
            subtitle="Local GPU/CPU engine, Real-ESRGAN model, tile size and face restoration strength",
        )
         
        self.row2_frame = ctk.CTkFrame(self.upscale_settings_frame.content, fg_color="transparent") 
        self.row2_frame.pack(fill="x", pady=(0, 15)) 
        self.row2_frame.grid_columnconfigure(0, weight=1, uniform="row2")
        self.row2_frame.grid_columnconfigure(1, weight=1, uniform="row2")

        self.engine_sub_frame = ctk.CTkFrame(self.row2_frame, fg_color="transparent") 
        self.engine_sub_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.lbl_engine = ctk.CTkLabel( 
            self.engine_sub_frame, 
            text="COMPUTE ENGINE", 
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), 
        ) 
        self.lbl_engine.pack(anchor="w", pady=(0, 4)) 
        self.dropdown_engine = ctk.CTkOptionMenu( 
            self.engine_sub_frame, 
            values=["Auto", "CUDA (Nvidia GPU)", "CPU", "MPS (Apple)", "NPU / AMD (DirectML)"], 
            variable=self.compute_engine, 
            height=35, 
        ) 
        self.dropdown_engine.pack(fill="x") 
 
        self.umodel_sub_frame = ctk.CTkFrame(self.row2_frame, fg_color="transparent") 
        self.umodel_sub_frame.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        self.lbl_umodel = ctk.CTkLabel( 
            self.umodel_sub_frame, 
            text="UPSCALE MODEL", 
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), 
        ) 
        self.lbl_umodel.pack(anchor="w", pady=(0, 4)) 
        self.dropdown_umodel = ctk.CTkOptionMenu( 
            self.umodel_sub_frame, 
            values=[
                "RealESRGAN_x4plus",
                "RealESRGAN_x2plus",
                "RealESRNet_x4plus",
                "realesr-general-wdn-x4v3",
                "realesr-general-x4v3",
                "RealESRGAN_x4plus_anime_6B"
            ], 
            variable=self.upscale_model, 
            height=35, 
        ) 
        self.dropdown_umodel.pack(fill="x") 
 
        self.row3_frame = ctk.CTkFrame(self.upscale_settings_frame.content, fg_color="transparent") 
        self.row3_frame.pack(fill="x", pady=(0, 15)) 
        self.row3_frame.grid_columnconfigure(0, weight=1, uniform="row3")
        self.row3_frame.grid_columnconfigure(1, weight=1, uniform="row3")

        self.multiplier_sub_frame = ctk.CTkFrame(self.row3_frame, fg_color="transparent") 
        self.multiplier_sub_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.lbl_multiplier = ctk.CTkLabel( 
            self.multiplier_sub_frame, 
            text="UPSCALE MULTIPLIER", 
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), 
        ) 
        self.lbl_multiplier.pack(anchor="w", pady=(0, 4)) 
        self.entry_multiplier = ctk.CTkEntry( 
            self.multiplier_sub_frame, 
            textvariable=self.upscale_multiplier, 
            height=35, 
        ) 
        self.entry_multiplier.pack(fill="x") 
 
        self.tile_sub_frame = ctk.CTkFrame(self.row3_frame, fg_color="transparent") 
        self.tile_sub_frame.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        self.lbl_tile = ctk.CTkLabel( 
            self.tile_sub_frame, 
            text="TILE SIZE (VRAM)", 
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), 
        ) 
        self.lbl_tile.pack(anchor="w", pady=(0, 4)) 
        self.dropdown_tile = ctk.CTkOptionMenu( 
            self.tile_sub_frame, 
            values=["Small memory (Tile 128)", "Medium Memory (Tile 256)", "Large memory (Tile 512)"], 
            variable=self.tile_size, 
            height=35, 
        ) 
        self.dropdown_tile.pack(fill="x") 
 
        self.row4_frame = ctk.CTkFrame(self.upscale_settings_frame.content, fg_color="transparent") 
        self.row4_frame.pack(fill="both", expand=True, pady=(0, 5)) 
 
        self.face_sub_frame = ctk.CTkFrame(self.row4_frame, fg_color="transparent") 
        self.face_sub_frame.pack(side="left", fill="both", expand=True, padx=(0, 0)) 
        self.lbl_face = ctk.CTkLabel( 
            self.face_sub_frame, 
            text="FACE FIX STRENGTH", 
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), 
        ) 
        self.lbl_face.pack(anchor="w", pady=(0, 4)) 
         
        self.face_slider_frame = ctk.CTkFrame(self.face_sub_frame, fg_color="transparent") 
        self.face_slider_frame.pack(fill="x") 
        self.slider_face = ctk.CTkSlider( 
            self.face_slider_frame,  
            from_=0.0,  
            to=1.0,  
            variable=self.face_fix_weight, 
            number_of_steps=100 
        ) 
        self.slider_face.pack(side="left", fill="x", expand=True) 
        self.lbl_face_val = ctk.CTkLabel(self.face_slider_frame, text="0.97", width=40, font=ctk.CTkFont(family="Segoe UI", weight="bold")) 
        self.lbl_face_val.pack(side="right", padx=(10, 0)) 
         
        def update_face_lbl(*args): 
            self.lbl_face_val.configure(text=f"{self.face_fix_weight.get():.2f}") 
        self.face_fix_weight.trace_add("write", update_face_lbl) 
        update_face_lbl() 
        
        self.row5_frame = ctk.CTkFrame(self.work_scroll, fg_color="transparent") 
        self.row5_frame.pack(fill="x", pady=(10, 5)) 
        self.checkbox_limit_size = ctk.CTkCheckBox( 
            self.row5_frame, 
            text="LIMIT FILE SIZE TO 46MB", 
            variable=self.limit_file_size, 
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), 
            fg_color=ACCENT_COLOR, 
            hover_color=ACCENT_HOVER, 
        ) 
        self.checkbox_limit_size.pack(anchor="w", padx=5) 

        self.complete_pipeline_card = CardFrame(
            self.work_scroll,
            title="Complete Process Pipeline",
            subtitle="Enable each stage and independently choose Online or Offline processing",
        )
        pipeline = self.complete_pipeline_card.content
        pipeline.grid_columnconfigure(2, weight=1)

        self.complete_create_check = ctk.CTkCheckBox(
            pipeline, text="1. CREATE IMAGES", variable=self.complete_create_enabled
        )
        self.complete_create_check.grid(row=0, column=0, sticky="w", padx=(0, 10), pady=6)
        self.complete_create_mode_menu = ctk.CTkOptionMenu(
            pipeline, values=["Offline", "Online"], variable=self.complete_create_mode,
            command=lambda _value: self.update_complete_model_lists(), width=120,
        )
        self.complete_create_mode_menu.grid(row=0, column=1, padx=8, pady=6)
        self.complete_create_model_menu = ctk.CTkOptionMenu(
            pipeline, values=list(OFFLINE_IMAGE_MODELS), variable=self.complete_create_model
        )
        self.complete_create_model_menu.grid(row=0, column=2, sticky="ew", padx=(8, 0), pady=6)
        self.complete_prompt_entry = ctk.CTkEntry(
            pipeline,
            textvariable=self.complete_create_prompt,
            placeholder_text="Prompt used when image creation is enabled",
        )
        self.complete_prompt_entry.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(0, 8))

        self.complete_upscale_check = ctk.CTkCheckBox(
            pipeline, text="2. UPSCALE", variable=self.complete_upscale_enabled
        )
        self.complete_upscale_check.grid(row=2, column=0, sticky="w", padx=(0, 10), pady=6)
        self.complete_upscale_mode_menu = ctk.CTkOptionMenu(
            pipeline, values=["Offline", "Online"], variable=self.complete_upscale_mode,
            command=lambda _value: self.update_complete_model_lists(), width=120,
        )
        self.complete_upscale_mode_menu.grid(row=2, column=1, padx=8, pady=6)
        self.complete_upscale_model_menu = ctk.CTkOptionMenu(
            pipeline, values=self._offline_upscale_models(), variable=self.complete_upscale_model
        )
        self.complete_upscale_model_menu.grid(row=2, column=2, sticky="ew", padx=(8, 0), pady=6)

        self.complete_metadata_check = ctk.CTkCheckBox(
            pipeline, text="3. METADATA", variable=self.complete_metadata_enabled
        )
        self.complete_metadata_check.grid(row=3, column=0, sticky="w", padx=(0, 10), pady=6)
        self.complete_metadata_mode_menu = ctk.CTkOptionMenu(
            pipeline, values=["Offline", "Online"], variable=self.complete_metadata_mode,
            command=lambda _value: self.update_complete_model_lists(), width=120,
        )
        self.complete_metadata_mode_menu.grid(row=3, column=1, padx=8, pady=6)
        self.complete_metadata_model_menu = ctk.CTkOptionMenu(
            pipeline,
            values=self._online_metadata_models(),
            variable=self.complete_metadata_model,
            command=lambda _value: self.update_complete_model_lists(),
        )
        self.complete_metadata_model_menu.grid(row=3, column=2, sticky="ew", padx=(8, 0), pady=6)
        self.complete_metadata_custom_entry = ctk.CTkEntry(
            pipeline,
            textvariable=self.custom_model_name,
            placeholder_text="Enter exact API model ID, e.g. gemini-3.1-flash-lite-preview",
        )
        self.complete_pipeline_card.pack(fill="x", pady=(10, 5))
 
        self.start_btn = ctk.CTkButton( 
            self.work_scroll, 
            text="START ACTION", 
            height=48, 
            font=ctk.CTkFont(family="Segoe UI", size=15, weight="bold"), 
            fg_color=ACCENT_GREEN,
            hover_color=ACCENT_GREEN_HOVER,
            text_color="white",
            corner_radius=10,
            command=self.start_processing_thread, 
        ) 
        self.start_btn.pack(fill="x", pady=(20, 10)) 

        self.stop_btn = ctk.CTkButton(
            self.work_scroll,
            text="STOP",
            height=36,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            fg_color="#dc2626",
            hover_color="#b91c1c",
            text_color="white",
            text_color_disabled=("gray55", "gray55"),
            corner_radius=10,
            state="disabled",
            command=self.request_stop,
        )
        self.stop_btn.pack(fill="x", pady=(0, 10))

        self.queue_button = ctk.CTkButton(
            self.work_scroll, text=self.t("btn_queue"),
            height=38, command=self.open_queue_window,
        )
        self.queue_button.pack(fill="x", pady=(0, 10))
 
        # Progress bar + percent label: side-by-side layout with transparent background
        # to avoid overlapping and visible background box artifacts.
        self.progress_wrapper = ctk.CTkFrame(
            self.work_scroll,
            fg_color="transparent",
            height=26,
        )
        self.progress_wrapper.pack(fill="x", pady=(0, 5))

        self.progress_label = ctk.CTkLabel(
            self.progress_wrapper,
            text="0%",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=("gray15", "gray90"),
            fg_color="transparent",
        )
        self.progress_label.pack(side="right", padx=(10, 0))

        self.progress_bar = ctk.CTkProgressBar(
            self.progress_wrapper,
            height=12,
            progress_color=ACCENT_GREEN,
            border_width=0,
        )
        self.progress_bar.pack(side="left", fill="x", expand=True, pady=7)
        self.progress_bar.set(0)

        self.log_card = CardFrame(self.work_scroll, title="Activity Log", subtitle="Processing output and API messages")
        self.log_card.pack(fill="both", expand=True, pady=(10, 0))

        log_toolbar = ctk.CTkFrame(self.log_card.content, fg_color="transparent")
        log_toolbar.pack(fill="x", pady=(0, 8))
        self.clear_log_btn = ctk.CTkButton(
            log_toolbar,
            text="Clear log",
            width=90,
            height=28,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            fg_color=("gray85", "gray30"),
            hover_color=("gray75", "gray40"),
            text_color=("gray25", "gray85"),
            command=self.clear_log,
        )
        self.clear_log_btn.pack(side="right")

        log_container = ctk.CTkFrame(self.log_card.content, fg_color="transparent")
        log_container.pack(fill="both", expand=True)

        self.log_text = ctk.CTkTextbox(
            log_container,
            font=ctk.CTkFont(family="Consolas", size=12),
            fg_color=("gray96", "gray10"),
            corner_radius=10,
            border_width=1,
            border_color=CARD_BORDER,
            wrap="none",
        )
        self.log_text.pack(fill="both", expand=True)
        self.log_text.bind("<Enter>", lambda e: self.log_text.focus_set())
        self.log_text.bind("<MouseWheel>", self._on_log_mousewheel)
        self.log_text.bind("<Button-4>", self._on_log_mousewheel)
        self.log_text.bind("<Button-5>", self._on_log_mousewheel)
 
    def create_settings_view(self): 
        self.settings_frame = ctk.CTkScrollableFrame(self.content_frame, fg_color="transparent") 
        self.sett_title = ctk.CTkLabel( 
            self.settings_frame, 
            text="AI Tools Configuration", 
            font=ctk.CTkFont(family="Segoe UI", size=24, weight="bold"), 
        ) 
        self.sett_title.pack(anchor="w", pady=(0, 20)) 
 
        self.settings_card = CardFrame(self.settings_frame, title="Provider Settings")
        self.settings_card.pack(fill="x", pady=(0, 15))

        self.row1_frame = ctk.CTkFrame(self.settings_card.content, fg_color="transparent") 
        self.row1_frame.pack(fill="x", pady=(0, 15)) 
        self.row1_frame.grid_columnconfigure(0, weight=1, uniform="sett_row1")
        self.row1_frame.grid_columnconfigure(1, weight=1, uniform="sett_row1")

        self.plat_sub_frame = ctk.CTkFrame(self.row1_frame, fg_color="transparent") 
        self.plat_sub_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.lbl_platform = ctk.CTkLabel( 
            self.plat_sub_frame, 
            text="PLATFORM", 
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), 
        ) 
        self.lbl_platform.pack(anchor="w", pady=(0, 4)) 
        self.dropdown_provider = ctk.CTkOptionMenu( 
            self.plat_sub_frame, 
            values=["Google Gemini", "OpenAI ChatGPT"], 
            variable=self.ai_provider, 
            command=self.on_provider_change, 
            height=35, 
        ) 
        self.dropdown_provider.pack(fill="x") 
 
        self.key_sub_frame = ctk.CTkFrame(self.row1_frame, fg_color="transparent") 
        self.key_sub_frame.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        self.lbl_key = ctk.CTkLabel( 
            self.key_sub_frame, 
            text="API KEY", 
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), 
        ) 
        self.lbl_key.pack(anchor="w", pady=(0, 4)) 
        self.entry_key = ctk.CTkEntry( 
            self.key_sub_frame, 
            textvariable=self.google_api_key, 
            placeholder_text="Enter secret API key...", 
            show="*", 
            height=35, 
        ) 
        self.entry_key.pack(fill="x") 
 
        self.model_card = CardFrame(self.settings_frame, title="Model Configuration")
        self.model_card.pack(fill="x", pady=(0, 15))

        self.lbl_model = ctk.CTkLabel( 
            self.model_card.content, 
            text="MODEL", 
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), 
        ) 
        self.lbl_model.pack(anchor="w", pady=(0, 4)) 
        self.dropdown_model = ctk.CTkOptionMenu( 
            self.model_card.content, 
            values=[], 
            variable=self.model_name, 
            command=self.on_model_change, 
            height=35, 
        ) 
        self.dropdown_model.pack(fill="x", pady=(0, 10)) 
 
        self.custom_model_frame = ctk.CTkFrame(self.model_card.content, fg_color="transparent") 
        self.lbl_custom_model = ctk.CTkLabel( 
            self.custom_model_frame, 
            text="MANUAL MODEL ENTRY (ADVANCED):", 
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), 
            text_color="#e67e22", 
        ) 
        self.lbl_custom_model.pack(anchor="w", pady=(5, 4)) 
        self.entry_custom_model = ctk.CTkEntry( 
            self.custom_model_frame, 
            textvariable=self.custom_model_name, 
            placeholder_text="Enter exact identifier (e.g. gemini-3.5-flash-lite)", 
            height=35, 
        ) 
        self.entry_custom_model.pack(fill="x") 
 
        self.update_model_dropdown_list() 

        self.backend_card = CardFrame(self.settings_frame, title="Online / Offline AI Backends")
        self.backend_card.pack(fill="x", pady=(0, 15))
        backend = self.backend_card.content
        backend.grid_columnconfigure(1, weight=1)

        self.lbl_metadata_mode = ctk.CTkLabel(backend, text="METADATA MODE", font=ctk.CTkFont(size=12, weight="bold"))
        self.lbl_metadata_mode.grid(row=0, column=0, sticky="w", padx=(0, 12), pady=5)
        self.metadata_mode_menu = ctk.CTkOptionMenu(
            backend, values=["Online", "Offline"], variable=self.metadata_mode,
            command=lambda _value: self.update_metadata_backend_ui(),
        )
        self.metadata_mode_menu.grid(row=0, column=1, sticky="ew", pady=5)
        self.lbl_offline_metadata_model = ctk.CTkLabel(backend, text="OFFLINE METADATA MODEL", font=ctk.CTkFont(size=12, weight="bold"))
        self.lbl_offline_metadata_model.grid(row=1, column=0, sticky="w", padx=(0, 12), pady=5)
        self.offline_metadata_model_menu = ctk.CTkOptionMenu(
            backend, values=list(OFFLINE_METADATA_MODELS), variable=self.offline_metadata_model
        )
        self.offline_metadata_model_menu.grid(row=1, column=1, sticky="ew", pady=5)

        self.lbl_stability_key = ctk.CTkLabel(backend, text="STABILITY AI API KEY", font=ctk.CTkFont(size=12, weight="bold"))
        self.lbl_stability_key.grid(row=2, column=0, sticky="w", padx=(0, 12), pady=5)
        self.entry_stability_key = ctk.CTkEntry(
            backend, textvariable=self.stability_api_key, show="*", placeholder_text="Stability AI API key"
        )
        self.entry_stability_key.grid(row=2, column=1, sticky="ew", pady=5)

        self.lbl_upscale_mode = ctk.CTkLabel(backend, text="UPSCALE MODE", font=ctk.CTkFont(size=12, weight="bold"))
        self.lbl_upscale_mode.grid(row=3, column=0, sticky="w", padx=(0, 12), pady=5)
        upscale_backend_row = ctk.CTkFrame(backend, fg_color="transparent")
        upscale_backend_row.grid(row=3, column=1, sticky="ew", pady=5)
        upscale_backend_row.grid_columnconfigure(1, weight=1)
        self.upscale_mode_menu = ctk.CTkOptionMenu(
            upscale_backend_row, values=["Offline", "Online"], variable=self.upscale_mode,
            command=lambda _value: self.update_upscale_backend_ui(), width=120,
        )
        self.upscale_mode_menu.grid(row=0, column=0, padx=(0, 8))
        self.online_upscale_model_menu = ctk.CTkOptionMenu(
            upscale_backend_row, values=list(ONLINE_UPSCALE_MODELS), variable=self.online_upscale_model
        )
        self.online_upscale_model_menu.grid(row=0, column=1, sticky="ew")
 
        # Language Settings Card
        self.lang_card = CardFrame(self.settings_frame, title="App Settings")
        self.lang_card.pack(fill="x", pady=(0, 15))

        self.lbl_language = ctk.CTkLabel(
            self.lang_card.content,
            text="INTERFACE LANGUAGE",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        )
        self.lbl_language.pack(anchor="w", pady=(0, 4))
        self.dropdown_language = ctk.CTkOptionMenu(
            self.lang_card.content,
            values=["English", "Čeština"],
            variable=self.language,
            height=35,
        )
        self.dropdown_language.pack(fill="x")
 
    def create_photo_trends_view(self): 
        self.photo_trends_frame = ctk.CTkFrame(self.content_frame, fg_color="transparent") 
        self.photo_trends_frame.grid_rowconfigure(0, weight=0)  # title
        self.photo_trends_frame.grid_rowconfigure(1, weight=0)  # scanner controls
        self.photo_trends_frame.grid_rowconfigure(2, weight=1)  # results table
        self.photo_trends_frame.grid_rowconfigure(3, weight=0)  # export button
        self.photo_trends_frame.grid_columnconfigure(0, weight=1)

        self.p_trends_title = ctk.CTkLabel( 
            self.photo_trends_frame, 
            text="Market Trends", 
            font=ctk.CTkFont(family="Segoe UI", size=24, weight="bold"), 
        ) 
        self.p_trends_title.grid(row=0, column=0, sticky="w", pady=(0, 20)) 
 
        self.trends_controls_card = CardFrame(self.photo_trends_frame, title="Scanner Controls")
        self.trends_controls_card.grid(row=1, column=0, sticky="ew", padx=0, pady=(0, 15))

        self.photo_start_btn = ctk.CTkButton( 
            self.trends_controls_card.content, 
            text="SCAN MARKET", 
            height=48, 
            font=ctk.CTkFont(family="Segoe UI", size=15, weight="bold"), 
            fg_color=ACCENT_BLUE,
            hover_color=ACCENT_BLUE_HOVER, 
            text_color="white",
            corner_radius=10,
            command=self.start_photo_trends_thread, 
        ) 
        self.photo_start_btn.pack(fill="x") 
 
        self.photo_progress_wrapper = ctk.CTkFrame(
            self.trends_controls_card.content,
            fg_color="transparent",
            height=26,
        )
        self.photo_progress_wrapper.pack(fill="x", pady=(15, 0))

        self.photo_progress_label = ctk.CTkLabel(
            self.photo_progress_wrapper,
            text="0%",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=("gray15", "gray90"),
            fg_color="transparent",
        )
        self.photo_progress_label.pack(side="right", padx=(10, 0))

        self.photo_progress = ctk.CTkProgressBar(
            self.photo_progress_wrapper,
            height=10,
            progress_color=ACCENT_BLUE,
            border_width=0,
        )
        self.photo_progress.pack(side="left", fill="x", expand=True, pady=8)
        self.photo_progress.set(0) 
 
        self.trends_data_card = CardFrame(self.photo_trends_frame, title="Trending Keywords Data")
        self.trends_data_card.grid(row=2, column=0, sticky="nsew", pady=(0, 15))

        style = ttk.Style()
        style.theme_use("default")

        is_dark = ctk.get_appearance_mode() == "Dark"
        bg_color = CARD_BG[1] if is_dark else CARD_BG[0]
        text_color = "#e2e8f0" if is_dark else "#1e293b"
        heading_bg = "#334155" if is_dark else "#e2e8f0"
        selected_color = ACCENT_COLOR

        style.configure(
            "Clean.Treeview",
            background=bg_color,
            foreground=text_color,
            fieldbackground=bg_color,
            borderwidth=0,
            rowheight=36,
            font=("Segoe UI", 12),
        )
        style.configure(
            "Clean.Treeview.Heading",
            background=heading_bg,
            foreground=text_color,
            borderwidth=0,
            font=("Segoe UI", 12, "bold"),
        )
        style.map("Clean.Treeview", background=[("selected", selected_color)], foreground=[("selected", "white")])
        style.map("Clean.Treeview.Heading", background=[("active", heading_bg)])
 
        self.trends_data_card.content.grid_rowconfigure(0, weight=1)
        self.trends_data_card.content.grid_columnconfigure(0, weight=1)

        self.table_container = ctk.CTkFrame(self.trends_data_card.content, fg_color="transparent") 
        self.table_container.grid(row=0, column=0, sticky="nsew")
        self.table_container.grid_rowconfigure(0, weight=1)
        self.table_container.grid_columnconfigure(0, weight=1)
 
        columns = ("platform", "phrase") 
        self.tree = ttk.Treeview( 
            self.table_container, 
            columns=columns, 
            show="headings", 
            style="Clean.Treeview", 
        ) 
 
        self.tree.heading("platform", text="Stock Agency") 
        self.tree.heading("phrase", text="Keyword / Phrase (What to shoot)") 
 
        self.tree.column("platform", width=180, minwidth=120, anchor="center", stretch=False) 
        self.tree.column("phrase", width=600, minwidth=200, anchor="w", stretch=True) 

        self.table_container.bind("<Configure>", self._resize_trends_columns)
 
        scrollbar = ctk.CTkScrollbar(
            self.table_container,
            orientation="vertical",
        ) 
        self.tree.configure(yscrollcommand=scrollbar.set) 
        scrollbar.configure(command=self.tree.yview)
 
        self.tree.pack(side="left", fill="both", expand=True) 
        scrollbar.pack(side="right", fill="y") 

        self.trends_empty_hint = ctk.CTkLabel( 
            self.trends_data_card.content, 
            text="No trend data yet — click SCAN MARKET to fetch keywords.", 
            font=ctk.CTkFont(family="Segoe UI", size=12), 
            text_color=("gray50", "gray55"),
        ) 
        self.trends_empty_hint.grid(row=1, column=0, sticky="w", pady=(8, 0)) 
 
        self.photo_export_btn = ctk.CTkButton( 
            self.photo_trends_frame, 
            text="EXPORT TO TEXT FILE", 
            height=45, 
            font=ctk.CTkFont(family="Segoe UI", size=15, weight="bold"), 
            fg_color="#27ae60", 
            hover_color="#229954",
            text_color="white",
            command=self.export_photo_trends_to_txt, 
        ) 
        self.photo_export_btn.grid(row=3, column=0, sticky="ew") 

    def create_image_generation_view(self):
        self.image_generation_frame = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        self.image_generation_frame.grid_columnconfigure(0, weight=1)
        self.image_generation_frame.grid_rowconfigure(0, weight=1)

        scroll = ctk.CTkScrollableFrame(self.image_generation_frame, fg_color="transparent")
        scroll.grid(row=0, column=0, sticky="nsew")
        scroll.grid_columnconfigure(0, weight=1)

        self.image_generation_title = ctk.CTkLabel(
            scroll,
            text="Generate Images from Text Prompts",
            font=ctk.CTkFont(family="Segoe UI", size=24, weight="bold"),
        )
        self.image_generation_title.pack(fill="x", anchor="w", pady=(0, 20))

        self.image_model_card = CardFrame(scroll, title="Offline Model & Hardware")
        self.image_model_card.pack(fill="x", pady=(0, 15))
        model_grid = self.image_model_card.content
        model_grid.grid_columnconfigure(1, weight=1)

        image_backend_row = ctk.CTkFrame(model_grid, fg_color="transparent")
        image_backend_row.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        image_backend_row.grid_columnconfigure(1, weight=1)
        self.image_mode_menu = ctk.CTkOptionMenu(
            image_backend_row, values=["Offline", "Online"], variable=self.image_mode,
            command=lambda _value: self.update_image_generation_models(), width=120,
        )
        self.image_mode_menu.grid(row=0, column=0, padx=(0, 8))
        self.image_provider_menu = ctk.CTkOptionMenu(
            image_backend_row, values=list(ONLINE_IMAGE_MODELS), variable=self.image_online_provider,
            command=lambda _value: self.update_image_generation_models(),
        )
        self.image_provider_menu.grid(row=0, column=1, sticky="ew")

        self.lbl_generation_device = ctk.CTkLabel(
            model_grid, text="COMPUTE DEVICE", font=ctk.CTkFont(size=12, weight="bold")
        )
        self.lbl_generation_device.grid(row=1, column=0, sticky="w", padx=(0, 12), pady=(0, 10))
        self.image_device_menu = ctk.CTkOptionMenu(
            model_grid,
            values=["Auto", "CUDA", "MPS", "CPU"],
            variable=self.image_device,
            width=180,
        )
        self.image_device_menu.grid(row=1, column=1, sticky="w", pady=(0, 10))

        self.lbl_generation_model = ctk.CTkLabel(
            model_grid,
            text="MODEL ID OR LOCAL MODEL FOLDER",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.lbl_generation_model.grid(row=2, column=0, columnspan=2, sticky="w")
        self.image_model_entry = ctk.CTkComboBox(
            model_grid,
            variable=self.image_model_source,
            values=list(OFFLINE_IMAGE_MODELS),
            height=36,
        )
        self.image_model_entry.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(4, 10))

        self.image_offline_checkbox = ctk.CTkCheckBox(
            model_grid,
            text="Offline only (use an already downloaded/local model)",
            variable=self.image_offline_only,
        )
        self.image_offline_checkbox.grid(row=4, column=0, columnspan=2, sticky="w", pady=(0, 10))

        self.lbl_generation_output = ctk.CTkLabel(
            model_grid, text="OUTPUT FOLDER", font=ctk.CTkFont(size=12, weight="bold")
        )
        self.lbl_generation_output.grid(row=5, column=0, columnspan=2, sticky="w")
        output_row = ctk.CTkFrame(model_grid, fg_color="transparent")
        output_row.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        output_row.grid_columnconfigure(0, weight=1)
        self.image_output_entry = ctk.CTkEntry(
            output_row, textvariable=self.image_output_folder, height=36
        )
        self.image_output_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.image_output_button = ctk.CTkButton(
            output_row, text="Browse...", width=110, height=36, command=self.browse_generation_output
        )
        self.image_output_button.grid(row=0, column=1)

        self.image_prompt_card = CardFrame(scroll, title="Text Prompt")
        self.image_prompt_card.pack(fill="x", pady=(0, 15))
        self.lbl_generation_prompt = ctk.CTkLabel(
            self.image_prompt_card.content, text="PROMPT", font=ctk.CTkFont(size=12, weight="bold")
        )
        self.lbl_generation_prompt.pack(fill="x", anchor="w")
        self.image_prompt_text = ctk.CTkTextbox(self.image_prompt_card.content, height=105, wrap="word")
        self.image_prompt_text.pack(fill="x", pady=(4, 10))
        self.lbl_generation_negative = ctk.CTkLabel(
            self.image_prompt_card.content,
            text="NEGATIVE PROMPT",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.lbl_generation_negative.pack(fill="x", anchor="w")
        self.image_negative_text = ctk.CTkTextbox(self.image_prompt_card.content, height=70, wrap="word")
        self.image_negative_text.pack(fill="x", pady=(4, 0))

        self.image_options_card = CardFrame(scroll, title="Generation Settings")
        self.image_options_card.pack(fill="x", pady=(0, 15))
        options = self.image_options_card.content
        for column in range(5):
            options.grid_columnconfigure(column, weight=1)

        option_specs = (
            ("lbl_generation_resolution", "RESOLUTION", self.image_resolution, ["1024 × 1024", "1216 × 832", "832 × 1216", "768 × 768"]),
            ("lbl_generation_steps", "STEPS", self.image_steps, None),
            ("lbl_generation_guidance", "GUIDANCE", self.image_guidance, None),
            ("lbl_generation_seed", "SEED (-1 = RANDOM)", self.image_seed, None),
            ("lbl_generation_count", "NUMBER OF IMAGES", self.image_count, ["1", "2", "3", "4"]),
        )
        for column, (attr, label_text, variable, values) in enumerate(option_specs):
            label = ctk.CTkLabel(options, text=label_text, font=ctk.CTkFont(size=11, weight="bold"))
            label.grid(row=0, column=column, sticky="w", padx=(0, 8))
            setattr(self, attr, label)
            if values:
                control = ctk.CTkOptionMenu(options, variable=variable, values=values, height=35)
            else:
                control = ctk.CTkEntry(options, textvariable=variable, height=35)
            control.grid(row=1, column=column, sticky="ew", padx=(0, 8), pady=(4, 0))

        self.image_generate_button = ctk.CTkButton(
            scroll,
            text="GENERATE IMAGES",
            height=48,
            font=ctk.CTkFont(family="Segoe UI", size=15, weight="bold"),
            fg_color=ACCENT_GREEN,
            hover_color=ACCENT_GREEN_HOVER,
            command=self.start_image_generation,
        )
        self.image_generate_button.pack(fill="x", pady=(0, 15))

        self.image_output_card = CardFrame(scroll, title="Output & Preview")
        self.image_output_card.pack(fill="x", pady=(0, 15))
        self.image_generation_progress = ctk.CTkProgressBar(
            self.image_output_card.content, height=10, progress_color=ACCENT_GREEN
        )
        self.image_generation_progress.pack(fill="x", pady=(0, 8))
        self.image_generation_progress.set(0)
        self.image_generation_status = ctk.CTkLabel(
            self.image_output_card.content,
            text="Ready for local generation",
            text_color=("gray35", "gray70"),
            anchor="w",
        )
        self.image_generation_status.pack(fill="x", pady=(0, 8))
        self.image_generation_hint = ctk.CTkLabel(
            self.image_output_card.content,
            text="The first model load needs internet; then enable Offline only.",
            text_color=("gray50", "gray55"),
            anchor="w",
        )
        self.image_generation_hint.pack(fill="x", pady=(0, 8))
        self.image_preview_label = ctk.CTkLabel(
            self.image_output_card.content,
            text="",
            height=280,
            fg_color=("gray92", "gray18"),
            corner_radius=10,
        )
        self.image_preview_label.pack(fill="x")
  
    def create_about_view(self):
        self.about_frame = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        self.about_frame.grid_columnconfigure(0, weight=1)
        self.about_frame.grid_rowconfigure(0, weight=1)

        about_scroll = ctk.CTkScrollableFrame(self.about_frame, fg_color="transparent")
        about_scroll.grid(row=0, column=0, sticky="nsew")
        about_scroll.grid_columnconfigure(0, weight=1)

        title_frame = ctk.CTkFrame(about_scroll, fg_color="transparent")
        title_frame.pack(fill="x", pady=(0, 20))
        
        self.about_title = ctk.CTkLabel(
            title_frame,
            text="Help & About",
            font=ctk.CTkFont(family="Segoe UI", size=24, weight="bold")
        )
        self.about_title.pack(side="left", anchor="w")

        self.card_models = CardFrame(
            about_scroll,
            title="AI Models for Image Upscaling (Upscale)",
            subtitle="Description and recommended usage of integrated AI models"
        )
        self.card_models.pack(fill="x", pady=(0, 15))

        models_text = (
            "• RealESRGAN_x4plus (General):\n"
            "  Suitable for standard and real-world photographs. Provides high sharpness and detail. However, it may "
            "sometimes generate subtle patterns or artifacts on flat, uniform areas (e.g. sky).\n\n"
            "• RealESRGAN_x2plus (Native 2x):\n"
            "  Specifically trained for 2x upscaling. If you do not require 4x upscaling, this model is the ideal choice. "
            "It is significantly faster, consumes far less GPU memory (VRAM), and the resulting image does not suffer "
            "from artifacts caused by downsampling from 4x.\n\n"
            "• RealESRNet_x4plus (Smooth / Artifact-free):\n"
            "  An alternative model to x4plus. Unlike the GAN version, it does not generate artificial textures and "
            "prevents typical 'painted' patterns. Good for portraits, smooth surfaces, or product shots.\n\n"
            "• realesr-general-wdn-x4v3 (Denoise & Clean):\n"
            "  General model supplemented with a noise reduction module (Wide Denoise). Removes JPEG compression "
            "artifacts and grain. This is the best choice for cleaning up photos before submitting to stock agencies.\n\n"
            "• realesr-general-x4v3 (Fast General):\n"
            "  Very fast and lightweight general model. Offers a good balance of speed and quality for standard, "
            "less demanding images.\n\n"
            "• RealESRGAN_x4plus_anime_6B (Illustrations):\n"
            "  Optimized exclusively for drawings, anime, vector graphics, logos, and flat illustrations."
        )

        self.lbl_models_desc = ctk.CTkLabel(
            self.card_models.content,
            text=models_text,
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=("gray20", "gray85"),
            justify="left",
            anchor="w",
            wraplength=600
        )
        self.lbl_models_desc.pack(fill="x", anchor="w")

        self.card_settings = CardFrame(
            about_scroll,
            title="Settings & Parameters Description",
            subtitle="How to correctly configure the application for best results"
        )
        self.card_settings.pack(fill="x", pady=(0, 15))

        settings_text = (
            "• Compute Engine (Hardware unit):\n"
            "  - CUDA (Nvidia GPU): Fastest choice for computers with dedicated Nvidia graphics cards.\n"
            "  - CPU: Calculations run on the processor. This option is very slow.\n"
            "  - MPS (Apple): Hardware acceleration for Apple Mac computers (M1/M2/M3).\n"
            "  - NPU / AMD (DirectML): Support for AMD graphics cards and dedicated NPU units (requires torch-directml).\n"
            "  - Auto: Automatically selects the fastest available computing unit on your system.\n\n"
            "• Face Fix Strength (Face restoration intensity):\n"
            "  Uses GFPGAN v1.4 model to detect and restore blurry or low-quality faces in the image. "
            "The value determines the blend ratio of the restored face with the original image. The default value of 0.97 "
            "ensures natural-looking retouching while preserving the original identity of the face.\n\n"
            "• Tile Size (VRAM partitioning):\n"
            "  Splits the processed image into smaller pieces (tiles), which saves graphics card memory (VRAM). "
            "If the program crashes with an Out of Memory error during upscaling, lower the tile size to "
            "Small memory (Tile 128).\n\n"
            "• AI Tagging & Metadata:\n"
            "  The program analyzes the resulting images using advanced visual AI models (Google Gemini or OpenAI). "
            "It then automatically generates and writes keywords, titles, and descriptions directly into the file "
            "(supporting EXIF, IPTC, and XMP standard fields)."
        )

        self.lbl_settings_desc = ctk.CTkLabel(
            self.card_settings.content,
            text=settings_text,
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=("gray20", "gray85"),
            justify="left",
            anchor="w",
            wraplength=600
        )
        self.lbl_settings_desc.pack(fill="x", anchor="w")

        self.card_formats = CardFrame(
            about_scroll,
            title="Supported Formats & Storage",
            subtitle="Information about supported input files and output storage structure"
        )
        self.card_formats.pack(fill="x", pady=(0, 15))

        self.lbl_formats_desc = ctk.CTkLabel(
            self.card_formats.content,
            text="",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=("gray20", "gray85"),
            justify="left",
            anchor="w",
            wraplength=600
        )
        self.lbl_formats_desc.pack(fill="x", anchor="w")

        self.card_app = CardFrame(
            about_scroll,
            title="About Application",
            subtitle="Version and system information"
        )
        self.card_app.pack(fill="x", pady=(0, 10))

        app_info_text = (
            f"Name: MicrostockForge – Automation Engine\n"
            f"Version: {APP_VERSION}\n"
            f"Author: {APP_AUTHOR}\n"
            f"Face Restoration Model: GFPGAN v1.4 (Clean Arch)\n"
            f"Metadata Engine: pyexiv2 (EXIF, IPTC, XMP standard)\n"
            f"Runtime Environment: Python {sys.version.split()[0]} | CTk {ctk.__version__}"
        )

        self.lbl_app_info = ctk.CTkLabel(
            self.card_app.content,
            text=app_info_text,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=("gray30", "gray80"),
            justify="left",
            anchor="w",
            wraplength=600
        )
        self.lbl_app_info.pack(fill="x", anchor="w")

        # Dynamic responsive wraplength bindings
        self.card_models.content.bind("<Configure>", lambda e: self._resize_label_wrap(e, self.lbl_models_desc))
        self.card_settings.content.bind("<Configure>", lambda e: self._resize_label_wrap(e, self.lbl_settings_desc))
        self.card_app.content.bind("<Configure>", lambda e: self._resize_label_wrap(e, self.lbl_app_info))


    def _resize_label_wrap(self, event, label):
        if event.widget == label.master:
            width = event.width - 16
            if width > 50:
                label.configure(wraplength=width)

    def on_provider_change(self, choice): 
        if choice == "Google Gemini": 
            self.model_name.set(DEFAULT_ONLINE_METADATA_MODEL) 
            self.entry_key.configure(textvariable=self.google_api_key)
        else: 
            self.model_name.set(next(iter(ONLINE_METADATA_MODELS["OpenAI"].values()))) 
            self.entry_key.configure(textvariable=self.openai_api_key)
        self.update_model_dropdown_list() 
        self.save_config() 
 
    def apply_provider_ui(self):
        """Show the key and model controls for the saved provider.

        Unlike on_provider_change(), this keeps the saved model: that method
        resets the model to the provider default and is meant for the user
        switching provider, not for application start-up.
        """
        if self.ai_provider.get() == "Google Gemini":
            self.entry_key.configure(textvariable=self.google_api_key)
        else:
            self.entry_key.configure(textvariable=self.openai_api_key)
        self.update_model_dropdown_list()

    def on_model_change(self, choice): 
        if choice in ["Custom model...", "Vlastní model..."]: 
            self.custom_model_frame.pack(fill="x", pady=(5, 15)) 
            self.work_custom_model_frame.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, 5))
        else: 
            self.custom_model_frame.pack_forget() 
            self.work_custom_model_frame.grid_forget()
        self.save_config() 
 
    def update_model_dropdown_list(self): 
        if self.ai_provider.get() == "Google Gemini": 
            list_models = list(ONLINE_METADATA_MODELS["Google Gemini"].values()) + ["Custom model..."]
        else: 
            list_models = list(ONLINE_METADATA_MODELS["OpenAI"].values()) + ["Custom model..."]
        self.dropdown_model.configure(values=list_models) 
        self.work_metadata_model_menu.configure(values=list_models)
        if self.model_name.get() not in list_models:
            self.model_name.set(list_models[0])
        if self.model_name.get() == "Custom model...": 
            self.custom_model_frame.pack(fill="x", pady=(5, 15)) 
            self.work_custom_model_frame.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, 5))
        else: 
            self.custom_model_frame.pack_forget() 
            self.work_custom_model_frame.grid_forget()

    @staticmethod
    def _offline_upscale_models():
        return [
            "RealESRGAN_x4plus",
            "RealESRGAN_x2plus",
            "RealESRNet_x4plus",
            "realesr-general-wdn-x4v3",
            "realesr-general-x4v3",
            "RealESRGAN_x4plus_anime_6B",
        ]

    @staticmethod
    def _online_metadata_models():
        profiles = [
            f"{provider} | {model_id}"
            for provider, models in ONLINE_METADATA_MODELS.items()
            for model_id in models.values()
        ]
        profiles.extend([
            "Google Gemini | Custom model...",
            "OpenAI | Custom model...",
        ])
        return profiles

    @staticmethod
    def _online_generation_models():
        return [
            f"{provider} | {label}"
            for provider, models in ONLINE_IMAGE_MODELS.items()
            for label in models
        ]

    @staticmethod
    def _set_menu_values(menu, variable, values):
        menu.configure(values=values)
        if variable.get() not in values:
            variable.set(values[0])

    def update_metadata_backend_ui(self):
        offline = self.metadata_mode.get() == "Offline"
        self.offline_metadata_model_menu.configure(state="normal" if offline else "disabled")
        self.work_offline_metadata_model_menu.configure(state="normal" if offline else "disabled")
        self.dropdown_provider.configure(state="disabled" if offline else "normal")
        self.dropdown_model.configure(state="disabled" if offline else "normal")
        self.work_metadata_provider_menu.configure(state="disabled" if offline else "normal")
        self.work_metadata_model_menu.configure(state="disabled" if offline else "normal")
        if offline:
            self.work_custom_model_frame.grid_forget()
        elif self.model_name.get() in ["Custom model...", "Vlastní model..."]:
            self.work_custom_model_frame.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, 5))

    def update_upscale_backend_ui(self):
        online = self.upscale_mode.get() == "Online"
        self.online_upscale_model_menu.configure(state="normal" if online else "disabled")
        self.work_online_upscale_model_menu.configure(state="normal" if online else "disabled")
        self.dropdown_umodel.configure(state="disabled" if online else "normal")

    def _sync_complete_upscale_model(self, *_args):
        """Keep the shared Upscale Settings model aligned with Complete Process."""
        if self._loading_config:
            return
        if self.complete_upscale_mode.get() != "Offline":
            return
        selected_model = self.complete_upscale_model.get()
        if selected_model in self._offline_upscale_models():
            self.upscale_model.set(selected_model)

    def update_complete_model_lists(self):
        create_values = (
            self._online_generation_models()
            if self.complete_create_mode.get() == "Online"
            else list(OFFLINE_IMAGE_MODELS)
        )
        upscale_values = (
            list(ONLINE_UPSCALE_MODELS)
            if self.complete_upscale_mode.get() == "Online"
            else self._offline_upscale_models()
        )
        metadata_values = (
            self._online_metadata_models()
            if self.complete_metadata_mode.get() == "Online"
            else list(OFFLINE_METADATA_MODELS)
        )
        self._set_menu_values(self.complete_create_model_menu, self.complete_create_model, create_values)
        self._set_menu_values(self.complete_upscale_model_menu, self.complete_upscale_model, upscale_values)
        self._set_menu_values(self.complete_metadata_model_menu, self.complete_metadata_model, metadata_values)
        selected_metadata = self.complete_metadata_model.get()
        custom_metadata = (
            self.complete_metadata_mode.get() == "Online"
            and selected_metadata.endswith(" | Custom model...")
        )
        if custom_metadata:
            self.complete_metadata_custom_entry.grid(
                row=4, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=(0, 8)
            )
        else:
            self.complete_metadata_custom_entry.grid_forget()

    def update_image_generation_models(self):
        online = self.image_mode.get() == "Online"
        self.image_provider_menu.configure(state="normal" if online else "disabled")
        self.image_device_menu.configure(state="disabled" if online else "normal")
        self.image_offline_checkbox.configure(state="disabled" if online else "normal")
        if online:
            values = list(ONLINE_IMAGE_MODELS[self.image_online_provider.get()])
            # Online providers only accept their own preset names.
            self.image_model_entry.configure(values=values, state="readonly")
            if self.image_model_source.get() not in values:
                self.image_model_source.set(values[0])
        else:
            values = list(OFFLINE_IMAGE_MODELS)
            # Offline mode also accepts a typed Hugging Face model ID or a local model folder.
            self.image_model_entry.configure(values=values, state="normal")
            online_labels = {
                label for models in ONLINE_IMAGE_MODELS.values() for label in models
            }
            current = self.image_model_source.get().strip()
            if not current or current in online_labels:
                self.image_model_source.set(values[0])

    @staticmethod
    def _split_profile(value, default_provider=""):
        if " | " in value:
            return value.split(" | ", 1)
        return default_provider, value

    def _provider_key(self, provider):
        if provider in {"Google Gemini", "Google"}:
            return self.google_api_key.get()
        if provider in {"OpenAI", "OpenAI ChatGPT"}:
            return self.openai_api_key.get()
        if provider == "Stability AI":
            return self.stability_api_key.get()
        return ""

    @staticmethod
    def _image_device_from_compute(value):
        lowered = (value or "").lower()
        if "cuda" in lowered:
            return "cuda"
        if "mps" in lowered:
            return "mps"
        if lowered == "cpu":
            return "cpu"
        return "auto"
 
    def select_page(self, page_id): 
        if self.processing and page_id in ["settings", "photo_trends", "generate_images", "about"]: 
            return
        if self.generating_images and page_id != "generate_images":
            return 
 
        for btn in (
            self.btn_zveitsit,
            self.btn_metadata,
            self.btn_komplet,
            self.btn_photo_trends,
            self.btn_generate_images,
            self.btn_nastaveni,
            self.btn_about,
        ): 
            btn.configure(text_color=("gray20", "gray80")) 
            self._nav_btn_idle(btn) 
 
        self.work_frame.pack_forget() 
        self.settings_frame.pack_forget() 
        self.photo_trends_frame.pack_forget() 
        self.image_generation_frame.pack_forget()
        self.about_frame.pack_forget() 
 
        if page_id in ["1", "2", "3"]: 
            self.current_mode = page_id 
            self.queue_button.pack_forget()
            if page_id != "1":
                self.queue_button.pack(fill="x", pady=(0, 10), before=self.progress_wrapper)
            self.work_frame.pack(fill="both", expand=True) 
            self.upscale_backend_work_card.pack_forget()
            self.metadata_backend_work_card.pack_forget()
            t = TRANSLATIONS[self.language.get()]
            if page_id == "1": 
                self.complete_pipeline_card.pack_forget()
                self.row5_frame.pack(fill="x", pady=(10, 5), before=self.start_btn)
                self.upscale_settings_frame.pack(fill="both", expand=True, pady=(0, 15), before=self.row5_frame) 
                self.upscale_backend_work_card.pack(fill="x", pady=(0, 15), before=self.upscale_settings_frame)
                self.work_title.configure( 
                    text=t["mode_upscale_only"]
                ) 
                self._nav_btn_active(self.btn_zveitsit) 
                self.set_status(t["status_upscale"], ("#d5e8f7", "#1e3a5f")) 
            elif page_id == "2": 
                self.complete_pipeline_card.pack_forget()
                self.upscale_settings_frame.pack_forget() 
                self.row5_frame.pack(fill="x", pady=(10, 5), before=self.start_btn)
                self.metadata_backend_work_card.pack(fill="x", pady=(0, 15), before=self.row5_frame)
                self.work_title.configure( 
                    text=t["mode_metadata_only"]
                ) 
                self._nav_btn_active(self.btn_metadata) 
                self.set_status(t["status_metadata"], ("#e8dff5", "#2d2440")) 
            elif page_id == "3": 
                self.complete_pipeline_card.pack(fill="x", pady=(10, 5), before=self.start_btn)
                self.row5_frame.pack(fill="x", pady=(10, 5), before=self.start_btn)
                self.upscale_settings_frame.pack(fill="both", expand=True, pady=(0, 15), before=self.row5_frame) 
                self.work_title.configure( 
                    text=t["mode_complete"]
                ) 
                self._nav_btn_active(self.btn_komplet) 
                self.set_status(t["status_complete"], ("#d5f0e0", "#1e3d2f")) 
        elif page_id == "photo_trends": 
            self.photo_trends_frame.pack(fill="both", expand=True) 
            self._nav_btn_active(self.btn_photo_trends) 
            t = TRANSLATIONS[self.language.get()]
            self.set_status(t["status_trends"], ("#d5e3f7", "#1a2f4a")) 
            self.after_idle(self._resize_trends_columns) 
        elif page_id == "generate_images":
            self.image_generation_frame.pack(fill="both", expand=True)
            self._nav_btn_active(self.btn_generate_images)
            t = TRANSLATIONS[self.language.get()]
            self.set_status(t["status_generate"], ("#dff5e8", "#173d2b"))
        elif page_id == "settings": 
            self.settings_frame.pack(fill="both", expand=True) 
            self._nav_btn_active(self.btn_nastaveni) 
            t = TRANSLATIONS[self.language.get()]
            self.set_status(t["status_settings"], ("gray85", "gray25")) 
        elif page_id == "about": 
            self.about_frame.pack(fill="both", expand=True) 
            self._nav_btn_active(self.btn_about) 
            t = TRANSLATIONS[self.language.get()]
            self.set_status(t["status_about"], ("#e3f2fd", "#0d47a1")) 


    def _on_window_configure(self, event=None):
        if event is not None and event.widget is not self:
            return
        if hasattr(self, "tree"):
            self._resize_trends_columns()

    def _resize_trends_columns(self, event=None):
        if event is not None and event.widget is not self.table_container:
            return
        if not hasattr(self, "tree") or not self.table_container.winfo_exists():
            return
        total = self.table_container.winfo_width()
        if total < 80:
            return
        scrollbar_w = 18
        platform_w = max(120, min(220, int(total * 0.24)))
        phrase_w = max(200, total - platform_w - scrollbar_w)
        self.tree.column("platform", width=platform_w)
        self.tree.column("phrase", width=phrase_w)

    def browse_folder(self): 
        folder = filedialog.askdirectory() 
        if folder: 
            self.selected_folder.set(folder) 
            self.save_config() 

    def browse_generation_output(self):
        folder = filedialog.askdirectory(initialdir=self.image_output_folder.get() or str(APP_DIR))
        if folder:
            self.image_output_folder.set(folder)

    def start_image_generation(self):
        if self.generating_images or self.processing or self.review_exporting:
            return
        prompt = self.image_prompt_text.get("1.0", tk.END).strip()
        if not prompt:
            messagebox.showwarning(
                "Prompt",
                "Enter a text prompt first."
                if self.language.get() == "English"
                else "Nejprve zadejte textový prompt.",
            )
            return
        try:
            width_text, height_text = self.image_resolution.get().replace("×", "x").split("x")
            options = {
                "prompt": prompt,
                "negative_prompt": self.image_negative_text.get("1.0", tk.END).strip(),
                "mode": self.image_mode.get(),
                "provider": self.image_online_provider.get(),
                "model_source": self.image_model_source.get().strip(),
                "output_dir": self.image_output_folder.get().strip(),
                "device": self.image_device.get().lower(),
                "offline_only": self.image_offline_only.get(),
                "width": int(width_text.strip()),
                "height": int(height_text.strip()),
                "steps": int(self.image_steps.get()),
                "guidance_scale": float(self.image_guidance.get()),
                "seed": int(self.image_seed.get()),
                "count": int(self.image_count.get()),
            }
            if not options["output_dir"]:
                raise ValueError("Output folder is empty.")
            if options["mode"] == "Online" and not self._provider_key(options["provider"]):
                raise ValueError(f"Missing {options['provider']} API key in Settings.")
        except (TypeError, ValueError) as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return

        self.generating_images = True
        self.image_generate_button.configure(state="disabled", text=self.t("btn_generating_images"))
        self.image_generation_progress.set(0)
        self.image_generation_status.configure(text=self.t("btn_generating_images"))
        threading.Thread(
            target=self._image_generation_worker,
            args=(options,),
            daemon=True,
        ).start()

    def _image_generation_worker(self, options):
        try:
            def report(value, path):
                def update():
                    self.image_generation_progress.set(value)
                    self.image_generation_status.configure(text=self.t("generation_saved").format(path))
                    self._show_generated_preview(path)
                self.run_on_ui(update)

            mode = options.pop("mode")
            provider = options.pop("provider")
            if mode == "Offline":
                if self.image_generator is None:
                    self.image_generator = OfflineImageGenerator(logger=self.log)
                options["model_source"] = OFFLINE_IMAGE_MODELS.get(
                    options["model_source"], options["model_source"]
                )
                paths = self.image_generator.generate(progress=report, **options)
            else:
                model_choice = options["model_source"]
                output_dir = options["output_dir"]
                prompt = options["prompt"]
                width, height = options["width"], options["height"]
                divisor = max(1, math.gcd(width, height))
                exact_ratio = f"{width // divisor}:{height // divisor}"
                # Online providers accept only a fixed set of aspect ratios.
                aspect_ratio = nearest_aspect_ratio(width, height)
                if aspect_ratio != exact_ratio:
                    self.log(
                        f"   [i] {width}x{height} ({exact_ratio}) is not offered by the online "
                        f"providers; using the nearest ratio {aspect_ratio}."
                    )
                paths = []
                for index in range(1, options["count"] + 1):
                    image = generate_online_image(
                        provider=provider,
                        model_choice=model_choice,
                        api_key=self._provider_key(provider),
                        prompt=prompt,
                        aspect_ratio=aspect_ratio,
                    )
                    target = unique_output_path(output_dir, prompt, index)
                    image.save(target, "JPEG", quality=100, subsampling=0, dpi=(300, 300))
                    paths.append(target)
                    report(index / options["count"], target)
            if paths:
                self.log(f"[OK] Generated {len(paths)} image(s) in {Path(paths[0]).parent}")
        except Exception as exc:
            message = self.t("generation_error").format(exc)
            self.log(f"[!] {message}")
            self.run_on_ui(lambda message=message: self.image_generation_status.configure(text=message))
        finally:
            self.generating_images = False
            self.run_on_ui(
                lambda: self.image_generate_button.configure(
                    state="normal", text=self.t("btn_generate_images")
                )
            )

    def _show_generated_preview(self, path):
        try:
            with Image.open(path) as source:
                preview = source.convert("RGB")
                preview.thumbnail((720, 420), Image.Resampling.LANCZOS)
            self.generated_preview_image = ctk.CTkImage(
                light_image=preview,
                dark_image=preview,
                size=preview.size,
            )
            self.image_preview_label.configure(image=self.generated_preview_image, text="")
        except OSError:
            self.image_preview_label.configure(image=None, text=str(path))

    def _process_ui_queue(self): 
        while True: 
            try: 
                fn = self.ui_queue.get_nowait() 
            except Empty: 
                break 
            try: 
                fn() 
            except Exception:
                traceback.print_exc()  # visible in the console, never silent
        self.after(50, self._process_ui_queue) 
 
    def run_on_ui(self, fn): 
        if threading.current_thread() is threading.main_thread(): 
            fn() 
        else: 
            self.ui_queue.put(fn) 

    def set_progress(self, value): 
        def _update(): 
            self.progress_bar.set(value) 
            self.progress_label.configure(text=f"{int(value * 100)}%") 
        self.run_on_ui(_update) 

    def set_photo_progress(self, value): 
        def _update():
            self.photo_progress.set(value)
            self.photo_progress_label.configure(text=f"{int(value * 100)}%")
        self.run_on_ui(_update) 

    def set_status(self, text, color=None): 
        def _update(): 
            self.status_badge.configure(text=text) 
            if color: 
                self.status_badge.configure(fg_color=color) 
        self.run_on_ui(_update) 

    def _on_log_mousewheel(self, event): 
        if event.num == 4 or event.delta > 0: 
            self.log_text.yview_scroll(-1, "units") 
        else: 
            self.log_text.yview_scroll(1, "units") 
        return "break" 

    def _nav_btn_idle(self, btn): 
        font_size = 14
        btn.configure( 
            fg_color="transparent", 
            font=ctk.CTkFont(family="Segoe UI", size=font_size, weight="normal"), 
        ) 

    def _nav_btn_active(self, btn):
        font_size = 14
        btn.configure(
            fg_color=(ACCENT_COLOR, ACCENT_HOVER),
            text_color="white",
            font=ctk.CTkFont(family="Segoe UI", size=font_size, weight="bold"),
        )

    def clear_log(self):
        self.log_text.delete("1.0", tk.END)

    def log(self, message): 
        def _write(): 
            self.log_text.insert(tk.END, f"{message}\n") 
            self.log_text.see(tk.END) 
        self.run_on_ui(_write) 
 
 
    def log_from_stdout(self, message): 
        cleaned = message.strip() 
        if cleaned: 
            if "Tile" in cleaned: 
                try: 
                    match = re.search(r"Tile\s+(\d+)/(\d+)", cleaned) 
                    if match: 
                        current_tile = int(match.group(1)) 
                        total_tiles = int(match.group(2)) 
                        total_f = getattr(self, "total_files", 1)
                        if total_f < 1:
                            total_f = 1
                        intra_progress = (current_tile / total_tiles) * (0.4 / total_f) 
                        self.set_progress(self.current_base_progress + intra_progress) 
                except (ValueError, ZeroDivisionError): 
                    pass 
 
            if self.processing and not getattr(self, "running_trends", False): 
                self.log(f"   {cleaned}") 

    def t(self, key):
        lang = getattr(self, "_language_cache", "English")
        return TRANSLATIONS.get(lang, TRANSLATIONS["English"]).get(key, key)

    def on_language_change(self, *args):
        self._language_cache = self.language.get()
        self.save_config()
        self.update_ui_language()

    def update_ui_language(self):
        lang = self.language.get()
        t = TRANSLATIONS[lang]

        # 1. Window title
        self.title(t["window_title"])

        # 2. Sidebar elements
        if hasattr(self, "logo_label") and self.logo_label:
            pass # Logo image remains same
        elif hasattr(self, "logo_text_label") and self.logo_text_label:
            self.logo_text_label.configure(text=t["sidebar_title"])
        
        if hasattr(self, "logo_subtitle") and self.logo_subtitle:
            self.logo_subtitle.configure(text=t["sidebar_subtitle"])
            
        self.btn_zveitsit.configure(text=t["menu_upscale"])
        self.btn_metadata.configure(text=t["menu_metadata"])
        self.btn_komplet.configure(text=t["menu_complete"])
        self.btn_photo_trends.configure(text=t["menu_trends"])
        self.btn_generate_images.configure(text=t["menu_generate"])
        self.btn_nastaveni.configure(text=t["menu_settings"])
        self.btn_about.configure(text=t["menu_about"])
        self.version_label.configure(text=f"v{APP_VERSION} ({'EN' if lang == 'English' else 'CZ'})")

        # 3. Work View (Zvětšení & Metadata)
        if self.current_mode == "1":
            self.work_title.configure(text=t["mode_upscale_only"])
            self.set_status(t["status_upscale"], ("#d5e8f7", "#1e3a5f"))
        elif self.current_mode == "2":
            self.work_title.configure(text=t["mode_metadata_only"])
            self.set_status(t["status_metadata"], ("#e8dff5", "#2d2440"))
        elif self.current_mode == "3":
            self.work_title.configure(text=t["mode_complete"])
            self.set_status(t["status_complete"], ("#d5f0e0", "#1e3d2f"))

        self.status_badge.configure(text=t["status_ready"])
        self.f_card.update_title_and_subtitle(t["card_data_source_title"], t["card_data_source_sub"])
        self.f_entry.configure(placeholder_text=t["placeholder_select_folder"])
        self.f_btn.configure(text=t["btn_browse"])

        self.upscale_settings_frame.update_title_and_subtitle(t["card_upscale_settings_title"], t["card_upscale_settings_sub"])
        self.upscale_backend_work_card.update_title_and_subtitle(
            t["card_direct_backend_title"], t["card_upscale_backend_sub"]
        )
        self.metadata_backend_work_card.update_title_and_subtitle(
            t["card_direct_backend_title"], t["card_metadata_backend_sub"]
        )
        self.work_upscale_mode_label.configure(text=t["lbl_processing_mode"])
        self.work_online_upscale_label.configure(text=t["lbl_online_model"])
        self.work_metadata_mode_label.configure(text=t["lbl_processing_mode"])
        self.work_offline_metadata_label.configure(text=t["lbl_offline_metadata_model"])
        self.work_metadata_provider_label.configure(text=t["lbl_platform"])
        self.work_metadata_model_label.configure(text=t["lbl_model"])
        self.work_custom_model_label.configure(text=t["lbl_custom_model"])
        self.work_custom_model_entry.configure(placeholder_text=t["placeholder_custom_model"])
        self.complete_pipeline_card.update_title_and_subtitle(t["card_complete_pipeline"])
        self.complete_create_check.configure(text=t["complete_create"])
        self.complete_upscale_check.configure(text=t["complete_upscale"])
        self.complete_metadata_check.configure(text=t["complete_metadata"])
        self.complete_prompt_entry.configure(placeholder_text=t["complete_prompt"])
        self.complete_metadata_custom_entry.configure(placeholder_text=t["placeholder_custom_model"])
        self.lbl_engine.configure(text=t["lbl_compute_engine"])
        
        # Engine dropdown value mapping
        curr_engine = self.compute_engine.get()
        eng_val = "Auto"
        if curr_engine in ["Auto", "Automaticky"]:
            eng_val = "Auto"
        elif curr_engine == "CUDA (Nvidia GPU)":
            eng_val = "CUDA (Nvidia GPU)"
        elif curr_engine == "CPU":
            eng_val = "CPU"
        elif curr_engine == "MPS (Apple)":
            eng_val = "MPS (Apple)"
        elif curr_engine == "NPU / AMD (DirectML)":
            eng_val = "NPU / AMD (DirectML)"
        
        self.dropdown_engine.configure(values=t["opt_compute_engine"])
        self.compute_engine.set(ENGINE_MAP[lang][eng_val])

        self.lbl_umodel.configure(text=t["lbl_upscale_model"])
        self.lbl_multiplier.configure(text=t["lbl_upscale_multiplier"])
        self.entry_multiplier.configure(placeholder_text=t["placeholder_multiplier"])
        
        self.lbl_tile.configure(text=t["lbl_tile_size"])
        curr_tile = self.tile_size.get()
        tile_key = "256"
        if "128" in curr_tile:
            tile_key = "128"
        elif "512" in curr_tile:
            tile_key = "512"
        self.dropdown_tile.configure(values=t["opt_tile_size"])
        self.tile_size.set(TILE_MAP[lang][tile_key])

        self.lbl_face.configure(text=t["lbl_face_fix"])
        self.checkbox_limit_size.configure(text=t["lbl_limit_file_size"])
        
        if self.processing:
            self.start_btn.configure(text=t["btn_working"])
        else:
            self.start_btn.configure(text=t["btn_start_action"])
        if hasattr(self, "stop_btn"):
            self.stop_btn.configure(
                text=t["btn_stopping"] if self.processing and self.stop_event.is_set() else t["btn_stop"]
            )
        if hasattr(self, "queue_button"):
            self.queue_button.configure(text=t["btn_queue"])

        self.log_card.update_title_and_subtitle(t["card_activity_log_title"], t["card_activity_log_sub"])
        
        if hasattr(self, "clear_log_btn") and self.clear_log_btn:
            self.clear_log_btn.configure(text=t["btn_clear_log"])

        # 4. Settings View
        self.sett_title.configure(text=t["settings_title"])
        self.settings_card.update_title_and_subtitle(t["card_provider_settings_title"])
        self.lbl_platform.configure(text=t["lbl_platform"])
        self.lbl_key.configure(text=t["lbl_api_key"])
        self.entry_key.configure(placeholder_text=t["placeholder_api_key"])

        self.model_card.update_title_and_subtitle(t["card_model_config_title"])
        self.lbl_model.configure(text=t["lbl_model"])
        self.lbl_custom_model.configure(text=t["lbl_custom_model"])
        self.entry_custom_model.configure(placeholder_text=t["placeholder_custom_model"])
        self.backend_card.update_title_and_subtitle(t["card_backend_title"])
        self.lbl_metadata_mode.configure(text=t["lbl_metadata_mode"])
        self.lbl_offline_metadata_model.configure(text=t["lbl_offline_metadata_model"])
        self.lbl_stability_key.configure(text=t["lbl_stability_key"])
        self.lbl_upscale_mode.configure(text=t["lbl_upscale_mode"])
        
        if hasattr(self, "lang_card") and self.lang_card:
            self.lang_card.update_title_and_subtitle(t["card_app_settings_title"])
        if hasattr(self, "lbl_language") and self.lbl_language:
            self.lbl_language.configure(text=t["lbl_language"])

        self.update_model_dropdown_list()

        # 5. Market Trends View
        self.p_trends_title.configure(text=t["trends_title"])
        self.trends_controls_card.update_title_and_subtitle(t["card_scanner_controls_title"])
        
        if self.running_trends:
            self.photo_start_btn.configure(text=t["btn_working"])
        else:
            self.photo_start_btn.configure(text=t["btn_scan_market"])

        self.photo_export_btn.configure(text=t["btn_export_trends"])
        self.trends_data_card.update_title_and_subtitle(t["card_trends_data_title"])
        
        self.tree.heading("platform", text=t["tree_col_platform"])
        self.tree.heading("phrase", text=t["tree_col_phrase"])
        self.trends_empty_hint.configure(text=t["trends_empty_hint"])

        # 6. Offline text-to-image view
        self.image_generation_title.configure(text=t["generate_title"])
        self.image_model_card.update_title_and_subtitle(t["generate_model_card"])
        self.image_prompt_card.update_title_and_subtitle(t["generate_prompt_card"])
        self.image_options_card.update_title_and_subtitle(t["generate_options_card"])
        self.image_output_card.update_title_and_subtitle(t["generate_output_card"])
        self.lbl_generation_device.configure(text=t["lbl_generation_device"])
        self.lbl_generation_model.configure(text=t["lbl_generation_model"])
        self.lbl_generation_output.configure(text=t["lbl_generation_output"])
        self.lbl_generation_prompt.configure(text=t["lbl_prompt"])
        self.lbl_generation_negative.configure(text=t["lbl_negative_prompt"])
        self.lbl_generation_resolution.configure(text=t["lbl_resolution"])
        self.lbl_generation_steps.configure(text=t["lbl_steps"])
        self.lbl_generation_guidance.configure(text=t["lbl_guidance"])
        self.lbl_generation_seed.configure(text=t["lbl_seed"])
        self.lbl_generation_count.configure(text=t["lbl_count"])
        self.image_offline_checkbox.configure(text=t["offline_only"])
        self.image_output_button.configure(text=t["btn_browse"])
        self.image_generate_button.configure(
            text=t["btn_generating_images"] if self.generating_images else t["btn_generate_images"]
        )
        if not self.generating_images:
            self.image_generation_status.configure(text=t["generation_ready"])
        self.image_generation_hint.configure(text=t["generation_first_download"])

        # 7. Help & About View
        self.about_title.configure(text=t["about_title"])
        self.card_models.update_title_and_subtitle(t["card_models_title"], t["card_models_sub"])
        self.lbl_models_desc.configure(text=t["about_models_desc"])

        self.card_settings.update_title_and_subtitle(t["card_settings_title"], t["card_settings_sub"])
        self.lbl_settings_desc.configure(text=t["about_settings_desc"])

        self.card_formats.update_title_and_subtitle(t["card_formats_title"], t["card_formats_sub"])
        self.lbl_formats_desc.configure(text=t["about_formats_desc"])

        self.card_app.update_title_and_subtitle(t["card_app_title"], t["card_app_sub"])
        
        self.lbl_app_info.configure(text=(
            f"{t['about_app_name']}: MicrostockForge – {'Automation Engine' if lang == 'English' else 'Automatizační nástroj'}\n"
            f"{t['about_app_version']}: {APP_VERSION}\n"
            f"{t['about_app_author']}: {APP_AUTHOR}\n"
            f"{t['about_app_face']}: GFPGAN v1.4 (Clean Arch)\n"
            f"{t['about_app_meta']}: pyexiv2 (EXIF, IPTC, XMP standard)\n"
            f"{t['about_app_env']}: Python {sys.version.split()[0]} | CTk {ctk.__version__}"
        ))

    def _set_aside_broken_config(self, error):
        """Keep a copy of an unreadable settings file before it can be overwritten."""
        backup = CONFIG_FILE.with_name(CONFIG_FILE.name + ".broken")
        try:
            shutil.copy2(CONFIG_FILE, backup)
            print(
                f"[!] {CONFIG_FILE.name} could not be read ({error}). "
                f"A copy was saved as {backup.name}; default settings are used.",
                file=sys.stderr,
            )
        except OSError as ex:
            print(f"[!] {CONFIG_FILE.name} could not be read ({error}) and could not be copied: {ex}", file=sys.stderr)

    def load_config(self):
        if not CONFIG_FILE.exists():
            return
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("the top level of the file is not a JSON object")
        except (OSError, ValueError) as ex:  # JSONDecodeError and UnicodeDecodeError are ValueErrors
            self._set_aside_broken_config(ex)
            return

        def apply(key, variable, default, *, allowed=None):
            """Load one setting; a bad value falls back to the default, never to a crash."""
            value = data.get(key, default)
            if value is None or isinstance(value, (dict, list)):
                value = default
            if allowed is not None and (not isinstance(value, str) or value not in allowed):
                value = default
            try:
                variable.set(value)
                variable.get()  # a value of the wrong type only fails when it is read back
            except (tk.TclError, ValueError, TypeError) as ex:
                print(f"[!] Ignoring invalid setting '{key}' in {CONFIG_FILE.name}: {ex}", file=sys.stderr)
                try:
                    variable.set(default)
                except (tk.TclError, ValueError, TypeError):
                    pass

        # While loading, the variable traces must not rewrite the file with a
        # half-loaded mix of saved values and defaults.
        self._loading_config = True
        try:
            apply("language", self.language, "English", allowed=TRANSLATIONS)
            apply("ai_provider", self.ai_provider, "Google Gemini")
            provider_is_gemini = self.ai_provider.get() == "Google Gemini"
            legacy_key = data.get("api_key", "")
            if not isinstance(legacy_key, str):
                legacy_key = ""
            self.api_key.set(legacy_key)
            apply("google_api_key", self.google_api_key, legacy_key if provider_is_gemini else "")
            apply("openai_api_key", self.openai_api_key, "" if provider_is_gemini else legacy_key)
            apply("stability_api_key", self.stability_api_key, "")
            apply("model_name", self.model_name, DEFAULT_ONLINE_METADATA_MODEL)
            apply("custom_model_name", self.custom_model_name, "")
            folder_candidate = data.get("selected_folder", "")
            if isinstance(folder_candidate, str) and folder_candidate and os.path.isdir(folder_candidate):
                self.selected_folder.set(folder_candidate)
            else:
                self.selected_folder.set("")
            apply("compute_engine", self.compute_engine, "Auto")
            apply("upscale_model", self.upscale_model, "RealESRGAN_x4plus")
            apply("upscale_multiplier", self.upscale_multiplier, "2x")
            apply("tile_size", self.tile_size, "Medium Memory (Tile 256)")
            apply("face_fix_weight", self.face_fix_weight, 0.97)
            apply("limit_file_size", self.limit_file_size, True)
            apply("metadata_mode", self.metadata_mode, "Online")
            apply("offline_metadata_model", self.offline_metadata_model, next(iter(OFFLINE_METADATA_MODELS)))
            apply("upscale_mode", self.upscale_mode, "Offline")
            apply("online_upscale_model", self.online_upscale_model, next(iter(ONLINE_UPSCALE_MODELS)))
            apply("image_model_source", self.image_model_source, DEFAULT_MODEL)
            apply("image_device", self.image_device, "Auto")
            output_folder = data.get("image_output_folder")
            self.image_output_folder.set(
                output_folder if isinstance(output_folder, str) and output_folder else str(APP_DIR / "generated")
            )
            apply("image_offline_only", self.image_offline_only, False)
            apply("image_resolution", self.image_resolution, "1024 × 1024")
            apply("image_steps", self.image_steps, "25")
            apply("image_guidance", self.image_guidance, "7.0")
            apply("image_seed", self.image_seed, "-1")
            apply("image_count", self.image_count, "1")
            apply("image_mode", self.image_mode, "Offline")
            apply("image_online_provider", self.image_online_provider, "Stability AI")
            apply("complete_create_enabled", self.complete_create_enabled, False)
            apply("complete_create_mode", self.complete_create_mode, "Offline")
            apply("complete_create_model", self.complete_create_model, next(iter(OFFLINE_IMAGE_MODELS)))
            apply("complete_create_prompt", self.complete_create_prompt, "")
            apply("complete_upscale_enabled", self.complete_upscale_enabled, True)
            apply("complete_upscale_mode", self.complete_upscale_mode, "Offline")
            apply("complete_upscale_model", self.complete_upscale_model, "RealESRGAN_x4plus")
            apply("complete_metadata_enabled", self.complete_metadata_enabled, True)
            apply("complete_metadata_mode", self.complete_metadata_mode, "Online")
            apply("complete_metadata_model", self.complete_metadata_model, DEFAULT_ONLINE_METADATA_PROFILE)
        finally:
            self._loading_config = False

    def _config_snapshot(self):
        return {
            "language": self.language.get(),
            "ai_provider": self.ai_provider.get(),
            "api_key": self.api_key.get(),
            "google_api_key": self.google_api_key.get(),
            "openai_api_key": self.openai_api_key.get(),
            "stability_api_key": self.stability_api_key.get(),
            "model_name": self.model_name.get(),
            "custom_model_name": self.custom_model_name.get(),
            "selected_folder": self.selected_folder.get(),
            "compute_engine": self.compute_engine.get(),
            "upscale_model": self.upscale_model.get(),
            "upscale_multiplier": self.upscale_multiplier.get(),
            "tile_size": self.tile_size.get(),
            "face_fix_weight": self.face_fix_weight.get(),
            "limit_file_size": self.limit_file_size.get(),
            "metadata_mode": self.metadata_mode.get(),
            "offline_metadata_model": self.offline_metadata_model.get(),
            "upscale_mode": self.upscale_mode.get(),
            "online_upscale_model": self.online_upscale_model.get(),
            "image_model_source": self.image_model_source.get(),
            "image_device": self.image_device.get(),
            "image_output_folder": self.image_output_folder.get(),
            "image_offline_only": self.image_offline_only.get(),
            "image_resolution": self.image_resolution.get(),
            "image_steps": self.image_steps.get(),
            "image_guidance": self.image_guidance.get(),
            "image_seed": self.image_seed.get(),
            "image_count": self.image_count.get(),
            "image_mode": self.image_mode.get(),
            "image_online_provider": self.image_online_provider.get(),
            "complete_create_enabled": self.complete_create_enabled.get(),
            "complete_create_mode": self.complete_create_mode.get(),
            "complete_create_model": self.complete_create_model.get(),
            "complete_create_prompt": self.complete_create_prompt.get(),
            "complete_upscale_enabled": self.complete_upscale_enabled.get(),
            "complete_upscale_mode": self.complete_upscale_mode.get(),
            "complete_upscale_model": self.complete_upscale_model.get(),
            "complete_metadata_enabled": self.complete_metadata_enabled.get(),
            "complete_metadata_mode": self.complete_metadata_mode.get(),
            "complete_metadata_model": self.complete_metadata_model.get(),
        }

    def save_config(self, *args):
        if self._loading_config:
            return
        try:
            data = self._config_snapshot()
        except (tk.TclError, ValueError):
            return  # a field holds half-typed text; keep the last good file as it is
        try:
            write_json_atomic(CONFIG_FILE, data)
        except OSError:
            pass

    def collect_image_files(self, folder):
        try:
            return sorted(
                p for p in Path(folder).iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
        except OSError as ex:
            self.log(f"[!] Cannot read folder: {ex}")
            return [] 
 
    def open_queue_window(self):
        if self.processing or self.generating_images or self.review_exporting:
            if self.batch_queue is not None:
                if self.queue_window is None or not self.queue_window.winfo_exists():
                    self.queue_window = QueueWindow(self)
                self.queue_window.show()
            return
        folder = Path(self.selected_folder.get()) if self.selected_folder.get() else None
        if folder is None or not folder.is_dir():
            self.log(f"[!] {self.t('msg_error_folder')}")
            return
        if self.queue_window is not None and self.queue_window.winfo_exists():
            if not self.queue_window.discard():
                return
        try:
            options = self.processing_options()
            options["mode"] = "3" if self.current_mode == "3" else "2"
            self.batch_queue = BatchQueue.open_gallery(folder, options, self.collect_image_files(folder),
                                                       current=self.batch_queue)
        except Exception as exc:
            messagebox.showerror("Metadata", str(exc))
            return
        if self.queue_window is None or not self.queue_window.winfo_exists():
            self.queue_window = QueueWindow(self)
        else:
            self.queue_window.reset_view()
        self.queue_window.show()

    def _previous_batch(self, folder):
        """The batch whose hand-written metadata a new batch of ``folder`` should keep."""
        try:
            folder = Path(folder).resolve()
            job = self.batch_queue
            saved = job.path if job is not None and Path(job.data["folder"]).resolve() == folder else BatchQueue.latest(folder)
            if saved:
                previous = BatchQueue.load(saved)
                previous.add_files(self.collect_image_files(folder))
                previous.sync_folder_metadata()
                return previous
        except Exception as exc:
            self.log(f"[!] Cannot read the previous batch: {exc}")
            return None

    def processing_options(self):
        return {
            "mode": self.current_mode,
            "folder": self.selected_folder.get(),
            "language": self.language.get(),
            "provider": self.ai_provider.get(),
            "model": self.model_name.get(),
            "custom_model": self.custom_model_name.get().strip(),
            # The Czech UI stores "Automaticky"; the worker must see the English label.
            "compute_engine": canonical_compute_engine(self.compute_engine.get()),
            "upscale_model": self.upscale_model.get(),
            "upscale_multiplier": self.upscale_multiplier.get(),
            "tile_size": self.tile_size.get(),
            "face_fix_weight": self.face_fix_weight.get(),
            "limit_file_size": self.limit_file_size.get(),
            "metadata_mode": self.metadata_mode.get(),
            "offline_metadata_model": self.offline_metadata_model.get(),
            "upscale_mode": self.upscale_mode.get(),
            "online_upscale_model": self.online_upscale_model.get(),
            "complete_create_enabled": self.complete_create_enabled.get(),
            "complete_create_mode": self.complete_create_mode.get(),
            "complete_create_model": self.complete_create_model.get(),
            "complete_create_prompt": self.complete_create_prompt.get().strip(),
            "complete_upscale_enabled": self.complete_upscale_enabled.get(),
            "complete_upscale_mode": self.complete_upscale_mode.get(),
            "complete_upscale_model": self.complete_upscale_model.get(),
            "complete_metadata_enabled": self.complete_metadata_enabled.get(),
            "complete_metadata_mode": self.complete_metadata_mode.get(),
            "complete_metadata_model": self.complete_metadata_model.get(),
            "google_api_key": self.google_api_key.get(),
            "openai_api_key": self.openai_api_key.get(),
            "stability_api_key": self.stability_api_key.get(),
        }

    def start_processing_thread(self, options=None):
        if self.processing or self.generating_images or self.review_exporting:
            return
        if options is None:
            if not self.selected_folder.get() or not os.path.exists(
                self.selected_folder.get()
            ):
                self.log(f"[!] {self.t('msg_error_folder')}")
                return
            if self.queue_window is not None and self.queue_window.winfo_exists() and self.queue_window.dirty:
                messagebox.showerror("Metadata", "Apply editor changes before starting. / Před spuštěním použijte změny v editoru.")
                return
            options = self.processing_options()
        required = []
        if options["mode"] == "2" and options["metadata_mode"] == "Online":
            required.append(options["provider"])
        if options["mode"] == "1" and options["upscale_mode"] == "Online":
            required.append("Stability AI")
        if options["mode"] == "3":
            if not any((options["complete_create_enabled"], options["complete_upscale_enabled"], options["complete_metadata_enabled"])):
                self.log("[!] Enable at least one Complete Process stage.")
                return
            if options["complete_create_enabled"]:
                if not options["complete_create_prompt"]:
                    self.log("[!] Complete Process image creation needs a text prompt.")
                    return
                if options["complete_create_mode"] == "Online":
                    required.append(self._split_profile(options["complete_create_model"])[0])
            if options["complete_upscale_enabled"] and options["complete_upscale_mode"] == "Online":
                required.append("Stability AI")
            if options["complete_metadata_enabled"] and options["complete_metadata_mode"] == "Online":
                if options["complete_metadata_model"].endswith(" | Custom model...") and not options["custom_model"]:
                    self.log(f"[!] {self.t('msg_error_custom_model')}")
                    return
                required.append(self._split_profile(options["complete_metadata_model"], options["provider"])[0])
        missing = [provider for provider in dict.fromkeys(required) if not self._provider_key(provider)]
        if missing:
            self.log(f"[!] Missing API key(s) in Settings: {', '.join(missing)}")
            return

        try:
            if options.get("_batch_path"):
                job = BatchQueue.load(options["_batch_path"])
                if job.data.get("creation") == "running":
                    raise ValueError("Image creation was interrupted. Check the source folder before starting a new batch. / Tvorba obrázku byla přerušena. Před novou dávkou zkontrolujte zdrojovou složku.")
            else:
                files = self.collect_image_files(options["folder"])
                creates_image = options["mode"] == "3" and options["complete_create_enabled"]
                if not files and not creates_image:
                    self.log(f"[!] {self.t('msg_no_images')}")
                    return
                job = None
                if options["mode"] != "1":
                    job = BatchQueue.create(options["folder"], options, files,
                                            inherit=self._previous_batch(options["folder"]))
                    options["_batch_path"] = str(job.path)
            if job is not None:
                self.batch_queue = job
        except Exception as exc:
            messagebox.showerror("Batch / Dávka", str(exc))
            return

        self.processing = True
        self.stop_event.clear()
        self.set_status(self.t("status_processing"), ("#fdebd0", "#4a3b1e"))
        self.run_on_ui(lambda: self.start_btn.configure(
            state="disabled", text=self.t("btn_working"), fg_color="gray"
        ))
        self.run_on_ui(lambda: self.stop_btn.configure(state="normal", text=self.t("btn_stop")))
        threading.Thread(target=self.process_worker, args=(options,), daemon=True).start()

    def _load_upscale_engines(self, options, upscale_model_choice):
        selected_engine = options["compute_engine"]
        target_device = "cpu"
        use_half = False

        if selected_engine == "Auto":
            if torch.cuda.is_available():
                target_device = "cuda"
                use_half = True
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                target_device = "mps"
                use_half = False
            else:
                target_device = "cpu"
        elif selected_engine == "CUDA (Nvidia GPU)":
            target_device = "cuda"
            use_half = True
        elif selected_engine == "MPS (Apple)":
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                target_device = "mps"
                use_half = False
            else:
                self.log("[!] MPS (Apple Silicon) is not available on this system. Falling back to Auto...")
                if torch.cuda.is_available():
                    target_device = "cuda"
                    use_half = True
                else:
                    target_device = "cpu"
                    use_half = False
        elif selected_engine == "CPU":
            target_device = "cpu"
            use_half = False
        elif selected_engine == "NPU / AMD (DirectML)":
            try:
                import torch_directml
                target_device = torch_directml.device()
                use_half = False
            except ImportError:
                self.log("[!] torch-directml module is not installed. For NPU support, enter in terminal: pip install torch-directml")
                self.log("[!] Falling back to CPU...")
                target_device = "cpu"
                use_half = False

        self.log(f">> Starting AI engines on unit: {target_device}...")
        try:
            selected_model = upscale_model_choice
            current_scale = 4

            if selected_model == "RealESRGAN_x2plus":
                current_scale = 2
                model_architecture = RRDBNet(
                    num_in_ch=3,
                    num_out_ch=3,
                    num_feat=64,
                    num_block=23,
                    num_grow_ch=32,
                    scale=2,
                )
                upscale_model_path = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
            elif selected_model == "RealESRNet_x4plus":
                current_scale = 4
                model_architecture = RRDBNet(
                    num_in_ch=3,
                    num_out_ch=3,
                    num_feat=64,
                    num_block=23,
                    num_grow_ch=32,
                    scale=4,
                )
                upscale_model_path = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth"
            elif selected_model in ["realesr-general-x4v3", "realesr-general-wdn-x4v3"]:
                current_scale = 4
                model_architecture = SRVGGNetCompact(
                    num_in_ch=3,
                    num_out_ch=3,
                    num_feat=64,
                    num_conv=32,
                    upscale=4,
                    act_type='prelu'
                )
                if selected_model == "realesr-general-wdn-x4v3":
                    upscale_model_path = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth"
                else:
                    upscale_model_path = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
            elif selected_model == "RealESRGAN_x4plus_anime_6B":
                current_scale = 4
                model_architecture = RRDBNet(
                    num_in_ch=3,
                    num_out_ch=3,
                    num_feat=64,
                    num_block=6,
                    num_grow_ch=32,
                    scale=4
                )
                upscale_model_path = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
            else: # Default: RealESRGAN_x4plus
                current_scale = 4
                model_architecture = RRDBNet(
                    num_in_ch=3,
                    num_out_ch=3,
                    num_feat=64,
                    num_block=23,
                    num_grow_ch=32,
                    scale=4,
                )
                upscale_model_path = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"

            selected_tile = options["tile_size"]
            if "128" in selected_tile:
                tile_val = 128
            elif "512" in selected_tile:
                tile_val = 512
            else:
                tile_val = 256

            upsampler = RealESRGANer(
                scale=current_scale,
                model_path=upscale_model_path,
                model=model_architecture,
                tile=tile_val,
                tile_pad=10,
                pre_pad=0,
                half=use_half,
                device=target_device,
            )
            if self.stop_event.is_set():
                return upsampler, None
            # Strength 0 means "no face restoration": skip loading GFPGAN entirely.
            face_enhancer = None if options["face_fix_weight"] <= 0 else GFPGANer(
                model_path="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
                upscale=1,
                arch="clean",
                channel_multiplier=2,
                device=target_device,
            )
            self.log(self.t("log_engines_ready").format(target_device))
        except Exception as ex:
            self.log(self.t("log_engines_failed").format(target_device, ex))
            raise

        return upsampler, face_enhancer

    def _release_models(self):
        if self.image_generator is not None:
            self.image_generator.release()
        if self.offline_metadata_generator is not None:
            self.offline_metadata_generator.release()
        release_accelerator_memory()

    def process_worker(self, options):
        # Cleanup must run on success, STOP, model-load failure and unexpected errors.
        success = False
        try:
            self._release_models()
            if not self.stop_event.is_set():
                success = self._process_worker(options)
        except Exception as exc:
            self.log(f"[!] Processing failed: {exc}")
        finally:
            try:
                self._release_models()
            finally:
                self.reset_ui(success=bool(success))

    def _process_worker(self, options):
        batch = BatchQueue.load(options["_batch_path"]) if options.get("_batch_path") else None
        if batch is not None:
            self.batch_queue = batch
        mode = options["mode"]
        folder = options["folder"]
        language = options["language"]
        provider = options["provider"]
        use_create = mode == "3" and options["complete_create_enabled"]
        use_upscale = mode == "1" or (mode == "3" and options["complete_upscale_enabled"])
        use_metadata = mode == "2" or (mode == "3" and options["complete_metadata_enabled"])
        upscale_mode = options["upscale_mode"] if mode == "1" else options["complete_upscale_mode"]
        upscale_model_choice = options["upscale_model"] if mode == "1" and upscale_mode == "Offline" else (
            options["online_upscale_model"] if mode == "1" else options["complete_upscale_model"]
        )
        metadata_mode = options["metadata_mode"] if mode == "2" else options["complete_metadata_mode"]

        final_model = options["model"]
        if use_metadata and metadata_mode == "Online" and mode == "2" and final_model in ["Custom model...", "Vlastní model..."]: 
            final_model = options["custom_model"]
            if not final_model: 
                self.log(f"[!] {self.t('msg_error_custom_model')}") 
                return 
 
        if use_metadata:
            if metadata_mode == "Offline":
                provider = "Offline"
                final_model = options["offline_metadata_model"] if mode == "2" else options["complete_metadata_model"]
            elif mode == "3":
                provider, final_model = self._split_profile(options["complete_metadata_model"], provider)
                if final_model in ["Custom model...", "Vlastní model..."]:
                    final_model = options["custom_model"]
            api_key = {
                "Google Gemini": options["google_api_key"],
                "OpenAI": options["openai_api_key"],
                "OpenAI ChatGPT": options["openai_api_key"],
            }.get(provider, "")
            self.log(
                f">> {'Metadata profile' if language == 'English' else 'Profil metadat'}: "
                f"[{metadata_mode} / {provider}] -> [{final_model}]"
            )
 
        try: 
            multiplier_val = float(options["upscale_multiplier"].replace("x", "")) 
        except ValueError: 
            multiplier_val = 2.0 

        if use_create and (batch is None or batch.data["creation"] != "done"):
            creation_finished = False
            try:
                if batch is not None:
                    batch.data["creation"] = "running"
                    batch.save()
                prompt = options["complete_create_prompt"]
                create_mode = options["complete_create_mode"]
                create_model = options["complete_create_model"]
                self.log(f">> Creating source image ({create_mode}): {create_model}")
                if create_mode == "Offline":
                    if self.image_generator is None:
                        self.image_generator = OfflineImageGenerator(logger=self.log)
                    create_source = OFFLINE_IMAGE_MODELS.get(create_model, create_model)
                    create_width, create_height = recommended_dimensions(create_source)
                    self.image_generator.generate(
                        prompt=prompt,
                        model_source=create_source,
                        output_dir=folder,
                        device=self._image_device_from_compute(options["compute_engine"]),
                        width=create_width,
                        height=create_height,
                        steps=25,
                        guidance_scale=7.0,
                        count=1,
                    )
                else:
                    create_provider, create_label = self._split_profile(create_model)
                    image = generate_online_image(
                        provider=create_provider,
                        model_choice=create_label,
                        api_key={
                            "Google Gemini": options["google_api_key"],
                            "OpenAI": options["openai_api_key"],
                            "Stability AI": options["stability_api_key"],
                        }.get(create_provider, ""),
                        prompt=prompt,
                    )
                    target = unique_output_path(folder, prompt)
                    image.save(target, "JPEG", quality=100, subsampling=0, dpi=(300, 300))
                    self.log(f"   [OK] Created: {target}")
                creation_finished = True
                if batch is not None:
                    batch.add_files(self.collect_image_files(folder))
                    batch.data["creation"] = "done"
                    batch.save()
            except Exception as exc:
                self.log(f"[!] Image creation failed: {exc}")
                if batch is not None:
                    # Registration/checkpoint failures must not regenerate a saved image.
                    # The recovery UI can adopt existing images from a running batch.
                    batch.data["creation"] = "running" if creation_finished else "pending"
                    batch.save()
                return
            finally:
                if self.image_generator is not None:
                    self.image_generator.release()
 
        if self.stop_event.is_set():
            self.log(self.t("log_stopped").format(0))
            return

        if batch is not None:
            states = batch.states(options.get("_selected"), require_upscale=use_upscale)
            for state in states:
                if (use_upscale and not options.get("_regenerate") and state.get("metadata")
                        and state["output"] is None and not state.get("_restore") and not state.get("blocked")):
                    batch.update(state, done=False, status="pending")
            if options.get("_regenerate"):
                # Only this run treats the rows as unfinished. On disk they stay finished
                # with their current metadata until new metadata really arrives, so a
                # STOP or an API failure cannot drop them from the export.
                for state in states:
                    if state["done"] and not state.get("blocked"):
                        state["_restore"] = state.get("status") or "review"
                        state["done"] = False
            files = [state["source"] for state in states]
        else:
            files = self.collect_image_files(folder)
            states = [{"source": path, "output": None, "done": False} for path in files]
        total_files = len(files) 
        self.total_files = total_files * (2 if use_metadata else 1)
        if total_files == 0: 
            self.log("[!] " + ("No supported image files found in the selected folder." if language == "English" else "Ve vybrané složce nebyly nalezeny žádné podporované soubory obrázků.")) 
            return 
 
        self.log(self.t("log_found_images").format(total_files)) 

        # Every file keeps its own state so a retry never repeats finished work:
        # if the upscaled JPG was already saved, only the metadata step runs again.
        metadata_records = []

        def idle_status(state):
            return state.get("_restore") or ("prepared" if state.get("output") else "pending")

        def mark_failed(state, error):
            # A row that is being regenerated keeps its previous result and only
            # reports why the new attempt failed.
            checkpoint(state, status=state.get("_restore") or "failed", error=str(error))

        def checkpoint(state, **changes):
            if batch is not None:
                # Persist a completed step before allowing another AI request.
                batch.update(state, **changes)
            else:
                state.update(changes)


        def update_batch_progress():
            completed_steps = sum(st["output"] is not None for st in states)
            if use_metadata:
                completed_steps += sum(st["done"] for st in states)
            self.current_base_progress = completed_steps / self.total_files
            self.set_progress(self.current_base_progress)

        def prepare_one(state, upsampler, face_enhancer):
            def prepare(source, target=None):
                return self.gui_process_image_ai(
                    source,
                    use_upscale,
                    upsampler,
                    face_enhancer,
                    multiplier_val,
                    options["face_fix_weight"],
                    options["limit_file_size"],
                    {
                        "api_key": options["stability_api_key"],
                        "model": upscale_model_choice,
                    } if use_upscale and upscale_mode == "Online" else None,
                    output_path=target,
                )
            if batch is not None:
                checkpoint(state, status="preparing", error="")
                output = batch.prepare_output(state, prepare, upscale=use_upscale)
                self.log(f"   [OK] Saved safely to: {output}")
            else:
                output = prepare(state["source"])
            checkpoint(state, output=output, status="prepared", error="")

        def process_one(state):
            if state["done"] or state.get("blocked") or state["output"] is None or self.stop_event.is_set():
                return
            current_file = state["output"]

            if state.get("metadata") and not options.get("_regenerate"):
                # Preparing this job's pixels keeps text already available in the gallery.
                checkpoint(state, done=True, status="review", error="")
                return

            if use_metadata: 
                checkpoint(state, status="metadata", error="")
                self.log(self.t("log_gen_tags").format(provider)) 
                if metadata_mode == "Offline":
                    if self.offline_metadata_generator is None:
                        self.offline_metadata_generator = OfflineMetadataGenerator(logger=self.log)
                    raw_ai = self.offline_metadata_generator.analyze(
                        current_file, final_model, options["compute_engine"]
                    )
                else:
                    raw_ai = self.gui_analyze_image_core( 
                        current_file, 
                        provider,
                        api_key,
                        final_model, 
                    ) 
                if self.stop_event.is_set() and not raw_ai:
                    raise RuntimeError("stopped")
                if not raw_ai: 
                    raise RuntimeError(self.t("log_tags_invalid"))
                if batch is not None:
                    title, description, keywords = parse_metadata_response(raw_ai)
                    metadata = clean_metadata(title, description, keywords)
                    record = {"filename": str(current_file), **metadata}
                    checkpoint(state, metadata=metadata, done=True, status="review", error="", manual=False)
                else:
                    record = self.gui_write_metadata(current_file, raw_ai)
                if not record:
                    raise RuntimeError("Generated metadata could not be written")
                metadata_records.append(record)
            checkpoint(state, done=True, status="review" if use_metadata else "done", error="")

        def run_pass(pending, round_label=""):
            # Finish image preparation for the batch before loading a vision model.
            # This avoids both simultaneous models and reloading them per image.
            to_prepare = [st for st in pending if st["output"] is None and not st.get("blocked")]
            upsampler = face_enhancer = None
            try:
                if to_prepare and not self.stop_event.is_set():
                    if self.offline_metadata_generator is not None:
                        self.offline_metadata_generator.release()
                    if use_upscale and upscale_mode == "Offline":
                        upsampler, face_enhancer = self._load_upscale_engines(
                            options, upscale_model_choice
                        )
                for index, state in enumerate(to_prepare):
                    if self.stop_event.is_set():
                        break
                    update_batch_progress()
                    self.log(
                        f"\n{round_label}[{index + 1}/{len(to_prepare)}] "
                        f"{self.t('log_file_start')}{state['source'].name}"
                    )
                    try:
                        prepare_one(state, upsampler, face_enhancer)
                        if not use_metadata:
                            checkpoint(state, done=True, status="done", error="")
                    except Exception as exc:
                        mark_failed(state, exc)
                        self.log(f"[!] Error processing file {state['source'].name}: {exc}")
            finally:
                upsampler = face_enhancer = None
                release_accelerator_memory()

            if not use_metadata:
                for state in pending:
                    if state.get("output") and not state["done"] and not state.get("blocked"):
                        checkpoint(state, done=True, status="done", error="")
                return
            for index, state in enumerate(pending):
                if self.stop_event.is_set():
                    return
                update_batch_progress()
                self.log(
                    f"\n{round_label}[{index + 1}/{len(pending)}] "
                    f"{self.t('log_file_start')}{state['source'].name}"
                )
                try:
                    process_one(state)
                except Exception as loop_ex:
                    if self.stop_event.is_set():
                        # Stopped, not failed: the row simply waits for the next run.
                        checkpoint(state, status=idle_status(state), error="")
                    else:
                        mark_failed(state, loop_ex)
                        self.log(f"[!] Error processing file {state['source'].name}: {loop_ex}")
                    release_accelerator_memory()

        try:
            run_pass([state for state in states if not state["done"]])

            # Failed files are not skipped: they go back into a queue and are retried
            # after a pause, so a temporary API limit or network error does not lose them.
            for retry_round in range(1, FAILED_FILE_RETRY_ROUNDS + 1):
                pending = [st for st in states if not st["done"] and not st.get("blocked")]
                if not pending or self.stop_event.is_set():
                    break
                self.log(self.t("log_retry_round").format(
                    retry_round, FAILED_FILE_RETRY_ROUNDS, len(pending), FAILED_FILE_RETRY_PAUSE))
                if not self._pause(FAILED_FILE_RETRY_PAUSE):
                    break
                run_pass(pending, round_label=f"R{retry_round} ")
        except Exception as exc:
            # Keep completed records available for CSV export and the final summary
            # even when a later retry cannot initialize its processing models.
            self.log(f"[!] Processing failed: {exc}")
            for state in states:
                if not state["done"]:
                    mark_failed(state, exc)

        succeeded = sum(st["done"] for st in states)
        stopped = self.stop_event.is_set()
        not_done = [st for st in states if not st["done"]]

        if batch is not None:
            for state in states:
                if not state["done"] and state.get("status") in {"preparing", "metadata"}:
                    checkpoint(state, status=idle_status(state))
            batch.save()
            self.log("Review metadata in Images & metadata, then save JPG + CSV. / Zkontrolujte metadata v okně Obrázky a metadata a poté uložte JPG + CSV.")
        if metadata_records and batch is None:
            try:
                stamp = time.strftime("%Y%m%d-%H%M%S")
                csv_dir = Path(metadata_records[0]["filename"]).parent
                for csv_path in write_stock_csv_files(metadata_records, csv_dir, stamp):
                    self.log(self.t("log_csv_written").format(csv_path))
            except Exception as csv_ex:
                self.log(self.t("log_csv_failed").format(csv_ex))

        self.set_progress(succeeded / total_files if stopped else 1) 
        if stopped:
            summary = self.t("log_stopped").format(len(not_done))
            summary += (
                f" ({succeeded} successful)" if language == "English" else f" ({succeeded} úspěšně)"
            )
        else:
            failed = len(not_done)
            summary = (
                f"Completed: {succeeded} successful, {failed} failed."
                if language == "English"
                else f"Dokončeno: {succeeded} úspěšně, {failed} se nezdařilo."
            )
            if not_done:
                self.log("\n" + self.t("log_still_failed"))
                for st in not_done:
                    self.log(f"   - {st['source'].name}")
        self.log("\n" + "=" * 40 + f"\n{summary}\n" + "=" * 40)
        return not not_done and not stopped
        
    def load_image_path(self, file_path):
        suffix = Path(file_path).suffix.lower()
        if suffix in RAW_EXTENSIONS:
            if rawpy is None:
                raise RuntimeError("rawpy library is not installed. Run 'pip install rawpy' to support RAW files.")
            with rawpy.imread(str(file_path)) as raw:
                rgb_data = raw.postprocess(use_camera_wb=True)
                return Image.fromarray(rgb_data)
        else:
            return Image.open(file_path)

    def gui_process_image_ai(
        self,
        file_path,
        use_upscale,
        upsampler,
        face_enhancer,
        upscale_multiplier=2.0,
        face_fix_weight=0.97,
        limit_file_size=True,
        online_upscale_options=None,
        output_path=None,
    ):
        """Create a new JPG safely. The source image is never modified or deleted."""
        new_jpg_path = Path(output_path) if output_path is not None else safe_output_path(file_path)
        if output_path is not None and new_jpg_path.exists():
            raise FileExistsError(f"Output already exists: {new_jpg_path}")

        exif_data, iptc_data, xmp_data = None, None, None
        try:
            exif_data, iptc_data, xmp_data = read_embedded_metadata(file_path)
        except (OSError, RuntimeError) as metadata_error:
            self.log(f"   [!] Original metadata could not be read: {metadata_error}")

        with tempfile.NamedTemporaryFile(dir=new_jpg_path.parent, suffix=".tmp", delete=False) as stream:
            temp_jpg_path = Path(stream.name)
        try:
            # Metadata-only mode preserves JPEG pixels exactly instead of recompressing them.
            if not use_upscale and file_path.suffix.lower() in {".jpg", ".jpeg"}:
                shutil.copy2(file_path, temp_jpg_path)
            else:
                with self.load_image_path(file_path) as img:
                    img_rgb = profiled_rgb(img, to_srgb=bool(online_upscale_options))
                    if use_upscale:
                        if online_upscale_options:
                            self.log(f"   [Online] Upscaling via Stability AI ({online_upscale_options['model']})...")
                            img_final = stability_upscale(
                                img_rgb,
                                api_key=online_upscale_options["api_key"],
                                model_choice=online_upscale_options["model"],
                            )
                        else:
                            self.log(
                                f"   [Fidelity {int(face_fix_weight * 100)}%] "
                                f"Upscaling resolution ({upscale_multiplier}x) and fixing faces..."
                            )
                            # Real-ESRGAN and GFPGAN use OpenCV BGR arrays.
                            input_bgr = np.array(img_rgb)[:, :, ::-1]
                            try:
                                output_bgr, _ = upsampler.enhance(
                                    input_bgr, outscale=upscale_multiplier
                                )
                            except Exception as upscale_error:
                                if "out of memory" in str(upscale_error).lower():
                                    if torch.cuda.is_available():
                                        torch.cuda.empty_cache()
                                    self.log("   [!] Out of memory during upscaling.")
                                raise

                            if face_enhancer is not None:
                                try:
                                    _, _, restored_bgr = face_enhancer.enhance(
                                        output_bgr,
                                        has_aligned=False,
                                        only_center_face=False,
                                        paste_back=True,
                                        weight=face_fix_weight,
                                    )
                                    # GFPGAN v1.4 ignores `weight`; apply the strength here.
                                    output_bgr = blend_face_restoration(
                                        output_bgr, restored_bgr, face_fix_weight
                                    )
                                except Exception as face_error:
                                    if torch.cuda.is_available():
                                        torch.cuda.empty_cache()
                                    if "out of memory" in str(face_error).lower():
                                        self.log("   [!] Face Fix ran out of memory. Retrying on CPU...")
                                        try:
                                            cpu_face_enhancer = GFPGANer(
                                                model_path="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
                                                upscale=1,
                                                arch="clean",
                                                channel_multiplier=2,
                                                device="cpu",
                                            )
                                            _, _, restored_bgr = cpu_face_enhancer.enhance(
                                                output_bgr,
                                                has_aligned=False,
                                                only_center_face=False,
                                                paste_back=True,
                                                weight=face_fix_weight,
                                            )
                                            output_bgr = blend_face_restoration(
                                                output_bgr, restored_bgr, face_fix_weight
                                            )
                                            self.log("   [OK] Face Fix successfully completed on CPU.")
                                        except Exception as cpu_error:
                                            self.log(
                                                f"   [!] CPU Face Fix failed: {cpu_error}. "
                                                "Saving the upscaled image without Face Fix."
                                            )
                                    else:
                                        self.log(
                                            f"   [!] Face Fix failed: {face_error}. "
                                            "Saving the upscaled image without Face Fix."
                                        )
                            img_final = Image.fromarray(output_bgr[:, :, ::-1])
                    else:
                        img_final = img_rgb

                    profile = img_final.info.get("icc_profile") or img_rgb.info.get("icc_profile")
                    img_final.save(temp_jpg_path, "JPEG", quality=100, subsampling=0, icc_profile=profile)

            if limit_file_size and temp_jpg_path.stat().st_size > MAX_JPEG_BYTES:
                self.log("   [!] Output exceeds 46 MB. Optimizing JPEG quality...")
                with Image.open(temp_jpg_path) as oversized:
                    compression_source = profiled_rgb(oversized)
                profile = compression_source.info.get("icc_profile")
                optimized = False
                for quality in range(99, 79, -1):
                    compression_source.save(
                        temp_jpg_path, "JPEG", quality=quality, subsampling=0, icc_profile=profile
                    )
                    if temp_jpg_path.stat().st_size <= MAX_JPEG_BYTES:
                        optimized = True
                        break
                if not optimized:
                    for quality in range(95, 79, -1):
                        compression_source.save(temp_jpg_path, "JPEG", quality=quality, icc_profile=profile)
                        if temp_jpg_path.stat().st_size <= MAX_JPEG_BYTES:
                            optimized = True
                            break
                if not optimized:
                    self.log("   [!] Output remains above 46 MB at quality 80.")

            try:
                write_embedded_metadata(
                    temp_jpg_path,
                    exif_data=exif_data,
                    iptc_data=iptc_data,
                    xmp_data=xmp_data,
                )
            except (OSError, RuntimeError) as metadata_error:
                self.log(f"   [!] Original metadata could not be copied: {metadata_error}")

            while True:
                try:
                    publish_new_file(temp_jpg_path, new_jpg_path)
                    break
                except FileExistsError:
                    if output_path is not None:
                        raise
                    new_jpg_path = safe_output_path(file_path)
            if output_path is None:
                self.log(f"   [OK] Saved safely to: {new_jpg_path}")
            return new_jpg_path
        except Exception as load_error:
            try:
                temp_jpg_path.unlink(missing_ok=True)
            except OSError:
                pass
            self.log(f"   [!] Failed to load or process image file: {load_error}")
            raise
 
    def gui_analyze_image_core(self, image_path, provider, api_key, model): 
        try: 
            with Image.open(image_path) as img:
                img_rgb = profiled_rgb(ImageOps.exif_transpose(img), to_srgb=True)
                img_rgb.thumbnail((1024, 1024)) 
                buffer = io.BytesIO() 
                img_rgb.save(buffer, format="JPEG", quality=85) 
                img_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8") 
        except Exception as ex: 
            self.log( 
                f"   [!] Image processing for API transmission failed: {ex}" 
            ) 
            return None 
 
        prompt = ( 
            "Analyze this image as an expert stock contributor. Use professional English. " 
            "Return only one valid JSON object with this exact structure: "
            '{"title":"max 70 characters","description":"max 250 characters",'
            '"keywords":["up to 50 distinct keywords"]}. '
            "Do not use markdown or add explanatory text."
        ) 
 
        if provider == "Google Gemini": 
            # The key is sent in a header so it never appears in URLs, exceptions or the log.
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent" 
            gemini_headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
            payload = { 
                "contents": [ 
                    { 
                        "parts": [ 
                            {"text": prompt}, 
                            { 
                                "inline_data": { 
                                    "mime_type": "image/jpeg", 
                                    "data": img_base64, 
                                } 
                            }, 
                        ] 
                    } 
                ],
                "generationConfig": {"responseMimeType": "application/json"},
            } 
            for attempt in range(API_ATTEMPTS_PER_REQUEST): 
                if not self.gemini_pacer.wait(self.stop_event):
                    return None
                try: 
                    response = requests.post(endpoint, headers=gemini_headers, json=payload, timeout=40) 
                    if response.status_code == 200: 
                        data = response.json() 
                        candidates = data.get("candidates") or [] 
                        if candidates: 
                            parts = candidates[0].get("content", {}).get("parts") or [] 
                            text_parts = [
                                part["text"] for part in parts
                                if isinstance(part, dict) and part.get("text")
                            ]
                            if text_parts:
                                return "\n".join(text_parts)
                        self.log("   [!] Gemini returned an empty response.") 
                        return None 
                    
                    if response.status_code == 429:
                        delay = parse_retry_delay(response.text, response.headers, default=20)
                        self.log(self.t("log_rate_wait").format(
                            "Gemini", int(round(delay)), attempt + 1, API_ATTEMPTS_PER_REQUEST))
                        if not self._pause(delay):
                            return None
                    else:
                        self.log(
                            f"   [!] Gemini API error {response.status_code} "
                            f"(attempt {attempt + 1}/{API_ATTEMPTS_PER_REQUEST}): " 
                            f"{response.text[:200]}" 
                        ) 
                        if not self._pause(5):
                            return None
                except (requests.RequestException, KeyError, IndexError, ValueError) as ex: 
                    self.log(f"   [!] Gemini request failed (attempt {attempt + 1}/{API_ATTEMPTS_PER_REQUEST}): {ex}") 
                    if not self._pause(5):
                        return None
        else: 
            endpoint = "https://api.openai.com/v1/chat/completions" 
            headers = { 
                "Authorization": f"Bearer {api_key}", 
                "Content-Type": "application/json", 
            } 
            payload = { 
                "model": model, 
                "messages": [ 
                    { 
                        "role": "user", 
                        "content": [ 
                            {"type": "text", "text": prompt}, 
                            { 
                                "type": "image_url", 
                                "image_url": { 
                                    "url": f"data:image/jpeg;base64,{img_base64}" 
                                }, 
                            }, 
                        ], 
                    } 
                ], 
                "max_tokens": 500, 
                "response_format": {"type": "json_object"},
            } 
            for attempt in range(API_ATTEMPTS_PER_REQUEST): 
                if self.stop_event.is_set():
                    return None
                try: 
                    response = requests.post( 
                        endpoint, headers=headers, json=payload, timeout=40 
                    ) 
                    if response.status_code == 200: 
                        data = response.json() 
                        choices = data.get("choices") or [] 
                        if choices: 
                            content = choices[0].get("message", {}).get("content") 
                            if content: 
                                return content 
                        self.log("   [!] OpenAI returned an empty response.") 
                        return None 
                    
                    if response.status_code == 429:
                        delay = parse_retry_delay(response.text, response.headers, default=20)
                        self.log(self.t("log_rate_wait").format(
                            "OpenAI", int(round(delay)), attempt + 1, API_ATTEMPTS_PER_REQUEST))
                        if not self._pause(delay):
                            return None
                    else:
                        self.log(
                            f"   [!] OpenAI API error {response.status_code} "
                            f"(attempt {attempt + 1}/{API_ATTEMPTS_PER_REQUEST}): " 
                            f"{response.text[:200]}" 
                        ) 
                        if not self._pause(5):
                            return None
                except (requests.RequestException, KeyError, IndexError, ValueError) as ex: 
                    self.log(f"   [!] OpenAI request failed (attempt {attempt + 1}/{API_ATTEMPTS_PER_REQUEST}): {ex}") 
                    if not self._pause(5):
                        return None
        return None 

    def gui_write_metadata(self, image_path, raw_data): 
        try: 
            title, description, keywords = parse_metadata_response(raw_data)
            if not keywords: 
                self.log("   [!] No keywords found in AI response — metadata skipped.") 
                return None
            write_embedded_metadata(
                image_path,
                exif_data={
                    "Exif.Image.XPTitle": title,
                    "Exif.Image.XPComment": description,
                    "Exif.Image.XPKeywords": ", ".join(keywords),
                },
                iptc_data={
                    "Iptc.Application2.ObjectName": title[:64],
                    "Iptc.Application2.Caption": description,
                    "Iptc.Application2.Keywords": keywords,
                },
                xmp_data={
                    "Xmp.dc.title": title,
                    "Xmp.dc.description": description,
                    "Xmp.dc.subject": keywords,
                },
            )
            self.log("   [OK] Metadata written via exiv2.")
            return {
                "filename": str(image_path),
                "title": title,
                "description": description,
                "keywords": list(keywords),
            }
        except Exception as ex: 
            self.log(f"   [!] exiv2 subsystem error: {ex}") 
            return None
 
    def request_stop(self):
        if not self.processing or self.stop_event.is_set():
            return
        self.stop_event.set()
        self.stop_btn.configure(state="disabled", text=self.t("btn_stopping"))
        self.log(self.t("log_stop_requested"))

    def _pause(self, seconds):
        """Sleep that ends early when Stop is pressed. Returns False if stopped."""
        return not self.stop_event.wait(max(0.0, float(seconds)))

    def reset_ui(self, success=False): 
        mode_status = { 
            "1": ("status_upscale", ("#d5e8f7", "#1e3a5f")), 
            "2": ("status_metadata", ("#e8dff5", "#2d2440")), 
            "3": ("status_complete", ("#d5f0e0", "#1e3d2f")), 
        } 

        def _do(): 
            self.processing = False 
            self.start_btn.configure( 
                state="normal", text=self.t("btn_start_action"), fg_color=ACCENT_GREEN 
            ) 
            self.stop_btn.configure(state="disabled", text=self.t("btn_stop"))
            if self.queue_window is not None and self.queue_window.winfo_exists():
                self.queue_window.sync()
            if success: 
                self.status_badge.configure(text=self.t("status_done"), fg_color=("#d5f5e3", "#1e4d33")) 
            elif self.current_mode in mode_status: 
                key, color = mode_status[self.current_mode] 
                self.status_badge.configure(text=self.t(key), fg_color=color) 
            else: 
                self.status_badge.configure(text=self.t("status_ready"), fg_color=("gray85", "gray25")) 
        self.run_on_ui(_do) 
 
    def start_photo_trends_thread(self): 
        if self.processing: 
            return 
        provider = self.ai_provider.get()
        api_key = self._provider_key(provider)
        if not api_key: 
            messagebox.showerror( 
                "Error", "Missing API key in SETTINGS section." 
            ) 
            return 
 
        self.processing = True 
        self.running_trends = True 
        self.set_status("Scanning trends..." if self.language.get() == "English" else "Skenuji trendy...", ("#d5e3f7", "#1a2f4a")) 
        self.run_on_ui(lambda: self.photo_start_btn.configure(state="disabled", text=self.t("btn_working"))) 
        self.set_photo_progress(0.1) 
 
        def _clear_table(): 
            for item in self.tree.get_children(): 
                self.tree.delete(item) 
            self.trends_empty_hint.grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.run_on_ui(_clear_table) 
 
        options = {
            "api_key": api_key,
            "model": self.model_name.get(),
            "custom_model": self.custom_model_name.get().strip(),
            "provider": self.ai_provider.get(),
            "language": self.language.get(),
        }
        threading.Thread(
            target=self.photo_trends_worker, args=(options,), daemon=True
        ).start() 
 
    def photo_trends_worker(self, options): 
        api_key = options["api_key"]
        final_model = options["model"]
        provider = options["provider"]
        language = options["language"]
        if final_model in ["Custom model...", "Vlastní model..."]: 
            final_model = options["custom_model"]
            if not final_model: 
                self.run_on_ui(lambda: messagebox.showerror(
                    "Error" if language == "English" else "Chyba",
                    self.t("msg_error_custom_model")
                ))
                self.processing = False
                self.running_trends = False
                self.run_on_ui(lambda: self.photo_start_btn.configure(state="normal", text=self.t("btn_scan_market")))
                self.set_status(self.t("status_trends"), ("#d5e3f7", "#1a2f4a"))
                return

        prompt = (
            "You are a professional microstock ideation assistant. Generate commercially relevant "
            "visual topics and search phrases suitable for portfolio planning. These suggestions are "
            "creative AI recommendations, not verified live marketplace statistics.\n\n"
            "Provide exactly 10 distinct topic phrases for each of the following 8 networks: " 
            "Shutterstock, Adobe Stock, iStock, Alamy, Dreamstime, Freepik, Pond5, 123RF.\n" 
            "Write all phrase strings entirely in ENGLISH. " 
            "Return the data strictly as a single clean valid JSON array of objects. Do NOT use markdown code blocks or any extra text. Only raw JSON string.\n\n" 
            "JSON structure template:\n" 
            "[\n" 
            '  { "platform": "Shutterstock", "phrase": "real current phrase in english" },\n' 
            '  { "platform": "Shutterstock", "phrase": "another english searched phrase" }\n' 
            "  ... continue until you have exactly 10 records per platform.\n" 
            "]" 
        ) 
 
        if provider == "Google Gemini": 
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{final_model}:generateContent"
            # Send the key in a header: a key in the URL ends up in error messages and logs.
            gemini_headers = {"x-goog-api-key": api_key} 
            payload = {"contents": [{"parts": [{"text": prompt}]}]} 
        else: 
            endpoint = "https://api.openai.com/v1/chat/completions" 
 
        json_data = "" 
        success = False 
 
        for attempt in range(3): 
            try: 
                self.set_photo_progress(0.3 + (attempt * 0.1)) 
                if provider == "Google Gemini": 
                    response = requests.post(endpoint, headers=gemini_headers, json=payload, timeout=60) 
                    if response.status_code == 200: 
                        data = response.json() 
                        candidates = data.get("candidates") or [] 
                        if candidates: 
                            parts = candidates[0].get("content", {}).get("parts") or [] 
                            if parts and "text" in parts[0]: 
                                json_data = parts[0]["text"] 
                                success = True 
                                break 
                    else: 
                        self.log(f"[!] Trends API error {response.status_code}: {response.text[:200]}") 
                else: 
                    headers = { 
                        "Authorization": f"Bearer {api_key}", 
                        "Content-Type": "application/json", 
                    } 
                    openai_payload = { 
                        "model": final_model, 
                        "messages": [{"role": "user", "content": prompt}], 
                        "temperature": 0.2, 
                    } 
                    response = requests.post( 
                        endpoint, headers=headers, json=openai_payload, timeout=60 
                    ) 
                    if response.status_code == 200: 
                        data = response.json() 
                        choices = data.get("choices") or [] 
                        if choices: 
                            content = choices[0].get("message", {}).get("content") 
                            if content: 
                                json_data = content 
                                success = True 
                                break 
                    else: 
                        self.log(f"[!] Trends API error {response.status_code}: {response.text[:200]}") 
                time.sleep(3) 
            except (requests.RequestException, KeyError, IndexError, ValueError) as ex: 
                self.log(f"[!] Trends request failed (attempt {attempt + 1}/3): {ex}") 
                time.sleep(3) 
 
        def _populate_table():
            try:
                if success and json_data:
                    self.set_photo_progress(0.8)
                    rows = parse_trend_rows(json_data)
                    if rows:
                        self.trends_empty_hint.grid_remove()
                        for platform, phrase in rows:
                            self.tree.insert("", "end", values=(platform, phrase))
                    else:
                        self.tree.insert(
                            "",
                            "end",
                            values=(
                                "Data error" if self.language.get() == "English" else "Chyba dat",
                                "AI sent invalid format. Try scanning the market again." if self.language.get() == "English" else "AI vrátila neplatný formát. Zkuste skenovat znovu.",
                            ),
                        )
                elif not success:
                    self.tree.insert(
                        "",
                        "end",
                        values=(
                            "API error" if self.language.get() == "English" else "Chyba API",
                            "Could not fetch trends. Check API key and model." if self.language.get() == "English" else "Nepodařilo se načíst trendy. Zkontrolujte API klíč a model.",
                        ),
                    )
            finally:
                # Always unlock the interface, even if filling the table failed.
                self.set_photo_progress(1.0)
                self.processing = False
                self.running_trends = False
                self.photo_start_btn.configure(state="normal", text=self.t("btn_scan_market"))
                self.set_status(self.t("status_trends"), ("#d5e3f7", "#1a2f4a"))

        self.run_on_ui(_populate_table) 
 
    def export_photo_trends_to_txt(self): 
        items = self.tree.get_children() 
        if not items: 
            messagebox.showwarning( 
                "Warning" if self.language.get() == "English" else "Varování", 
                "Table is empty. Generate ideas first." if self.language.get() == "English" else "Tabulka je prázdná. Nejprve vygenerujte nápady.", 
            ) 
            return 
 
        target_dir = self.selected_folder.get() 
        if not target_dir or not os.path.exists(target_dir): 
            target_dir = filedialog.askdirectory( 
                title="Choose folder to save trends export" if self.language.get() == "English" else "Vyberte složku pro uložení exportu trendů" 
            ) 
            if not target_dir: 
                return 
 
        txt_path = Path(target_dir) / f"trendy_fotobank_{time.strftime('%Y-%m-%d')}.txt" 
 
        try: 
            with open(txt_path, "w", encoding="utf-8") as f: 
                header_text = "AI-GENERATED MICROSTOCK IDEAS (NOT LIVE MARKET DATA) - Exported: " if self.language.get() == "English" else "NÁPADY AI PRO FOTOBANKY (NEJDE O ŽIVÁ TRŽNÍ DATA) - Exportováno: "
                f.write( 
                    f"{header_text}{time.strftime('%Y-%m-%d %H:%M:%S')}\n" 
                ) 
                f.write("=" * 75 + "\n\n") 
 
                current_platform = "" 
                for item in items: 
                    values = self.tree.item(item, "values") 
                    plat, phrase = values[0], values[1] 
 
                    if plat != current_platform: 
                        current_platform = plat 
                        f.write(f"\n--- {current_platform.upper()} ---\n") 
 
                    f.write(f"  • {phrase}\n") 
 
            messagebox.showinfo( 
                "Export completed" if self.language.get() == "English" else "Export dokončen", 
                f"Clean text list of trends successfully saved to:\n{txt_path}" if self.language.get() == "English" else f"Čistý textový seznam trendů byl úspěšně uložen do:\n{txt_path}", 
            ) 
        except Exception as err: 
            messagebox.showerror( 
                "Write error" if self.language.get() == "English" else "Chyba zápisu", 
                f"Failed to create file on disk: {err}" if self.language.get() == "English" else f"Nepodařilo se vytvořit soubor na disku: {err}", 
            ) 
 
 
 
if __name__ == "__main__": 
    app = FinalStockAIEnhancerApp() 
    app.mainloop()

