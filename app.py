import os 
if os.name != "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import time 
import base64 
import math
import requests 
import io 
import gc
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
 
from PIL import Image
from batch_queue import BatchQueue, clean_metadata
from collections import deque
from studio_ui import StudioWorkspace, StudioSidebar
from version import APP_AUTHOR, APP_VERSION
from embedded_metadata import stock_tags
from queue import Empty, Queue 
from microstock_utils import (
    RAW_EXTENSIONS, IMAGE_EXTENSIONS, MAX_JPEG_BYTES, open_stock_image, save_stock_jpeg,
    interruptible_request, library_image_files, limit_jpeg_bytes, metadata_preview,
    can_copy_rgb_jpeg, transfer_metadata, upright_image,
    RequestPacer, gemini_answer,
    blend_face_restoration,
    canonical_compute_engine,
    parse_metadata_response,
    parse_retry_delay,
    parse_trend_rows,
    profiled_rgb,
    publish_new_file,
    publish_unique,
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
    DeviceUnavailableError,
    OfflineImageGenerator,
    recommended_dimensions,
    check_generation_directory,
    save_generated_image,
)
from ai_backends import (
    APIError,
    check_api_response,
    safe_api_error,
    validate_api_key,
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

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

APP_DIR = Path(__file__).resolve().parent
CONFIG_FILE = APP_DIR / "stock_ai_config.json"
ACCENT_COLOR = "#a65e23"
ACCENT_HOVER = "#894b1b"
ACCENT_GREEN = "#10b981"
ACCENT_GREEN_HOVER = "#059669"
ACCENT_BLUE = "#3b82f6"
ACCENT_BLUE_HOVER = "#2563eb"
SIDEBAR_BG = ("#f1f5f9", "#0f172a")
CARD_BG = ("#ffffff", "#20262d")
CARD_BORDER = ("#e2e8f0", "#37404b")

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
        "lbl_platform": "API KEY PROVIDER",
        "lbl_trend_provider": "STOCK IDEAS PROVIDER",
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
        "generation_stopped": "Generation stopped",
        "generation_finishing_online": "Stopping further images. Any submitted request may be billed. Its result will be saved.",
        "generation_partial": "Generation stopped. Saved {}/{}. Last image: {}",
        "generation_first_download": "Offline models download once; online models use the selected provider API.",
        "generation_saved": "Saved: {}",
        "generation_error": "Image generation failed: {}",
        
        "status_upscale": "Upscale mode",
        "status_metadata": "Metadata mode",
        "status_complete": "Complete mode",
        "status_trends": "AI market ideas",
        "trends_invalid": "The response contained no usable ideas. Try generating again.",
        "trends_failed": "Could not fetch ideas. Check the API key and model.",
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
            "with CPU offload on an 8 GB RTX 4060, roughly 7 GB download. The model ships under CreativeML Open RAIL++-M.\n"
            "• SDXL Turbo: fastest SDXL previews (1–4 steps), native 512 px; upscale afterwards. CUDA/MPS/CPU; about 5–7 GB "
            "VRAM, 16 GB RAM, roughly 7 GB download. Stability AI lists commercial-use terms at https://stability.ai/license.\n"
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
            "restoration and extra memory use. Real-ESRGAN code uses BSD-3-Clause. GFPGAN code uses Apache 2.0 with third-party exceptions. Check the notices for the weights you use.\n"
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
            "• Auto checks CUDA first, then MPS, then uses CPU. An explicitly selected CUDA or MPS device must be available in PyTorch. DirectML/AMD is experimental and not installed automatically.\n\n"
            "RECOMMENDED COMPLETE-PROCESS PRESETS\n"
            "• RTX 4060 8 GB: Offline FLUX.1 Schnell 4-bit for best prompt following, or Realistic Vision/SDXL Turbo for lower memory and faster loading "
            "→ offline RealESRGAN_x2plus (Tile 256; use 128 if needed) → offline Qwen3-VL 2B Instruct. Close other applications before loading FLUX.\n"
            "• Apple Silicon Mac with 16 GB unified memory: Offline SDXL Turbo or DreamShaper → RealESRGAN_x2plus → Qwen3-VL 2B Instruct. "
            "Use MPS/Auto; avoid Qwen 8B. A 24/32 GB Mac has more room for SDXL Base and Qwen 4B.\n"
            "• CPU-only or older computer: choose online generation, online upscale and online metadata. Offline upscale alone remains possible but slow.\n"
            "• Maximum privacy: choose Offline for all three stages. After downloading the model, enable Offline only in the standalone image generator to use its local model cache.\n\n"
            "HOW COMPLETE WORKS\n"
            "Each Create, Upscale and Metadata stage has its own enable checkbox, Online/Offline switch and model. Stages may be mixed freely. "
            "An API key is needed only for an enabled online stage. Complete processes the selected photos. Enabling Create adds a new image to this run.\n\n"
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
            "• Library and drafts\n"
            "  Open a folder, select photos and save edits in the metadata editor. The folder’s .microstockforge-v3 directory stores drafts.\n\n"
            "• Export\n"
            "  Export selection writes JPEG copies with embedded metadata and CSV files for Adobe Stock and Shutterstock to JPG-v3. "
            "A title and at least one keyword are required. Source photos are preserved. Export uses the selection from the moment you click, even when saving changes hides a photo. The result lists each skipped photo and the reason."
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
        "lbl_platform": "POSKYTOVATEL API KLÍČE",
        "lbl_trend_provider": "POSKYTOVATEL PRO TRENDY",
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
        "generation_stopped": "Generování zastaveno",
        "generation_finishing_online": "Zastavuji další obrázky. Odeslaný požadavek může poskytovatel naúčtovat. Jeho výsledek uložím.",
        "generation_partial": "Generování zastaveno. Uloženo {}/{}. Poslední obrázek: {}",
        "generation_first_download": "Offline model se stáhne jednou; online model používá API vybraného poskytovatele.",
        "generation_saved": "Uloženo: {}",
        "generation_error": "Generování obrázku selhalo: {}",
        
        "status_upscale": "Režim zvětšení",
        "status_metadata": "Režim metadat",
        "status_complete": "Kompletní režim",
        "status_trends": "Nápady AI pro fotobanky",
        "trends_invalid": "Odpověď neobsahovala použitelné nápady. Zkuste generování znovu.",
        "trends_failed": "Nepodařilo se načíst nápady. Zkontrolujte API klíč a model.",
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
            "s odkládáním do RAM na RTX 4060 8 GB, stažení asi 7 GB. Model je vydán pod licencí CreativeML Open RAIL++-M.\n"
            "• SDXL Turbo: nejrychlejší náhledy SDXL (1–4 kroky), nativně 512 px; potom obrázek zvětšete. CUDA/MPS/CPU; asi 5–7 GB VRAM, "
            "16 GB RAM a 7 GB ke stažení. Podmínky komerčního použití uvádí Stability AI na https://stability.ai/license.\n"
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
            "a spotřebu paměti zvyšuje. Kód Real-ESRGAN má licenci BSD-3-Clause. Kód GFPGAN má licenci Apache 2.0 s výjimkami pro součásti třetích stran. U vah ověřte podmínky konkrétního modelu.\n"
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
            "• Automatika nejprve zkusí CUDA, pak MPS a nakonec použije CPU. Při ruční volbě CUDA nebo MPS musí být vybrané zařízení dostupné v PyTorch. DirectML/AMD je experimentální a neinstaluje se automaticky.\n\n"
            "DOPORUČENÁ NASTAVENÍ KOMPLETNÍHO PROCESU\n"
            "• RTX 4060 8 GB: offline FLUX.1 Schnell 4-bit pro nejlepší dodržení promptu, nebo Realistic Vision/SDXL Turbo pro nižší spotřebu a rychlejší načítání "
            "→ offline RealESRGAN_x2plus (Dlaždice 256, při potížích 128) → offline Qwen3-VL 2B Instruct. Před načtením FLUX zavřete ostatní programy.\n"
            "• Mac s Apple Silicon a 16 GB sdílené paměti: offline SDXL Turbo nebo DreamShaper → RealESRGAN_x2plus → Qwen3-VL 2B Instruct. "
            "Použijte MPS/Automaticky; Qwen 8B nevolte. Mac s 24/32 GB má více prostoru pro SDXL Base a Qwen 4B.\n"
            "• Počítač jen s CPU nebo starší počítač: zvolte online generování, online zvětšení a online metadata. Samotné offline zvětšení je možné, ale pomalé.\n"
            "• Nejvyšší soukromí: u všech tří kroků zvolte Offline. V samostatném generátoru můžete po stažení modelu zapnout volbu Pouze offline.\n\n"
            "JAK FUNGUJE KOMPLETNÍ PROCES\n"
            "Každý krok Tvorba, Zvětšení a Metadata má vlastní zaškrtávátko, volbu Online/Offline a model. Kroky lze libovolně kombinovat. "
            "API klíč je potřeba jen pro zapnutý online krok. Kompletní proces zpracuje vybrané fotografie. Zapnutím Tvorby přidáte do zpracování i nový obrázek.\n\n"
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
            "• Knihovna a koncepty\n"
            "  Otevřete složku, vyberte fotografie a uložte úpravy v editoru metadat. Koncepty se ukládají do .microstockforge-v3 ve zdrojové složce.\n\n"
            "• Export\n"
            "  Exportovat výběr uloží do JPG-v3 kopie JPEG s vloženými metadaty a soubory CSV pro Adobe Stock a Shutterstock. "
            "K exportu je potřeba název a alespoň jedno klíčové slovo. Zdrojové fotografie zůstávají zachované. Export vychází z výběru při kliknutí, i když se fotka po uložení skryje z filtru. U každé vynechané fotky uvidíte důvod."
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
 
        self.title("MicrostockForge v3")
        width = min(1480, self.winfo_screenwidth() - 30)
        height = min(920, self.winfo_screenheight() - 92)
        self.geometry(f"{width}x{height}+10+10")
        self.minsize(min(990, width), min(600, height))
        self.configure(fg_color="#14191f")

        self.selected_folder = ctk.StringVar(value="")
        self.selected_folder.trace_add("write", self.save_config)

        self.google_api_key = ctk.StringVar(value="")
        self.openai_api_key = ctk.StringVar(value="")
        self.stability_api_key = ctk.StringVar(value="")
 
        self.ai_provider = ctk.StringVar(value="Google Gemini") 
        self.model_name = ctk.StringVar(value=DEFAULT_ONLINE_METADATA_MODEL)
        self.trend_profiles = {}
        self.trend_custom_model = ctk.StringVar(value="")
        self.trend_custom_model.trace_add("write", self.save_config)
 
        self.custom_model_name = ctk.StringVar(value="") 
        self.custom_model_name.trace_add("write", self.save_config) 
 
        self.compute_engine = ctk.StringVar(value="Auto") 
        self.compute_engine.trace_add("write", self.save_config) 
 
        self.upscale_model = ctk.StringVar(value="RealESRGAN_x4plus") 
        self.upscale_model.trace_add("write", self.save_config) 
 
        self.upscale_multiplier = ctk.StringVar(value="2x")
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
        self.complete_upscale_model = ctk.StringVar(value="RealESRGAN_x2plus")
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
        self.activity_lines = deque(maxlen=3000)
        self.review_exporting = False
        self.processing = False 
        self.stop_event = threading.Event()
        self.gemini_pacer = RequestPacer(GEMINI_MIN_REQUEST_INTERVAL)
        self.running_trends = False
        self.trends_stop = threading.Event()
        self.trends_message = "trends_empty_hint"
        self.generating_images = False
        self.active_generation_mode = "Offline"
        self.generation_stop = threading.Event()
        self.image_generator = None
        self.offline_metadata_generator = None
        self.generated_preview_image = None
        self.current_mode = "3" 
        self.current_base_progress = 0.0 
        self.total_files = 1 
        self.ui_queue = Queue() 
        self.after(50, self._process_ui_queue) 
 
        self.language = ctk.StringVar(value="Čeština")
        self.load_config() 
        self._language_cache = self.language.get()
 
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1) 
        self.grid_rowconfigure(0, weight=1) 
 
        self.sidebar = StudioSidebar(self)
        self.sidebar.grid(row=0, column=0, sticky="nsew")

        self.content_frame = ctk.CTkFrame(self, fg_color="transparent") 
        self.content_frame.grid(row=0, column=1, sticky="nsew", padx=16, pady=14)
        self.content_frame.grid_rowconfigure(0, weight=1)
        self.content_frame.grid_columnconfigure(0, weight=1)
 
        self.create_settings_view() 
        self.create_photo_trends_view() 
        self.create_image_generation_view()
        self.create_about_view() 
 
        sys.stdout = CustomStdout(self.log_from_stdout) 
        self.workspace = StudioWorkspace(self.content_frame, self)
        self.select_page("workspace")
        self.bind("<Configure>", self._on_window_configure) 
 
        self.update_ui_language()
        self.show_provider_key(self.key_provider.get())
        self.update_complete_model_lists()
        self.update_image_generation_models()
        self.language.trace_add("write", self.on_language_change)
        self.protocol("WM_DELETE_WINDOW", self.workspace.close_app)
        self.bind("<Control-o>", lambda _e: self.workspace.choose_folder())
        self.bind("<Control-s>", lambda _e: self.workspace.keyboard_save())
        if self.selected_folder.get():
            self.after(100, lambda: self.workspace.open_folder(self.selected_folder.get()))
 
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
        self.active_trend_provider = self.ai_provider.get()
        self.key_provider = ctk.StringVar(value=self.active_trend_provider)
        self.dropdown_provider = ctk.CTkOptionMenu( 
            self.plat_sub_frame, 
            values=["Google Gemini", "OpenAI ChatGPT"], 
            variable=self.key_provider,
            command=self.show_provider_key,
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
 
        self.stability_caption = ctk.CTkLabel(self.settings_card.content, text="Stability AI · API key", anchor="w")
        self.stability_caption.pack(fill="x")
        ctk.CTkEntry(self.settings_card.content, textvariable=self.stability_api_key,
                     show="*", height=35).pack(fill="x")

        self.model_card = CardFrame(self.settings_frame, title="Model Configuration")
        self.model_card.pack(fill="x", pady=(0, 15))

        self.lbl_trend_provider = ctk.CTkLabel(self.model_card.content,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"))
        self.lbl_trend_provider.pack(anchor="w", pady=(0, 4))
        self.trend_provider_menu = ctk.CTkOptionMenu(
            self.model_card.content, values=["Google Gemini", "OpenAI ChatGPT"],
            variable=self.ai_provider, command=self.on_provider_change, height=35)
        self.trend_provider_menu.pack(fill="x", pady=(0, 10))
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
            textvariable=self.trend_custom_model,
            placeholder_text="Enter exact identifier (e.g. gemini-3.5-flash-lite)", 
            height=35, 
        ) 
        self.entry_custom_model.pack(fill="x") 
 
        self.update_model_dropdown_list() 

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
            command=self.export_photo_trends_to_txt, state="disabled",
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

        self.lbl_models_desc = ctk.CTkLabel(
            self.card_models.content,
            text=self.t("about_models_desc"),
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

        self.lbl_settings_desc = ctk.CTkLabel(
            self.card_settings.content,
            text=self.t("about_settings_desc"),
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
            f"Name: MicrostockForge\n"
            f"Version: {APP_VERSION}\n"
            f"Author: {APP_AUTHOR}\n"
            f"Face Restoration Model: GFPGAN v1.4 (Clean Arch)\n"
            f"Metadata Engine: ExifTool (EXIF, IPTC, XMP standard)\n"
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

    def show_provider_key(self, choice):
        variable = self.google_api_key if choice == "Google Gemini" else self.openai_api_key
        self.entry_key.configure(textvariable=variable)

    def on_provider_change(self, choice):
        self.trend_profiles[self.active_trend_provider] = {
            "model": self.model_name.get(), "custom": self.trend_custom_model.get()}
        self.active_trend_provider = choice
        saved = self.trend_profiles.get(choice, {})
        self.model_name.set(saved.get("model", ""))
        self.update_model_dropdown_list()
        self.trend_custom_model.set(saved.get("custom", ""))
        self.save_config()

    def on_model_change(self, choice): 
        if choice in ["Custom model...", "Vlastní model..."]: 
            self.custom_model_frame.pack(fill="x", pady=(5, 15)) 
        else: 
            self.custom_model_frame.pack_forget() 
        self.save_config() 
 
    def update_model_dropdown_list(self): 
        if self.ai_provider.get() == "Google Gemini": 
            list_models = list(ONLINE_METADATA_MODELS["Google Gemini"].values()) + ["Custom model..."]
        else: 
            list_models = list(ONLINE_METADATA_MODELS["OpenAI"].values()) + ["Custom model..."]
        self.dropdown_model.configure(values=list_models) 
        if self.model_name.get() not in list_models:
            self.model_name.set(list_models[0])
        if self.model_name.get() == "Custom model...": 
            self.custom_model_frame.pack(fill="x", pady=(5, 15)) 
        else: 
            self.custom_model_frame.pack_forget() 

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
        for variable, choices in ((self.complete_create_model, create_values),
                                  (self.complete_upscale_model, upscale_values),
                                  (self.complete_metadata_model, metadata_values)):
            if variable.get() not in choices:
                variable.set(choices[0])

    def update_image_generation_models(self):
        online = self.image_mode.get() == "Online"
        provider_hint = "Choose a provider. / Vyberte poskytovatele."
        if self.image_generation_status.cget("text") == provider_hint:
            self.image_generation_status.configure(text=self.t("generation_ready"))
        self.image_provider_menu.configure(state="normal" if online else "disabled")
        self.image_device_menu.configure(state="disabled" if online else "normal")
        self.image_offline_checkbox.configure(state="disabled" if online else "normal")
        if online:
            values = list(ONLINE_IMAGE_MODELS.get(self.image_online_provider.get(), {}))
            if not values:
                self.image_model_source.set("")
                self.image_model_entry.configure(values=[], state="disabled")
                self.image_generation_status.configure(text=provider_hint)
                return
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
        if self.generating_images and page_id != "generate_images":
            if not (self.generation_stop.is_set() and self.active_generation_mode == "Online"):
                return
        if (self.processing or self.review_exporting or self.workspace.loading) and page_id != "workspace":
            return
        if page_id in ("1", "2", "3"):
            self.workspace.set_action(page_id)
            page_id = "workspace"
        pages = {"workspace": self.workspace, "settings": self.settings_frame,
                 "photo_trends": self.photo_trends_frame, "generate_images": self.image_generation_frame,
                 "about": self.about_frame}
        if page_id not in pages:
            return
        for frame in pages.values():
            frame.pack_forget()
        pages[page_id].pack(fill="both", expand=True)
        self.current_page = page_id
        self.sidebar.highlight(page_id)
        if page_id == "photo_trends":
            self.after_idle(self._resize_trends_columns)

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
            if options["mode"] not in ("Offline", "Online") or not 1 <= options["count"] <= 4:
                raise ValueError("Select Offline or Online and 1–4 images. / Zvolte Offline nebo Online a 1–4 obrázky.")
            if options["mode"] == "Online":
                if options["provider"] not in ONLINE_IMAGE_MODELS:
                    raise ValueError("Choose a provider. / Vyberte poskytovatele.")
                if not self._provider_key(options["provider"]):
                    raise ValueError(f"Missing {options['provider']} API key in Settings.")
        except (TypeError, ValueError) as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return

        options["api_key"] = self._provider_key(options["provider"])
        self.active_generation_mode = options["mode"]
        self.generating_images = True
        self.generation_stop.clear()
        self.workspace.controls()
        self.image_generate_button.configure(command=self.stop_image_generation, text=self.t("btn_stop"))
        self.image_generation_progress.set(0)
        self.image_generation_status.configure(text=self.t("btn_generating_images"))
        threading.Thread(
            target=self._image_generation_worker,
            args=(options,),
            daemon=True,
        ).start()

    def stop_image_generation(self):
        self.generation_stop.set()
        self.image_generate_button.configure(state="disabled", text=self.t("btn_stopping"))
        self.image_generation_status.configure(text=self.t(
            "generation_finishing_online" if self.active_generation_mode == "Online" else "btn_stopping"))
        self.workspace.controls()

    def _image_generation_worker(self, options):
        saved = []
        error = None
        api_key = ""
        try:
            def report(value, path):
                saved.append(Path(path))
                def update():
                    self.image_generation_progress.set(value)
                    if not self.generation_stop.is_set():
                        self.image_generation_status.configure(text=self.t("generation_saved").format(path))
                    self._show_generated_preview(path)
                self.run_on_ui(update)

            mode = options.pop("mode")
            provider = options.pop("provider")
            api_key = options.pop("api_key")
            if mode not in ("Offline", "Online") or not 1 <= options["count"] <= 4:
                raise ValueError("Invalid generation mode or count. / Neplatný režim nebo počet obrázků.")
            if mode == "Offline":
                if self.image_generator is None:
                    self.image_generator = OfflineImageGenerator(logger=self.log)
                options["model_source"] = OFFLINE_IMAGE_MODELS.get(
                    options["model_source"], options["model_source"]
                )
                self.image_generator.generate(progress=report, stop_event=self.generation_stop, **options)
            else:
                model_choice = options["model_source"]
                output_dir = options["output_dir"]
                if provider not in ONLINE_IMAGE_MODELS:
                    raise ValueError("Choose a provider. / Vyberte poskytovatele.")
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
                for index in range(1, options["count"] + 1):
                    check_generation_directory(output_dir)
                    if self.generation_stop.is_set():
                        break
                    # The provider may bill an accepted synchronous request. Keep its result.
                    image = generate_online_image(
                        provider=provider,
                        model_choice=model_choice, api_key=api_key,
                        prompt=prompt,
                        aspect_ratio=aspect_ratio,
                    )
                    target = save_generated_image(image, output_dir, prompt, index, online=True)
                    report(index / options["count"], target)
        except Exception as exc:
            if not (isinstance(exc, InterruptedError) and self.generation_stop.is_set()):
                error = self.t("generation_error").format(safe_api_error(exc, api_key))
        finally:
            def finish():
                self.generating_images = False
                self.workspace.selection_changed()
                self.image_generate_button.configure(state="normal", command=self.start_image_generation,
                                                     text=self.t("btn_generate_images"))
                if error:
                    self.image_generation_status.configure(text=error)
                    self.log(f"[!] {error}")
                elif self.generation_stop.is_set():
                    status = (self.t("generation_partial").format(len(saved), options["count"], saved[-1])
                              if saved else self.t("generation_stopped"))
                    self.image_generation_status.configure(text=status)
                    self.log(status)
                if saved:
                    self.log(f"[OK] {len(saved)}/{options['count']} · {saved[-1].parent}")
            self.run_on_ui(finish)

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
        self.run_on_ui(lambda: self.workspace.progress.set(max(0, min(1, value))))

    def set_photo_progress(self, value): 
        def _update():
            self.photo_progress.set(value)
            self.photo_progress_label.configure(text=f"{int(value * 100)}%")
        self.run_on_ui(_update) 

    def set_status(self, text, color=None):
        self.run_on_ui(lambda: self.workspace.notice.configure(text=text))

    def log(self, message):
        def write():
            self.activity_lines.append(str(message))
            self.workspace.activity(message)
        self.run_on_ui(write)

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
 
            if self.processing:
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

        self.title("MicrostockForge v3")
        self.sidebar.translate()
        self.workspace.translate()

        engine = canonical_compute_engine(self.compute_engine.get())
        self.compute_engine.set(ENGINE_MAP[lang].get(engine, ENGINE_MAP[lang]["Auto"]))
        tile = next((size for size in ("128", "512") if size in self.tile_size.get()), "256")
        self.tile_size.set(TILE_MAP[lang][tile])

        # 4. Settings View
        self.sett_title.configure(text=t["settings_title"])
        self.settings_card.update_title_and_subtitle(t["card_provider_settings_title"])
        self.lbl_platform.configure(text=t["lbl_platform"])
        self.lbl_trend_provider.configure(text=t["lbl_trend_provider"])
        self.lbl_key.configure(text=t["lbl_api_key"])
        self.entry_key.configure(placeholder_text=t["placeholder_api_key"])

        self.model_card.update_title_and_subtitle("Model pro trendy fotobank" if lang == "Čeština" else "Stock trends model")
        self.stability_caption.configure(text="Stability AI · API klíč" if lang == "Čeština" else "Stability AI · API key")
        self.lbl_model.configure(text=t["lbl_model"])
        self.lbl_custom_model.configure(text=t["lbl_custom_model"])
        self.entry_custom_model.configure(placeholder_text=t["placeholder_custom_model"])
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
        self.trends_empty_hint.configure(text=t[self.trends_message])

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
            text=(t["btn_stopping"] if self.generation_stop.is_set() else t["btn_stop"])
            if self.generating_images else t["btn_generate_images"]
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
            f"{t['about_app_name']}: MicrostockForge\n"
            f"{t['about_app_version']}: {APP_VERSION}\n"
            f"{t['about_app_author']}: {APP_AUTHOR}\n"
            f"{t['about_app_face']}: GFPGAN v1.4 (Clean Arch)\n"
            f"{t['about_app_meta']}: ExifTool (EXIF, IPTC, XMP standard)\n"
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
            apply("google_api_key", self.google_api_key, legacy_key if provider_is_gemini else "")
            apply("openai_api_key", self.openai_api_key, "" if provider_is_gemini else legacy_key)
            apply("stability_api_key", self.stability_api_key, "")
            apply("model_name", self.model_name, DEFAULT_ONLINE_METADATA_MODEL)
            apply("custom_model_name", self.custom_model_name, "")
            profiles = data.get("trend_profiles")
            self.trend_profiles = {
                key: value for key, value in profiles.items()
                if isinstance(value, dict) and all(isinstance(v, str) for v in value.values())
            } if isinstance(profiles, dict) else {}
            apply("trend_custom_model", self.trend_custom_model, self.custom_model_name.get())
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
            modes = ("Offline", "Online")
            apply("metadata_mode", self.metadata_mode, "Offline", allowed=modes)
            apply("offline_metadata_model", self.offline_metadata_model, next(iter(OFFLINE_METADATA_MODELS)))
            apply("upscale_mode", self.upscale_mode, "Offline", allowed=modes)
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
            apply("image_mode", self.image_mode, "Offline", allowed=modes)
            apply("image_online_provider", self.image_online_provider,
                  "" if "image_online_provider" in data else "Stability AI", allowed=ONLINE_IMAGE_MODELS)
            apply("complete_create_enabled", self.complete_create_enabled, False)
            apply("complete_create_mode", self.complete_create_mode, "Offline", allowed=modes)
            apply("complete_create_model", self.complete_create_model, next(iter(OFFLINE_IMAGE_MODELS)))
            apply("complete_create_prompt", self.complete_create_prompt, "")
            apply("complete_upscale_enabled", self.complete_upscale_enabled, True)
            apply("complete_upscale_mode", self.complete_upscale_mode, "Offline", allowed=modes)
            apply("complete_upscale_model", self.complete_upscale_model, "RealESRGAN_x4plus")
            apply("complete_metadata_enabled", self.complete_metadata_enabled, True)
            apply("complete_metadata_mode", self.complete_metadata_mode, "Offline", allowed=modes)
            apply("complete_metadata_model", self.complete_metadata_model, DEFAULT_ONLINE_METADATA_PROFILE)
        finally:
            self._loading_config = False

    def _config_snapshot(self):
        return {
            "language": self.language.get(),
            "ai_provider": self.ai_provider.get(),
            "google_api_key": self.google_api_key.get(),
            "openai_api_key": self.openai_api_key.get(),
            "stability_api_key": self.stability_api_key.get(),
            "model_name": self.model_name.get(),
            "trend_profiles": dict(self.trend_profiles),
            "trend_custom_model": self.trend_custom_model.get(),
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
            return library_image_files(folder)
        except OSError as ex:
            self.log(f"[!] Cannot read folder: {ex}")
            return [] 
 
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

    def start_processing_thread(self, options):
        if self.processing or self.generating_images or self.review_exporting:
            return
        required = []
        if options["mode"] == "2" and options["metadata_mode"] == "Online":
            required.append(options["provider"])
        if options["mode"] == "1" and options["upscale_mode"] == "Online":
            required.append("Stability AI")
        if options["mode"] == "3":
            if not any((options["complete_create_enabled"], options["complete_upscale_enabled"], options["complete_metadata_enabled"])):
                self.log("Zapněte alespoň jeden krok procesu." if options["language"] == "Čeština" else "Enable at least one processing stage.")
                return
            if options["complete_create_enabled"]:
                if not options["complete_create_prompt"]:
                    self.log("Zadejte popis obrázku pro generování." if options["language"] == "Čeština" else "Enter a prompt for image creation.")
                    return
                if options["complete_create_mode"] == "Online":
                    required.append(self._split_profile(options["complete_create_model"])[0])
            if options["complete_upscale_enabled"] and options["complete_upscale_mode"] == "Online":
                required.append("Stability AI")
            needs_metadata = options["complete_metadata_enabled"]
            if options.get("_workspace") and not options.get("_regenerate") and not options["complete_create_enabled"]:
                ids = set(options.get("_selected", ()))
                needs_metadata = needs_metadata and any(
                    i["id"] in ids and not (i.get("metadata") or i.get("draft"))
                    for i in self.batch_queue.data["items"])
            if needs_metadata and options["complete_metadata_mode"] == "Online":
                if options["complete_metadata_model"].endswith(" | Custom model...") and not options["custom_model"]:
                    self.log(f"[!] {self.t('msg_error_custom_model')}")
                    return
                required.append(self._split_profile(options["complete_metadata_model"], options["provider"])[0])
        missing = [provider for provider in dict.fromkeys(required) if not self._provider_key(provider)]
        if missing:
            self.log(("Doplňte API klíč v Nastavení: " if options["language"] == "Čeština" else "Add API key in Settings: ") + ", ".join(missing))
            return

        for service in dict.fromkeys(required):
            try:
                validate_api_key(self._provider_key(service))
            except APIError as exc:
                self.log(f"[!] {service}: {exc}")
                return

        try:
            if options.get("_batch_path"):
                job = BatchQueue.load(options["_batch_path"])
                online_upscale = (
                    options["mode"] == "1" and options["upscale_mode"] == "Online"
                    or options["mode"] == "3" and options["complete_upscale_enabled"]
                    and options["complete_upscale_mode"] == "Online"
                )
                if online_upscale:
                    model = options["online_upscale_model"] if options["mode"] == "1" else options["complete_upscale_model"]
                    selection = set(options["_selected"]) if options.get("_selected") is not None else None
                    pending = [row for row in job.data["items"]
                               if (selection is None or row["id"] in selection)
                               and (row.get("stability_job") or {}).get("model") == model
                               and row["stability_job"].get("confirm")]
                    if pending:
                        names = "\n".join(Path(row["source"]).name for row in pending[:8])
                        if not messagebox.askyesno(
                                "Stability AI",
                                ("Výsledek předchozí objednávky nelze ověřit. Objednat znovu za další poplatek?"
                                 if options["language"] == "Čeština" else
                                 "The previous result could not be verified. Submit a new, potentially billable order?")
                                + f" ({len(pending)})\n{names}", parent=self, default=messagebox.NO):
                            return
                        options["_confirmed_orders"] = {row["id"] for row in pending}
                if job.data.get("creation") == "running" and options.get("_workspace"):
                    if options["complete_create_enabled"] and not messagebox.askyesno(
                            "MicrostockForge v3",
                            "Předchozí tvorba byla přerušena. Opravdu vytvořit další obrázek?\n"
                            "Previous creation was interrupted. Create another image?", parent=self):
                        return
                elif job.data.get("creation") == "running":
                    raise ValueError("Image creation was interrupted. Check the source folder before starting a new batch. / Tvorba obrázku byla přerušena. Před novou dávkou zkontrolujte zdrojovou složku.")
                self.batch_queue = job
        except Exception as exc:
            messagebox.showerror("Batch / Dávka", str(exc))
            return

        # Drop retired Tk widgets on their owning thread before the AI libraries collect memory.
        gc.collect()
        self.processing = True
        self.stop_event.clear()
        self.set_status(self.t("status_processing"), ("#fdebd0", "#4a3b1e"))
        self.workspace.progress.set(0)
        threading.Thread(target=self.process_worker, args=(options,), daemon=True).start()

    def _load_upscale_engines(self, options, upscale_model_choice):
        from upscale_runtime import torch, RealESRGANer, RRDBNet, SRVGGNetCompact, GFPGANer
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
            if not torch.cuda.is_available():
                raise DeviceUnavailableError("CUDA is unavailable. Select Auto or CPU. / CUDA není dostupná. Zvolte Auto nebo CPU.")
            target_device = "cuda"
            use_half = True
        elif selected_engine == "MPS (Apple)":
            if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                raise DeviceUnavailableError("MPS is unavailable. Select Auto or CPU. / MPS není dostupné. Zvolte Auto nebo CPU.")
            target_device = "mps"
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
            detail = safe_api_error(exc, options.get("stability_api_key"),
                                    options.get("google_api_key"), options.get("openai_api_key"))
            self.log(f"[!] Processing failed: {detail}")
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
        for enabled, backend in ((use_create, options.get("complete_create_mode")),
                                 (use_upscale, upscale_mode), (use_metadata, metadata_mode)):
            if enabled and backend not in ("Offline", "Online"):
                raise ValueError("Select Offline or Online. / Zvolte Offline nebo Online.")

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

        selected = options.get("_selected")
        if use_create and (options.get("_workspace") or batch is None or batch.data["creation"] != "done"):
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
                    created = self.image_generator.generate(
                        prompt=prompt,
                        model_source=create_source,
                        output_dir=folder,
                        device=self._image_device_from_compute(options["compute_engine"]),
                        width=create_width,
                        height=create_height,
                        steps=25,
                        guidance_scale=7.0,
                        count=1,
                        stop_event=self.stop_event,
                    )
                else:
                    create_provider, create_label = self._split_profile(create_model)
                    check_generation_directory(folder)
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
                    target = save_generated_image(image, folder, prompt, online=True)
                    created = [target]
                    self.log(f"   [OK] Created: {target}")
                creation_finished = True
                if batch is not None:
                    if options.get("_workspace"):
                        batch.add_files(created)
                        sources = {str(Path(p).resolve()) for p in created}
                        selected = [*(selected or []), *(i["id"] for i in batch.data["items"] if i["source"] in sources)]
                    else:
                        batch.add_files(self.collect_image_files(folder))
                    batch.data["creation"] = "done"
                    batch.save()
            except Exception as exc:
                if isinstance(exc, InterruptedError) and self.stop_event.is_set():
                    self.log(self.t("generation_stopped"))
                else:
                    message = (safe_api_error(exc, options["google_api_key"], options["openai_api_key"],
                                              options["stability_api_key"])
                               if options["complete_create_mode"] == "Online" else str(exc))
                    self.log(f"[!] Image creation failed: {message}")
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

        upscale_profile = None
        if batch is not None:
            if options.get("_workspace") and use_upscale:
                upscale_profile = [upscale_mode, upscale_model_choice,
                                   multiplier_val if upscale_mode == "Offline" else None,
                                   options["face_fix_weight"] if upscale_mode == "Offline" else None,
                                   options["limit_file_size"]]
            states = batch.states(selected, require_upscale=use_upscale, upscale_profile=upscale_profile)
            if options.get("_workspace"):
                for state in states:
                    if use_metadata and (state.get("ambiguous_iptc") or state.get("inspection_error")):
                        # Failed imports may still contain the user's original
                        # text. Resolve them before ordering new metadata.
                        state.update(blocked=True, done=False)
                    if state.get("blocked"):
                        self.log(f"[!] {state['source'].name}: {state['error']}")
                        continue
                    if use_metadata and not state.get("metadata"):
                        state["done"] = False
                    if state.get("draft") and not options.get("_regenerate"):
                        state["_keep_draft"] = True
            for state in states:
                if (use_upscale and not options.get("_regenerate") and state.get("metadata")
                        and state["output"] is None and not state.get("_restore") and not state.get("blocked")):
                    # Scheduling an upscale must not invalidate previously exportable text.
                    if state["done"]:
                        state["_restore"] = state.get("status") or "review"
                        state["_first_upscale"] = True
                    state["done"] = False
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

        authorization_errors = {}

        def public_error(error):
            return safe_api_error(error, options.get("stability_api_key"),
                                  options.get("google_api_key"), options.get("openai_api_key"))

        def mark_failed(state, error):
            # A row that is being regenerated keeps its previous result and only
            # reports why the new attempt failed.
            if not getattr(error, "retryable", True) or isinstance(error, Image.DecompressionBombError):
                state["blocked"] = True
            if state.get("_first_upscale") and not self.stop_event.is_set():
                # A failed upscale must not silently export the smaller original.
                # STOP alone leaves the previously exportable text intact.
                checkpoint(state, done=False, status="failed", error=public_error(error))
            else:
                checkpoint(state, status=state.get("_restore") or "failed", error=public_error(error))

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
            online = use_upscale and upscale_mode == "Online"
            if online and "upscale" in authorization_errors:
                raise APIError(authorization_errors["upscale"], authorization=True)
            pending = state.get("stability_job") or {}
            identity = {"model": upscale_model_choice, "source_sha256": state.get("source_sha256")}
            if not online or any(pending.get(key) != value for key, value in identity.items()):
                pending = {}
            if pending.get("confirm"):
                confirmed = options.get("_confirmed_orders", set())
                if state.get("id") not in confirmed:
                    raise APIError("Previous Stability AI result unknown. / Výsledek objednávky Stability AI není znám.")
                confirmed.remove(state["id"])
                pending = {}

            def save_order(order):
                checkpoint(state, stability_job={**identity, **order} if order else None)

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
                        "generation_id": pending.get("id"),
                        "save_job": save_order,
                    } if online else None,
                    output_path=target,
                )
            if batch is not None:
                checkpoint(state, status="preparing", error="")
                output = batch.prepare_output(state, prepare, upscale=use_upscale, upscale_profile=upscale_profile)
                self.log(f"   [OK] Saved safely to: {output}")
            else:
                output = prepare(state["source"])
            checkpoint(state, output=output, status="prepared", error="",
                       **({"stability_job": None} if online and state.get("stability_job") else {}))

        offline_device_error = None

        def process_one(state):
            if state["done"] or state.get("blocked") or state["output"] is None or self.stop_event.is_set():
                return
            current_file = state["output"]

            if (state.get("metadata") or state.get("_keep_draft")) and not options.get("_regenerate"):
                # Preparing this job's pixels keeps text already available in the gallery.
                checkpoint(state, done=True, status="draft" if state.get("_keep_draft") else "review", error="")
                return

            if use_metadata: 
                if offline_device_error is not None:
                    mark_failed(state, DeviceUnavailableError(offline_device_error))
                    return
                if "metadata" in authorization_errors:
                    raise APIError(authorization_errors["metadata"], authorization=True)
                checkpoint(state, status="metadata", error="")
                self.log(self.t("log_gen_tags").format(provider)) 
                from contextlib import nullcontext
                with (batch.verified_output(state) if batch else nullcontext(current_file)) as image:
                    if metadata_mode == "Offline":
                        if self.offline_metadata_generator is None:
                            self.offline_metadata_generator = OfflineMetadataGenerator(logger=self.log)
                        raw_ai = self.offline_metadata_generator.analyze(
                            image, final_model, options["compute_engine"]
                        )
                    else:
                        raw_ai = self.gui_analyze_image_core(image, provider, api_key, final_model)
                if self.stop_event.is_set() and not raw_ai:
                    raise RuntimeError("stopped")
                if not raw_ai:
                    raise APIError(self.t("log_tags_invalid"))
                if batch is not None:
                    title, description, keywords = parse_metadata_response(raw_ai)
                    if not title or not keywords:
                        raise APIError(self.t("log_tags_invalid"))
                    metadata = clean_metadata(title, description, keywords)
                    record = {"filename": str(current_file), **metadata}
                    checkpoint(state, metadata=metadata, draft=None, done=True, status="review", error="", manual=False)
                else:
                    record = self.gui_write_metadata(current_file, raw_ai)
                if not record:
                    raise RuntimeError("Generated metadata could not be written")
                metadata_records.append(record)
            checkpoint(state, done=True, status="review" if use_metadata else "done", error="")

        def run_pass(pending, round_label=""):
            nonlocal offline_device_error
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
                    except InterruptedError:
                        if not self.stop_event.is_set():
                            raise
                        checkpoint(state, status=idle_status(state), error="")
                        break
                    except Exception as exc:
                        if getattr(exc, "authorization", False):
                            authorization_errors["upscale"] = public_error(exc)
                        if (state.get("stability_job") or {}).get("confirm"):
                            state["blocked"] = True
                        mark_failed(state, exc)
                        self.log(f"[!] Error processing file {state['source'].name}: {public_error(exc)}")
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
                        if getattr(loop_ex, "authorization", False):
                            authorization_errors["metadata"] = public_error(loop_ex)
                        mark_failed(state, loop_ex)
                        if isinstance(loop_ex, DeviceUnavailableError):
                            offline_device_error = str(loop_ex)
                        self.log(f"[!] Error processing file {state['source'].name}: {public_error(loop_ex)}")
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
            self.log(f"[!] Processing failed: {public_error(exc)}")
            for state in states:
                if not state["done"] and not state.get("blocked"):
                    mark_failed(state, exc)

        succeeded = sum(st["done"] for st in states)
        stopped = self.stop_event.is_set()
        not_done = [st for st in states if not st["done"]]

        if batch is not None:
            for state in states:
                if not state["done"] and state.get("status") in {"preparing", "metadata"}:
                    checkpoint(state, status=idle_status(state))
            batch.save()
            self.log("Review metadata in the library before exporting. / Před exportem zkontrolujte metadata v knihovně.")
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
            return open_stock_image(file_path)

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

        copy_jpeg = not use_upscale and can_copy_rgb_jpeg(file_path)
        with tempfile.NamedTemporaryFile(dir=new_jpg_path.parent, suffix=".tmp", delete=False) as stream:
            temp_jpg_path = Path(stream.name)
        try:
            # Metadata-only mode preserves JPEG pixels exactly instead of recompressing them.
            if copy_jpeg:
                shutil.copy2(file_path, temp_jpg_path)
            else:
                with self.load_image_path(file_path) as img:
                    img_rgb = profiled_rgb(upright_image(img), to_srgb=bool(online_upscale_options))
                    if use_upscale:
                        if online_upscale_options:
                            self.log(f"   [Online] Upscaling via Stability AI ({online_upscale_options['model']})...")
                            img_final = stability_upscale(
                                img_rgb,
                                api_key=online_upscale_options["api_key"],
                                model_choice=online_upscale_options["model"],
                                stop_event=self.stop_event,
                                generation_id=online_upscale_options.get("generation_id"),
                                save_job=online_upscale_options.get("save_job"),
                            )
                        else:
                            self.log(
                                f"   [Fidelity {int(face_fix_weight * 100)}%] "
                                f"Upscaling resolution ({upscale_multiplier}x) and fixing faces..."
                            )
                            # Real-ESRGAN and GFPGAN use OpenCV BGR arrays.
                            import numpy as np
                            from upscale_runtime import torch, GFPGANer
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
                    save_stock_jpeg(img_final, temp_jpg_path, icc_profile=profile)
                    transfer_metadata(file_path, temp_jpg_path, img_final.size)

            if limit_file_size and temp_jpg_path.stat().st_size > MAX_JPEG_BYTES:
                self.log("   [!] Optimizing JPEG quality to fit the 46 MB limit including metadata.")
                temp_jpg_path.write_bytes(limit_jpeg_bytes(temp_jpg_path.read_bytes(), MAX_JPEG_BYTES))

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
            if not (isinstance(load_error, InterruptedError) and self.stop_event.is_set()):
                detail = safe_api_error(load_error, (online_upscale_options or {}).get("api_key"))
                self.log(f"   [!] Failed to load or process image file: {detail}")
            raise
 
    def gui_analyze_image_core(self, image_path, provider, api_key, model): 
        validate_api_key(api_key)
        try: 
            with metadata_preview(image_path) as img_rgb:
                buffer = io.BytesIO() 
                img_rgb.save(buffer, format="JPEG", quality=85) 
                img_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8") 
        except Image.DecompressionBombError:
            raise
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
            headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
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
        elif provider in ("OpenAI", "OpenAI ChatGPT"):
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
        else:
            raise APIError("Unknown metadata provider. / Neznámý poskytovatel metadat.")

        gemini = provider == "Google Gemini"
        for attempt in range(1, API_ATTEMPTS_PER_REQUEST + 1):
            if self.stop_event.is_set() or (gemini and not self.gemini_pacer.wait(self.stop_event)):
                return None
            delay = 5
            try:
                response = requests.post(endpoint, headers=headers, json=payload, timeout=40)
                if response.status_code == 429 and attempt < API_ATTEMPTS_PER_REQUEST:
                    delay = parse_retry_delay(response.text, response.headers, default=20)
                    self.log(self.t("log_rate_wait").format(
                        provider, int(round(delay)), attempt, API_ATTEMPTS_PER_REQUEST))
                check_api_response(response, provider)
                data = response.json()
                if gemini:
                    answer = gemini_answer(data)
                else:
                    choices = data.get("choices") or []
                    answer = choices[0].get("message", {}).get("content") if choices else None
                if answer:
                    return answer
                self.log(f"   [!] {provider} returned an empty response.")
                return None
            except APIError as exc:
                if not exc.retryable:
                    raise
                detail = str(exc)
            except (requests.RequestException, KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
                detail = safe_api_error(exc, api_key)
            self.log(f"   [!] {provider} ({attempt}/{API_ATTEMPTS_PER_REQUEST}): {detail}")
            if attempt == API_ATTEMPTS_PER_REQUEST:
                # The per-request budget is exhausted. Do not retry the whole
                # file another three times on top of it.
                raise APIError(detail)
            if not self._pause(delay):
                return None

    def gui_write_metadata(self, image_path, raw_data): 
        try: 
            title, description, keywords = parse_metadata_response(raw_data)
            if not keywords: 
                self.log("   [!] No keywords found in AI response — metadata skipped.") 
                return None
            write_embedded_metadata(image_path, **stock_tags(title, description, keywords))
            self.log("   [OK] Metadata written via ExifTool.")
            return {
                "filename": str(image_path),
                "title": title,
                "description": description,
                "keywords": list(keywords),
            }
        except Exception as ex: 
            self.log(f"   [!] ExifTool error: {ex}")
            return None
 
    def request_stop(self):
        if not self.processing or self.stop_event.is_set():
            return
        self.stop_event.set()
        self.workspace.stop.configure(state="disabled")
        self.log(self.t("log_stop_requested"))

    def _pause(self, seconds):
        """Sleep that ends early when Stop is pressed. Returns False if stopped."""
        return not self.stop_event.wait(max(0.0, float(seconds)))

    def reset_ui(self, success=False): 
        def finish():
            self.processing = False
            self.workspace.finished(success)
        self.run_on_ui(finish)

    def start_photo_trends_thread(self): 
        if self.running_trends:
            return
        provider = self.ai_provider.get()
        api_key = self._provider_key(provider)
        if not api_key: 
            messagebox.showerror( 
                "Error", "Missing API key in SETTINGS section." 
            ) 
            return 
 
        model = self.model_name.get()
        if model in ("Custom model...", "Vlastní model..."):
            model = self.trend_custom_model.get().strip()
            if not model:
                messagebox.showerror("MicrostockForge", self.t("msg_error_custom_model"))
                return
        self.running_trends = True
        self.trends_stop.clear()
        self.trends_message = "btn_working"
        self.trends_empty_hint.configure(text=self.t(self.trends_message))
        self.photo_start_btn.configure(state="disabled", text=self.t("btn_working"))
        self.photo_export_btn.configure(state="disabled")
        self.set_photo_progress(0.1) 
 
        def _clear_table(): 
            for item in self.tree.get_children(): 
                self.tree.delete(item) 
            self.trends_empty_hint.grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.run_on_ui(_clear_table) 
 
        options = {
            "api_key": api_key, "model": model, "provider": provider,
        }
        threading.Thread(
            target=self.photo_trends_worker, args=(options,), daemon=True
        ).start() 
 
    def photo_trends_worker(self, options): 
        api_key = options["api_key"]
        final_model = options["model"]
        provider = options["provider"]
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
 
        gemini = provider == "Google Gemini"
        if gemini:
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{final_model}:generateContent"
            headers = {"x-goog-api-key": api_key}
            payload = {"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"responseMimeType": "application/json"}}
        else:
            endpoint = "https://api.openai.com/v1/chat/completions"
            headers = {"Authorization": f"Bearer {api_key}"}
            payload = {"model": final_model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2}

        rows = []
        message = "trends_failed"
        for attempt in range(3):
            delay = 3
            try:
                validate_api_key(api_key)
                self.set_photo_progress(0.3 + attempt * 0.1)
                if gemini and not self.gemini_pacer.wait(self.trends_stop):
                    return
                response = interruptible_request(self.trends_stop, requests.post, endpoint,
                                                headers=headers, json=payload, timeout=60)
                if response.status_code == 200:
                    data = response.json()
                    if gemini:
                        answer = gemini_answer(data)
                    else:
                        choices = data.get("choices") or []
                        answer = choices[0].get("message", {}).get("content") if choices else ""
                    rows = parse_trend_rows(answer)
                    message = "trends_invalid"
                    break
                if response.status_code == 429:
                    delay = parse_retry_delay(response.text, response.headers)
                check_api_response(response, provider)
            except InterruptedError:
                return
            except APIError as exc:
                self.log(f"[!] {exc}")
                if not exc.retryable:
                    break
            except (requests.RequestException, KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
                self.log(f"[!] Trends request failed ({attempt + 1}/3): {safe_api_error(exc, api_key)}")
            if attempt < 2 and self.trends_stop.wait(delay):
                return

        def finish():
            self.running_trends = False
            self.set_photo_progress(1)
            self.photo_start_btn.configure(state="normal", text=self.t("btn_scan_market"))
            self.photo_export_btn.configure(state="normal" if rows else "disabled")
            if rows:
                self.trends_empty_hint.grid_remove()
                for platform, phrase in rows:
                    self.tree.insert("", "end", values=(platform, phrase))
            else:
                self.trends_message = message
                self.trends_empty_hint.configure(text=self.t(message))
        self.run_on_ui(finish)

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
 
        txt_path = Path(target_dir) / f"trendy_fotobank_{time.strftime('%Y-%m-%d_%H-%M-%S')}.txt"
 
        try: 
            with tempfile.TemporaryDirectory(dir=target_dir, prefix=".trends-") as work:
                staged = Path(work) / "trends.txt"
                lines = []
                header_text = "AI-GENERATED MICROSTOCK IDEAS (NOT LIVE MARKET DATA) - Exported: " if self.language.get() == "English" else "NÁPADY AI PRO FOTOBANKY (NEJDE O ŽIVÁ TRŽNÍ DATA) - Exportováno: "
                lines.append(f"{header_text}{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                lines.append("=" * 75 + "\n\n")
 
                current_platform = "" 
                for item in items: 
                    values = self.tree.item(item, "values") 
                    plat, phrase = values[0], values[1] 
 
                    if plat != current_platform: 
                        current_platform = plat 
                        lines.append(f"\n--- {current_platform.upper()} ---\n")
 
                    lines.append(f"  • {phrase}\n")
                staged.write_text("".join(lines), encoding="utf-8")
                txt_path = publish_unique(staged, txt_path)
 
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

