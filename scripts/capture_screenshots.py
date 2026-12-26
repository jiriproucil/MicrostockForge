"""Capture the real Tk GUI without downloading AI weights or using API keys.

Run under Xvfb on Linux. Only inference imports are replaced with inert modules;
all widgets, translations, layout and defaults come from the unchanged app.py.
This is a UI documentation check, not an inference or GPU compatibility test.
"""
import importlib
import sys
import time
import types
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def install_inert_inference_imports():
    for name in (
        "torch", "torchvision", "torchvision.transforms", "pyexiv2",
        "realesrgan", "basicsr", "basicsr.archs",
        "basicsr.archs.rrdbnet_arch", "basicsr.archs.srvgg_arch", "gfpgan",
    ):
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
    sys.modules["torchvision.transforms"].functional = types.ModuleType("functional")
    for module, symbol in (
        ("realesrgan", "RealESRGANer"),
        ("basicsr.archs.rrdbnet_arch", "RRDBNet"),
        ("basicsr.archs.srvgg_arch", "SRVGGNetCompact"),
        ("gfpgan", "GFPGANer"),
    ):
        setattr(sys.modules[module], symbol, type(symbol, (), {}))


def main():
    install_inert_inference_imports()
    import customtkinter as ctk
    from PIL import ImageGrab, Image
    from batch_queue import BatchQueue, clean_metadata
    from queue_ui import QueueWindow
    application = importlib.import_module("app")

    class DocumentationApp(application.FinalStockAIEnhancerApp):
        def load_config(self):
            pass

        def save_config(self, *_args):
            pass

    ctk.set_appearance_mode("Dark")
    ctk.set_widget_scaling(1)
    ctk.set_window_scaling(1)
    window = DocumentationApp()
    dpi = window._get_window_scaling()
    ctk.set_widget_scaling(1 / dpi)
    ctk.set_window_scaling(1 / dpi)
    window.geometry("1600x1200+0+0")
    pages = [
        ("1", "1_upscale"), ("2", "2_metadata"),
        ("3", "3_complete_process"), ("photo_trends", "4_trends"),
        ("settings", "5_settings"), ("about", "6_about"),
        ("generate_images", "7_ai_generate_image"),
    ]
    try:
        for language, directory in (("English", "EN"), ("Čeština", "CZ")):
            window.language.set(language)
            window.update_ui_language()
            output = ROOT / "screenshot" / directory
            output.mkdir(parents=True, exist_ok=True)
            for page, stem in pages:
                window.select_page(page)
                window.geometry("1600x1200+0+0")
                for _ in range(8):
                    window.update()
                    time.sleep(0.08)
                x, y = window.winfo_rootx(), window.winfo_rooty()
                image = ImageGrab.grab(
                    bbox=(x, y, x + window.winfo_width(), y + window.winfo_height())
                )
                image.save(output / (stem + ".png"))
                if directory == "CZ":
                    legacy_stem = {
                        "1_upscale": "1_zvetseni",
                        "3_complete_process": "3_kompletni_proces",
                        "4_trends": "4_trendy",
                        "5_settings": "5_nastaveni",
                        "6_about": "6_o_programu",
                    }.get(stem)
                    if legacy_stem:
                        image.save(output / (legacy_stem + ".png"))
                print(f"Captured {directory}/{stem}.png", flush=True)
            with tempfile.TemporaryDirectory(prefix="microstockforge-demo-") as folder:
                paths = []
                for name, color in (("blue-background.jpg", "royalblue"), ("green-background.jpg", "seagreen")):
                    path = Path(folder) / name
                    Image.new("RGB", (640, 480), color).save(path)
                    paths.append(path)
                job = BatchQueue.create(folder, {}, paths)
                for state in job.states():
                    output = Path(folder) / "JPG" / state["source"].name
                    output.parent.mkdir(exist_ok=True)
                    output.write_bytes(state["source"].read_bytes())
                    job.update(state, output=output, done=True, status="review",
                               metadata=clean_metadata("Minimal color background", "Simple background with space for text.",
                                                       "background, color, minimal, texture, design"))
                window.batch_queue = job
                queue = QueueWindow(window)
                for _ in range(12):
                    window.update()
                    time.sleep(0.08)
                queue.tree.selection_set(queue.tree.get_children()[0])
                queue.select()
                queue.lift()
                window.update()
                time.sleep(0.2)
                x, y = queue.winfo_rootx(), queue.winfo_rooty()
                ImageGrab.grab(bbox=(x, y, x + queue.winfo_width(), y + queue.winfo_height())).save(ROOT / "screenshot" / directory / "8_queue.png")
                queue.destroy()
    finally:
        window.destroy()


if __name__ == "__main__":
    main()
