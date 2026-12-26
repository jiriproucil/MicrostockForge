"""Exercise the real v3 Windows UI with disposable photos and isolated settings."""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from tkinter import messagebox
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image, ImageGrab

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app
from microstock_utils import read_embedded_metadata, write_embedded_metadata


class TestStudio(app.FinalStockAIEnhancerApp):
    def load_config(self):
        pass

    def save_config(self, *_args):
        pass


def wait(window, predicate, timeout=90):
    deadline = time.monotonic() + timeout
    while not predicate():
        window.update()
        if time.monotonic() > deadline:
            raise TimeoutError("\n".join(window.activity_lines)[-1200:])
        time.sleep(.025)
    window.update()


def save_demo_preview(window, destination):
    """Capture just the test window, displaying only the sample folder's name."""
    window.workspace.path_label.configure(text="Portfolio")
    window.update_idletasks()
    if sys.platform == "win32":
        image = ImageGrab.grab(window=window.winfo_id())
    else:
        x, y = window.winfo_rootx(), window.winfo_rooty()
        image = ImageGrab.grab(bbox=(x, y, x + window.winfo_width(), y + window.winfo_height()))
    image.convert("RGB").save(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    import skimage
    data = Path(skimage.__file__).parent / "data"
    with tempfile.TemporaryDirectory() as base:
        folder = Path(base) / "Portfolio"
        folder.mkdir()
        for src, name in (("coffee.png", "Americano"), ("astronaut.png", "Astronaut"),
                          ("chelsea.png", "Chelsea"), ("camera.png", "Fotograf"),
                          ("hubble_deep_field.jpg", "Hluboký vesmír"), ("moon.png", "Měsíc"),
                          ("rocket.jpg", "Raketa"), ("motorcycle_left.png", "Dílna")):
            with Image.open(data / src) as im:
                im.thumbnail((500, 360))
                im.convert("RGB").save(folder / (name + ".jpg"), quality=94)
        first = folder / "Americano.jpg"
        write_embedded_metadata(first, xmp_data={"Xmp.dc.title": "Espresso in a white cup",
                "Xmp.dc.description": "Fresh espresso in a ceramic cup beside a spoon.",
                "Xmp.dc.subject": ["espresso", "coffee", "cup", "caffeine", "drink"]})
        original = first.read_bytes()
        window = TestStudio()
        w = window.workspace
        def unexpected(*args, **_):
            raise AssertionError(args)
        errors = []
        window.report_callback_exception = lambda cls, exc, tb: errors.append(exc)
        try:
            with patch.object(messagebox, "showerror", side_effect=unexpected), patch.object(
                    messagebox, "askyesno", return_value=True):
                w.open_folder(folder)
                wait(window, lambda: not w.loading and bool(w.edit_ids))
                assert len(w.rows) == 8
                assert w.fields[0].get() == "Espresso in a white cup", w.fields[0].get()
                if args.preview:
                    args.preview.mkdir(parents=True, exist_ok=True)
                    wait(window, lambda: len(w.tree.cache) >= len(w.rows))
                    save_demo_preview(window, args.preview / "Knihovna.png")
                ids = list(w.rows)
                w.tree.selection_set(ids[:2])
                window.update()
                w.fields[1].insert("1.0", "Shared description")
                w.save_btn.invoke()
                assert w.rows[ids[0]]["metadata"]["title"] == "Espresso in a white cup"
                assert w.rows[ids[1]]["draft"]["description"] == "Shared description"
                w.tree.selection_set(ids[:1])
                window.update()
                w.export_btn.invoke()
                wait(window, lambda: not window.review_exporting)
                out = Path(w.rows[ids[0]]["output"])
                assert read_embedded_metadata(out)[1]["Iptc.Application2.Caption"] == "Shared description"
                assert len(list(out.parent.glob("*.csv"))) == 2
                w.reload()
                wait(window, lambda: not w.loading and bool(w.edit_ids))
                assert w.rows[ids[1]]["draft"]["description"] == "Shared description"
                w.search.set("Chelsea")
                assert len(w.tree.get_children()) == 1
                w.search.set("")
                w.tree.selection_set(ids[2:3])
                window.update()
                window.complete_metadata_mode.set("Offline")
                window.update_complete_model_lists()
                window.offline_metadata_generator = SimpleNamespace(release=lambda: None, analyze=lambda *_: json.dumps(
                    {"title": "Test generated title", "description": "Generated description", "keywords": ["test"]}))
                w.set_action("2")
                w.run_btn.invoke()
                wait(window, lambda: not window.processing)
                assert w.rows[ids[2]]["metadata"]["title"] == "Test generated title", "\n".join(window.activity_lines)
                assert w.rows[ids[1]]["metadata"] is None
                window.complete_metadata_mode.set("Online")
                window.update_complete_model_lists()
                window.complete_metadata_model.set("OpenAI | gpt-4o-mini")
                window.openai_api_key.set("local-test-key")
                response = Mock(status_code=200)
                response.json.return_value = {"choices": [{"message": {"content": json.dumps(
                    {"title": "Online test", "description": "", "keywords": ["test"]})}}]}
                w.set_action("2")
                with patch.object(app.requests, "post", return_value=response) as post:
                    w.run_btn.invoke()
                    wait(window, lambda: not window.processing)
                assert post.call_count == 1
                assert w.rows[ids[2]]["metadata"]["title"] == "Online test"
                assert "local-test-key" not in window.batch_queue.path.read_text("utf-8")
                window.complete_metadata_mode.set("Offline")
                window.update_complete_model_lists()
                window.complete_upscale_mode.set("Offline")
                window.complete_upscale_model.set("RealESRGAN_x2plus")
                window.face_fix_weight.set(0)
                w.set_action("3")
                window.update()
                if args.preview:
                    save_demo_preview(window, args.preview / "Zpracovani.png")
                if args.gpu:
                    w.tree.selection_set(ids[3:4])
                    window.update()
                    w.run_btn.invoke()
                    wait(window, lambda: not window.processing, timeout=240)
                    row = w.rows[ids[3]]
                    assert row["metadata"]["title"] == "Test generated title", "\n".join(window.activity_lines)
                    with Image.open(row["source"]) as src, Image.open(row["output"]) as scaled:
                        assert scaled.size == tuple(v * 2 for v in src.size)
                    assert "cuda" in "\n".join(window.activity_lines).lower()
                    with patch.object(window, "_load_upscale_engines", side_effect=AssertionError("repeated upscale")):
                        w.set_action("1")
                        w.run_btn.invoke()
                        wait(window, lambda: not window.processing)
                        assert w.rows[ids[3]]["output"] == row["output"]
                def create_source(**kwargs):
                    target = Path(kwargs["output_dir"]) / "generated.jpg"
                    Image.new("RGB", (32, 32), "red").save(target)
                    return [target]
                window.image_generator = SimpleNamespace(generate=create_source, release=lambda: None)
                window.complete_create_enabled.set(True)
                window.complete_create_prompt.set("Red background")
                window.complete_upscale_enabled.set(False)
                w.tree.selection_set(())
                window.update()
                w.set_action("3")
                w.run_btn.invoke()
                wait(window, lambda: not window.processing)
                created = next(i for i in w.rows.values() if Path(i["source"]).name == "generated.jpg")
                assert created["metadata"]["title"] == "Test generated title"
                assert w.rows[ids[1]]["draft"]["description"] == "Shared description"
                assert first.read_bytes() == original and not (folder / ".microstockforge").exists()
                for page in ("settings", "generate_images", "photo_trends", "about", "workspace"):
                    window.select_page(page)
                    window.update()
                    assert window.current_page == page
                window.language.set("English")
                window.update()
                assert w.export_btn.cget("text") == "Export selection"
                assert not errors, errors
            print("PASS: folder, editor, partial batch changes, drafts, filter, export, selection-scoped AI, navigation, language"
                  + (", real CUDA upscale + metadata" if args.gpu else ""), file=sys.__stdout__)
        finally:
            if w.lock is not None:
                w.lock.release()
            sys.stdout = sys.__stdout__
            window.destroy()


if __name__ == "__main__":
    main()
