"""Exercise the real v3 Windows UI with disposable photos and isolated settings."""
import argparse
import csv
import json
import sys
import tempfile
import threading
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
from studio_library import open_library
from batch_queue import fingerprint
from embedded_metadata import run_tool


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


def check_ai_controls(window, folder):
    window.select_page("settings")
    wait(window, window.lbl_trend_provider.winfo_ismapped, timeout=5)
    assert window.lbl_platform.cget("text") == window.t("lbl_platform")
    assert window.lbl_trend_provider.cget("text") == window.t("lbl_trend_provider")
    window.ai_provider.set("Google Gemini")
    window.on_provider_change("Google Gemini")
    window.model_name.set("Custom model...")
    window.trend_custom_model.set("gemini-test")
    window.show_provider_key("OpenAI ChatGPT")
    assert window.ai_provider.get() == "Google Gemini"
    for provider in ("OpenAI ChatGPT", "Google Gemini"):
        window.ai_provider.set(provider)
        window.on_provider_change(provider)
    assert (window.model_name.get(), window.trend_custom_model.get()) == ("Custom model...", "gemini-test")
    window.google_api_key.set("local-test")
    window.select_page("photo_trends")
    submitted, release = threading.Event(), threading.Event()

    def trends(*_args, **kwargs):
        assert kwargs["json"]["generationConfig"]["responseMimeType"] == "application/json"
        submitted.set()
        release.wait(5)
        response = Mock(status_code=200)
        response.json.return_value = {"candidates": [{"content": {"parts": [
            {"thought": True, "text": "Draft"}, {"text": '[{"platform":"Adobe","phrase":"coffee"}]'}]}}]}
        return response

    with patch.object(app.requests, "post", side_effect=trends):
        window.photo_start_btn.invoke()
        wait(window, submitted.is_set)
        window.select_page("workspace")
        assert not window.workspace.busy
        window.select_page("photo_trends")
        assert window.current_page == "photo_trends"
        release.set()
        wait(window, lambda: not window.running_trends)
        row, = window.tree.get_children()
        assert tuple(window.tree.item(row, "values")) == ("Adobe", "coffee")

    invalid = Mock(status_code=200)
    invalid.json.return_value = {"candidates": []}
    with patch.object(app.requests, "post", return_value=invalid), patch.object(window.gemini_pacer, "wait", return_value=True):
        window.photo_start_btn.invoke()
        wait(window, lambda: not window.running_trends)
        assert not window.tree.get_children()
        assert window.photo_export_btn.cget("state") == "disabled"

    window.select_page("generate_images")
    window.image_mode.set("Online")
    window.image_online_provider.set("OpenAI")
    window.openai_api_key.set("local-test")
    window.image_prompt_text.insert("1.0", "Test cancellation")
    output = folder / "cancelled-generation"
    window.image_output_folder.set(str(output))
    window.image_count.set("3")
    submitted.clear()
    release.clear()

    def generate(**_kwargs):
        submitted.set()
        release.wait(5)
        return Image.new("RGB", (32, 32))

    with patch.object(app, "generate_online_image", side_effect=generate) as generate_request:
        try:
            window.image_generate_button.invoke()
            wait(window, submitted.is_set)
            window.image_generate_button.invoke()
            assert window.generating_images
            assert window.image_generation_status.cget("text") == window.t("generation_finishing_online")
            window.select_page("workspace")
            assert window.current_page == "workspace" and window.workspace.busy
            assert not window.workspace.tree.enabled
            window.select_page("generate_images")
            release.set()
            wait(window, lambda: not window.generating_images)
            saved, = output.glob("*.jpg")
            assert generate_request.call_count == 1
            summary = window.t("generation_partial").format(1, 3, saved)
            assert window.image_generation_status.cget("text") == summary
            assert summary in window.activity_lines
            assert window.generated_preview_image is not None
        finally:
            release.set()
    window.select_page("workspace")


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


def check_link_recovery(window, folder):
    library = folder.parent / "Link recovery"
    library.mkdir()
    source = folder / "Americano.jpg"
    obsolete = folder.parent / "deleted.jpg"
    job = open_library(library, {".jpg"})
    job.data["unavailable_link_items"] = [
        {"source": str(source), "fingerprint": fingerprint(source),
         "manual": False, "metadata": {"title": "Recovered AI title", "description": "", "keywords": ["coffee"]}},
        {"source": str(obsolete), "fingerprint": [1, 1], "manual": True,
         "draft": {"title": "Obsolete", "description": "", "keywords": []}},
    ]
    job.save()
    workspace = window.workspace
    workspace.open_folder(library)
    wait(window, lambda: not workspace.loading)
    assert workspace.links_btn.winfo_ismapped()
    workspace.links_btn.invoke()
    window.update()
    dialog = window.grab_current()
    controls = [widget for frame in dialog.winfo_children() for widget in frame.winfo_children()]
    import_copy = next(w for w in controls if isinstance(w, app.ctk.CTkButton)
                       and w.cget("text") == workspace.tr("Importovat kopii", "Import copy"))
    import_copy.invoke()
    wait(window, lambda: not workspace.loading and bool(workspace.edit_ids))
    assert workspace.fields[0].get() == "Recovered AI title"
    assert (library / source.name).read_bytes() == source.read_bytes()
    assert workspace.links_btn.winfo_ismapped()
    workspace.links_btn.invoke()
    window.update()
    dialog = window.grab_current()
    controls = [widget for frame in dialog.winfo_children() for widget in frame.winfo_children()]
    dismiss_btn = next(w for w in controls if isinstance(w, app.ctk.CTkButton)
                       and w.cget("text") == workspace.tr("Odebrat ze seznamu", "Dismiss"))
    with patch.object(messagebox, "askyesno", return_value=False) as confirm:
        dismiss_btn.invoke()
    assert obsolete.name in confirm.call_args.args[1]
    assert confirm.call_args.kwargs["default"] == messagebox.NO
    assert window.grab_current() == dialog
    saved = json.loads(window.batch_queue.path.read_text(encoding="utf-8"))
    assert saved["unavailable_link_items"][0]["draft"]["title"] == "Obsolete"
    with patch.object(messagebox, "askyesno", return_value=True) as confirm:
        dismiss_btn.invoke()
    confirm.assert_called_once()
    wait(window, lambda: not workspace.loading)
    assert not workspace.links_btn.winfo_ismapped()
    workspace.export_btn.invoke()
    wait(window, lambda: not window.review_exporting)
    assert len(list((library / "JPG-v3").glob("*.csv"))) == 2


def check_async_previews(window):
    workspace = window.workspace
    tree = workspace.tree
    first, second = tree.get_children()[:2]
    wait(window, lambda: not tree.requests and not tree.previews)
    ui_thread = threading.get_ident()
    release = threading.Event()
    started = threading.Event()
    real_preview = tree.preview_image

    def decode(path, size):
        assert threading.get_ident() != ui_thread
        if Path(path).name == Path(workspace.rows[first]["source"]).name:
            started.set()
            if not release.wait(5):
                raise TimeoutError("Preview blocked the interface")
            return Image.new("RGB", (4, 4), "red")
        return real_preview(path, size)

    with patch.object(tree, "preview_image", side_effect=decode):
        try:
            workspace.show_preview()
            wait(window, started.is_set)
            workspace.open_preview()
            popup, = [w for w in window.winfo_children() if isinstance(w, app.ctk.CTkToplevel)]
            popup.destroy()
            tree.selection_set(second)
            wait(window, lambda: workspace.edit_ids == (second,))
        finally:
            release.set()
        wait(window, lambda: not tree.previews)
        assert workspace.preview_photo.cget("light_image").size != (4, 4)
    # Restore the real decoder before requesting the photo used in release screenshots.
    tree.selection_set(first)
    wait(window, lambda: workspace.edit_ids == (first,) and not tree.previews)
    assert workspace.preview_photo.cget("light_image").size != (4, 4)


def check_charset_choice(window, folder):
    library = folder.parent / "IPTC"
    library.mkdir()
    photo = library / "old.jpg"
    Image.new("RGB", (20, 20)).save(photo)
    run_tool(["-overwrite_original", "-charset", "IPTC=Latin2", "-IPTC:ObjectName=Plzeň", "-IPTC:Keywords=city",
              str(photo)])
    w = window.workspace
    w.open_folder(library)
    wait(window, lambda: not w.loading and w.charset_btn.winfo_ismapped())
    w.charset_btn.invoke()
    window.update()
    dialog = window.grab_current()
    choose = next(widget for widget in dialog.winfo_children() if isinstance(widget, app.ctk.CTkButton)
                  and widget.cget("text") == "Windows-1250")
    choose.invoke()
    wait(window, lambda: not w.loading and w.fields[0].get() == "Plzeň")
    assert not w.charset_btn.winfo_ismapped()


def check_filtered_and_partial_export(window, folder):
    library = folder.parent / "Export selection"
    library.mkdir()
    for name in ("blocked.jpg", "ready.jpg"):
        Image.new("RGB", (32, 24)).save(library / name)
    write_embedded_metadata(library / "blocked.jpg", xmp_data={"Xmp.dc.title": "Apple", "Xmp.dc.subject": ["apple"]})
    workspace = window.workspace
    workspace.open_folder(library)
    wait(window, lambda: not workspace.loading and bool(workspace.edit_ids))
    blocked, ready = workspace.tree.get_children()
    workspace.filter.set(workspace.filter_values[1])
    workspace.filter_changed(workspace.filter.get())
    workspace.tree.selection_set((ready,))
    window.update()
    workspace.fields[0].insert(0, "Pear")
    workspace.fields[2].insert("1.0", "pear, fruit")
    output = library / "JPG-v3"
    with patch.object(messagebox, "askyesnocancel", return_value=None):
        workspace.export_btn.invoke()
    assert workspace.dirty and not output.exists()
    with patch.object(messagebox, "askyesnocancel", return_value=True):
        workspace.export_btn.invoke()
    wait(window, lambda: not window.review_exporting)
    assert not workspace.tree.get_children()
    assert workspace.notice.cget("text") == workspace.tr("Exportováno 1/1 do JPG-v3", "Exported 1/1 to JPG-v3")
    assert read_embedded_metadata(output / "ready.jpg")[1]["Iptc.Application2.ObjectName"] == "Pear"
    first_csv = set(output.glob("*.csv"))
    assert len(first_csv) == 2

    workspace.filter.set(workspace.filter_values[0])
    workspace.filter_changed(workspace.filter.get())
    workspace.tree.selection_set((blocked,))
    window.update()
    window.complete_upscale_mode.set("Offline")
    workspace.set_action("1")
    with patch.object(window, "_load_upscale_engines", side_effect=app.DeviceUnavailableError("MPS unavailable")):
        workspace.run_btn.invoke()
        wait(window, lambda: not window.processing)
    assert workspace.rows[blocked]["status"] == "failed" and workspace.rows[blocked]["metadata"]
    workspace.select_all()
    window.update()
    with patch.object(messagebox, "showerror") as report:
        workspace.export_btn.invoke()
        wait(window, lambda: not window.review_exporting)
    report.assert_called_once()
    assert "blocked.jpg: MPS unavailable" in report.call_args.args[1]
    assert workspace.notice.cget("text") == workspace.tr("Exportováno 1/2 do JPG-v3", "Exported 1/2 to JPG-v3")
    assert [p.name for p in output.glob("*.jpg")] == ["ready.jpg"]
    second_csv = set(output.glob("*.csv")) - first_csv
    assert len(second_csv) == 2
    for path in first_csv | second_csv:
        with path.open(encoding="utf-8", newline="") as stream:
            assert [row[0] for row in list(csv.reader(stream))[1:]] == ["ready.jpg"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--language", choices=("en", "cs"), default="cs")
    args = parser.parse_args()
    english = args.language == "en"
    import skimage
    data = Path(skimage.__file__).parent / "data"
    with tempfile.TemporaryDirectory() as base:
        folder = Path(base) / "Portfolio"
        folder.mkdir()
        for src, name in (
            ("coffee.png", "Americano"), ("astronaut.png", "Astronaut"), ("chelsea.png", "Chelsea"),
            ("camera.png", "Photographer" if english else "Fotograf"),
            ("hubble_deep_field.jpg", "Deep Space" if english else "Hluboký vesmír"),
            ("moon.png", "Moon" if english else "Měsíc"),
            ("rocket.jpg", "Rocket" if english else "Raketa"),
            ("motorcycle_left.png", "Workshop" if english else "Dílna"),
        ):
            with Image.open(data / src) as im:
                im.thumbnail((500, 360))
                im.convert("RGB").save(folder / (name + ".jpg"), quality=94)
        first = folder / "Americano.jpg"
        write_embedded_metadata(first, xmp_data={"Xmp.dc.title": "Espresso in a white cup",
                "Xmp.dc.description": "Fresh espresso in a ceramic cup beside a spoon.",
                "Xmp.dc.subject": ["espresso", "coffee", "cup", "caffeine", "drink"]})
        original = first.read_bytes()
        window = TestStudio()
        window.language.set("English" if english else "Čeština")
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
                check_async_previews(window)
                assert w.fields[0].get() == "Espresso in a white cup", w.fields[0].get()
                if args.preview:
                    args.preview.mkdir(parents=True, exist_ok=True)
                    wait(window, lambda: len(w.tree.cache) >= len(w.rows))
                    assert w.export_btn.cget("text") == ("Export selection" if english else "Exportovat výběr")
                    save_demo_preview(window, args.preview / ("Library.png" if english else "Knihovna.png"))
                ids = list(w.rows)
                w.tree._choose(ids[0], 0)
                window.update()
                w.fields[1].insert("1.0", "Unsaved edit ")
                with patch.object(messagebox, "askyesnocancel", return_value=None) as cancel:
                    w.tree._choose(ids[2], 0)
                    window.update()
                    assert w.tree.selection() == (ids[0],)
                    assert (w.tree.anchor_id, w.tree.focused_id) == (ids[0], ids[0])
                    w.search.set("no-match-for-this-query")
                    assert w.search.get() == "" and len(w.tree.get_children()) == len(ids)
                    assert cancel.call_count == 2
                    window.language.set("Čeština" if english else "English")
                    window.update()
                    assert w.dirty and cancel.call_count == 2
                    window.language.set("English" if english else "Čeština")
                w.clear_fields(w.baseline)
                w.tree._choose(ids[7], 0)
                window.update()
                w.fields[0].insert(0, "Saved on switch")
                w.fields[2].insert("1.0", "workshop, tools")
                with patch.object(messagebox, "askyesnocancel", return_value=True):
                    w.tree._choose(ids[0], 0)
                    window.update()
                assert w.tree.rows[ids[7]]["values"][1] == ("Ready to export" if english else "K exportu")
                assert w.edit_ids == (ids[0],)
                w.tree.selection_set(ids[:2])
                window.update()
                assert w.mixed_fields == {0, 1, 2}
                w.fields[2].insert("1.0", "accidental replacement")
                assert w.values()[2] == "" and not w.dirty
                w.replace_boxes[1].toggle()
                w.fields[1].insert("1.0", "Shared description")
                w.save_btn.invoke()
                assert w.rows[ids[0]]["metadata"]["title"] == "Espresso in a white cup"
                assert w.rows[ids[0]]["metadata"]["keywords"][0] == "espresso"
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
                    save_demo_preview(window, args.preview / ("Processing.png" if english else "Zpracovani.png"))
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
                author_label = "Author" if english else "Autor"
                assert f"{author_label}: {app.APP_AUTHOR}" in window.lbl_app_info.cget("text")
                window.select_page("settings")
                assert window.lbl_trend_provider.cget("text") == ("STOCK IDEAS PROVIDER" if english else "POSKYTOVATEL PRO TRENDY")
                assert window.lbl_platform.cget("text") == ("API KEY PROVIDER" if english else "POSKYTOVATEL API KLÍČE")
                window.language.set("English")
                window.update()
                assert w.export_btn.cget("text") == "Export selection"
                check_ai_controls(window, folder)
                window.language.set("English" if english else "Čeština")
                check_link_recovery(window, folder)
                check_charset_choice(window, folder)
                check_filtered_and_partial_export(window, folder)
                assert not errors, errors
            print("PASS: folder, editor, partial batch changes, drafts, filter, export, selection-scoped AI, navigation, language"
                  + (", real CUDA upscale + metadata" if args.gpu else ""), file=sys.__stdout__)
        finally:
            if w.lock is not None:
                w.lock.release()
            sys.stdout = sys.__stdout__
            window.destroy()
            w.tree.workers.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()
