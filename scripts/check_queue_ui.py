"""Explicit GUI smoke test using real JPG metadata I/O and an inert AI response.

Run with the installed application environment and a desktop (or Xvfb).
Does not read or write the user's settings or call an online provider.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from tkinter import messagebox

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageGrab
from app import FinalStockAIEnhancerApp
from microstock_utils import read_embedded_metadata


class TestApp(FinalStockAIEnhancerApp):
    def load_config(self):
        pass

    def save_config(self, *_args):
        pass


def pump(app, until, timeout=30):
    deadline = time.monotonic() + timeout
    while not until():
        app.update()
        if time.monotonic() > deadline:
            raise TimeoutError("GUI task did not finish")
        time.sleep(0.03)
    app.update()


def main():
    def unexpected_dialog(*args, **kwargs):
        raise AssertionError(f"Unexpected GUI dialog: {args}")
    messagebox.showerror = unexpected_dialog
    messagebox.askyesno = unexpected_dialog
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshot")
    parser.add_argument("--language", choices=["English", "Čeština"], default="Čeština")
    parser.add_argument("--appearance", choices=["Light", "Dark"], default="Dark")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="microstockforge-ui-") as directory:
        folder = Path(directory)
        for name, color in (("blue.jpg", "royalblue"), ("green.jpg", "seagreen")):
            Image.new("RGB", (640, 480), color).save(folder / name)
        app = TestApp()
        original_stdout = sys.__stdout__
        try:
            import customtkinter as ctk
            ctk.set_appearance_mode(args.appearance)
            app.language.set(args.language)
            app.select_page("2")
            app.selected_folder.set(directory)
            app.metadata_mode.set("Offline")
            app.offline_metadata_generator = SimpleNamespace(
                release=lambda: None,
                analyze=lambda *a: json.dumps({"title": "Color background", "description": "Simple colored background",
                                              "keywords": ["background", "color", "abstract"]}),
            )
            app.open_queue_window()
            window = app.queue_window
            pump(app, lambda: window._show_after is None and window.focus_displayof() is not None
                 and window.focus_displayof().winfo_toplevel() == window)
            assert not str(window.transient())
            window.withdraw()
            app.open_queue_window()
            assert app.queue_window is window
            pump(app, lambda: window._show_after is None and window.winfo_viewable()
                 and window.focus_displayof() is not None
                 and window.focus_displayof().winfo_toplevel() == window)
            pump(app, lambda: len(window.tree.get_children()) == 2)
            ids = window.tree.get_children()
            # Exercise actual gallery clicks, Ctrl-toggle and Shift-range selection.
            gallery = window.tree
            app.update()
            assert all(gallery.cache.get(ident) is not None for ident in ids), "Missing thumbnails"
            x, y = gallery.cell_width // 2, gallery.cell_height // 2
            gallery.event_generate("<Button-1>", x=x, y=y)
            app.update()
            assert gallery.selection() == (ids[0],)
            gallery.event_generate("<Button-1>", x=x + gallery.cell_width, y=y, state=4)
            app.update()
            assert gallery.selection() == ids
            gallery.event_generate("<Button-1>", x=x + gallery.cell_width, y=y, state=4)
            app.update()
            assert gallery.selection() == (ids[0],)
            gallery.event_generate("<Button-1>", x=x, y=y)
            gallery.event_generate("<Button-1>", x=x + gallery.cell_width, y=y, state=1)
            app.update()
            assert gallery.selection() == ids
            assert all(i["metadata"] is None for i in app.batch_queue.data["items"])
            window.tree.selection_set(ids[0])
            window.generate_selected()
            pump(app, lambda: not app.processing)
            assert app.batch_queue.data["items"][0]["done"]
            assert not app.batch_queue.data["items"][1]["done"]
            app.select_page("3")
            app.open_queue_window()
            complete_ids = window.tree.get_children()
            window.tree.selection_set(complete_ids[0])
            window.select()
            assert window.title_field.get() == "Color background"
            assert not app.batch_queue.data["items"][1]["metadata"]
            window.title_field.delete(0, "end")
            window.title_field.insert(0, "Edited in Complete")
            window.save()
            app.select_page("2")
            app.open_queue_window()
            window.tree.selection_set(ids[0])
            window.select()
            assert window.title_field.get() == "Edited in Complete"
            window.tree.selection_set(ids[1])
            window.select()
            window.title_field.insert(0, "Manual background")
            window.description.insert("1.0", "Written without AI")
            window.keywords.insert("1.0", "manual, background")
            window.save()
            window.export(selected=True)
            pump(app, lambda: not window.exporting)
            assert app.batch_queue.data["items"][0]["status"] == "review"
            assert app.batch_queue.data["items"][1]["status"] == "exported"
            for csv in (folder / "JPG").glob("*.csv"):
                assert "blue.jpg" not in csv.read_text()
                assert "green.jpg" in csv.read_text()
            window.select_all()
            assert len(window.tree.selection()) == 2
            pump(app, lambda: len(window.tree.get_children()) == 2)
            assert window.tree.winfo_height() >= 80, "Queue table collapsed"
            assert window.notice.winfo_y() + window.notice.winfo_height() <= window.winfo_height(), "Bottom controls clipped"
            ids = window.tree.get_children()

            window.tree.selection_set(ids[0])
            window.select()
            window.title_field.delete(0, "end")
            window.title_field.insert(0, "Edited background")
            window.keywords.mark_set("insert", "2.0")
            window.move_word(-1)
            window.save()
            assert app.batch_queue.data["items"][0]["metadata"]["keywords"][0] == "color"
            window.tree.selection_set(ids)
            window.save(keywords_only=True)
            assert app.batch_queue.data["items"][1]["metadata"]["title"] == "Manual background"
            window.export()
            pump(app, lambda: not window.exporting)
            assert window.notice.cget("text").startswith(("Exported:", "Exportováno:")), window.notice.cget("text")
            assert len(list((folder / "JPG").glob("*.csv"))) == 4
            first = app.batch_queue.data["items"][0]
            _, iptc, _ = read_embedded_metadata(first["output"])
            assert iptc["Iptc.Application2.ObjectName"] == "Edited background", iptc
            window.select_all()
            messagebox.askyesno = lambda *args, **kwargs: True
            try:
                window.generate_selected()
                pump(app, lambda: not app.processing)
            finally:
                messagebox.askyesno = unexpected_dialog
            assert all(i["metadata"]["title"] == "Color background" for i in app.batch_queue.data["items"])
            # Main Start must not open the editor. Upscale must not create a batch.
            window.destroy()
            app.queue_window = None
            app.select_page("1")
            app.upscale_mode.set("Offline")
            app._load_upscale_engines = lambda *a: (None, None)
            original_prepare = app.gui_process_image_ai
            app.gui_process_image_ai = lambda source, *a, **kw: source
            batches_before = set((folder / ".microstockforge").glob("*.json"))
            app.start_processing_thread()
            pump(app, lambda: not app.processing)
            assert set((folder / ".microstockforge").glob("*.json")) == batches_before
            assert app.queue_window is None
            app.gui_process_image_ai = original_prepare
            app.select_page("2")
            app.start_processing_thread()
            pump(app, lambda: not app.processing)
            assert app.queue_window is None
            app.open_queue_window()
            window = app.queue_window
            job_path = app.batch_queue.path
            window.load(job_path)
            pump(app, lambda: len(window.tree.get_children()) == 2)
            window.tree.selection_set(window.tree.get_children()[0])
            window.select()
            # A selection changed while busy must be reflected before Apply edits.
            ids = window.tree.get_children()
            app.batch_queue.edit([ids[0]], "Title A", "Description A", "alpha")
            app.batch_queue.edit([ids[1]], "Title B", "Description B", "beta")
            for busy_attribute in ("processing", "exporting"):
                window.tree.selection_set(ids[0])
                window.sync()
                window.select()
                owner = app if busy_attribute == "processing" else window
                setattr(owner, busy_attribute, True)
                window.sync()
                window.tree.selection_set(ids[1])
                app.update()
                setattr(owner, busy_attribute, False)
                window.sync()
                assert window.title_field.get() == "Title B", "Editor shows another image's metadata"
                window.save()
                assert app.batch_queue.data["items"][1]["metadata"]["title"] == "Title B"
            # Simulate Tk's nested event loop while the discard prompt is open.
            window.tree.selection_set(ids[0])
            window.select()
            window.title_field.delete(0, "end")
            window.title_field.insert(0, "Unsaved draft")
            prompts = []
            def reject_discard(*args, **kwargs):
                prompts.append(1)
                assert len(prompts) == 1, "Reentrant discard prompt"
                window.sync()
                window.select()
                app.update()
                return False
            messagebox.askyesno = reject_discard
            window.tree.selection_set(ids[1])
            window.select()
            app.update()
            assert len(prompts) == 1
            assert window.title_field.get() == "Unsaved draft"
            assert window.tree.selection() == (ids[0],)
            messagebox.askyesno = lambda *a, **kw: True
            window.tree.selection_set(ids[1])
            window.select()
            messagebox.askyesno = unexpected_dialog
            assert window.title_field.get() == "Title B"
            assert window.selection_label.cget("text").endswith("1")
            ctk.set_appearance_mode("Light" if args.appearance == "Dark" else "Dark")
            window.sync()
            assert window.tree.dark == (ctk.get_appearance_mode() == "Dark")
            ctk.set_appearance_mode(args.appearance)
            window.load(app.batch_queue.path)
            assert window.title_field.get() == ""
            assert window.loaded_id is None and window.preview_image is None
            assert app.batch_queue.path.name in window.summary.cget("text")
            window.destroy()
            app.queue_window = None
            app.processing = True
            before = app.batch_queue.snapshot()
            app.open_queue_window()
            window = app.queue_window
            assert window is not None, "Cannot reopen progress while processing"
            window.sync()
            assert window.stop_button.cget("state") == "normal"
            assert app.batch_queue.snapshot() == before
            app.processing = False
            window.sync()
            window.tree.selection_set(window.tree.get_children()[0])
            window.select()
            if args.compact:
                window.geometry("850x620")
            window.lift()
            for _ in range(15):
                app.update()
                time.sleep(0.05)
            assert window.tree.winfo_height() >= 80
            for control in window.buttons + [window.notice, window.title_field, window.description, window.keywords]:
                assert control.winfo_rootx() + control.winfo_width() <= window.winfo_rootx() + window.winfo_width(), "Control clipped horizontally"
                assert control.winfo_rooty() + control.winfo_height() <= window.winfo_rooty() + window.winfo_height(), "Control clipped vertically"
            if args.screenshot:
                x, y = window.winfo_rootx(), window.winfo_rooty()
                ImageGrab.grab(bbox=(x, y, x + window.winfo_width(), y + window.winfo_height())).save(args.screenshot)
            print("GUI SMOKE OK: batch, review, bulk keywords, JPG metadata, CSV and reopening", file=original_stdout, flush=True)
        finally:
            sys.stdout = original_stdout
            app.destroy()


if __name__ == "__main__":
    main()
