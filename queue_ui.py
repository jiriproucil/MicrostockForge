"""Batch progress, recovery and metadata review window."""
import threading
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image, ImageOps

from batch_queue import BatchQueue
from gallery_ui import ThumbnailGallery


class QueueWindow(ctk.CTkToplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self._discard_pending = False
        self._show_after = None
        self.title(self.tr("Images & metadata", "Obrázky a metadata"))
        # Tk reports screen dimensions in desktop coordinates on Windows;
        # dividing them by CTk's DPI scale again would shrink the table to zero.
        width = min(1140, self.winfo_screenwidth() - 80)
        height = min(800, self.winfo_screenheight() - 100)
        self.geometry(f"{width}x{height}+20+20")
        self.minsize(min(850, width), min(620, height))
        self.exporting = False
        self._forced_dirty, self._clean_content = False, None
        self.loaded_id = None
        self.loaded_metadata = None
        self.last_rows = None
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self.configure(fg_color=("#edf2f7", "#111827"))
        self.buttons = []
        muted = ("#526176", "#94a3b8")
        panel = ("#ffffff", "#1b2535")

        def button(parent, en, cz, command, primary=False, width=120):
            widget = ctk.CTkButton(parent, text=self.tr(en, cz), command=command,
                                  width=width, height=34, corner_radius=8,
                                  fg_color="#2563eb" if primary else ("#e2e8f0", "#303e53"),
                                  hover_color="#1d4ed8" if primary else ("#cbd5e1", "#40516b"),
                                  text_color="white" if primary else ("#172033", "#e2e8f0"))
            self.buttons.append(widget)
            return widget

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=(16, 10))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(header, text=self.tr("Images & metadata", "Obrázky a metadata"),
                     font=ctk.CTkFont(size=23, weight="bold"), anchor="w").grid(row=0, column=0, sticky="w")
        self.summary = ctk.CTkLabel(header, text="", anchor="w", text_color=muted)
        self.summary.grid(row=1, column=0, sticky="w")
        button(header, "Open batch…", "Otevřít dávku…", self.open_batch).grid(row=0, column=1, rowspan=2, padx=(12, 0))

        toolbar = ctk.CTkFrame(self, fg_color="transparent")
        toolbar.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 10))
        toolbar.grid_columnconfigure(1, weight=1)
        button(toolbar, "Select all", "Vybrat vše", self.select_all, width=105).grid(row=0, column=0)
        self.selection_label = ctk.CTkLabel(toolbar, text="", text_color=muted)
        self.selection_label.grid(row=0, column=1, sticky="w", padx=12)
        button(toolbar, "Resume", "Pokračovat", self.resume, width=105).grid(row=0, column=2, padx=5)
        button(toolbar, "Generate selected", "Generovat vybrané", self.generate_selected, primary=True,
               width=165).grid(row=0, column=3, padx=5)
        self.stop_button = ctk.CTkButton(toolbar, text="STOP", command=app.request_stop, width=65, height=34,
                                       corner_radius=8, fg_color=("#fee2e2", "#49232e"),
                                       hover_color=("#fecaca", "#713241"), text_color=("#b91c1c", "#fda4af"))
        self.stop_button.grid(row=0, column=4, padx=(5, 0))

        table = ctk.CTkFrame(self, fg_color=panel, corner_radius=12)
        table.grid(row=2, column=0, sticky="nsew", padx=20, pady=(0, 12))
        table.grid_columnconfigure(0, weight=1)
        table.grid_rowconfigure(0, weight=1)
        self.tree = ThumbnailGallery(table, scale=self._get_window_scaling(),
                                     dark=ctk.get_appearance_mode() == "Dark")
        self.tree.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=8)
        scroll = ctk.CTkScrollbar(table, orientation="vertical", command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns", padx=(0, 3), pady=8)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<<TreeviewSelect>>", self.select)

        editor = ctk.CTkFrame(self, fg_color=panel, corner_radius=12)
        editor.grid(row=3, column=0, sticky="ew", padx=20, pady=(0, 12))
        editor.grid_columnconfigure(1, weight=1, uniform="fields")
        editor.grid_columnconfigure(2, weight=1, uniform="fields")
        self.editor_heading = ctk.CTkLabel(editor, text=self.tr("Metadata editor", "Úprava metadat"),
                                          font=ctk.CTkFont(size=15, weight="bold"), anchor="w")
        self.editor_heading.grid(row=0, column=0, columnspan=3, sticky="w", padx=14, pady=(10, 4))
        # CTkLabel keeps Tk's last image handle when configured with image=None.
        self.empty_preview = ctk.CTkImage(Image.new("RGBA", (1, 1)), size=(1, 1))
        self.preview = ctk.CTkLabel(editor, text=self.tr("Select an image", "Vyberte obrázek"),
                                   width=180, height=160, fg_color=("#f1f5f9", "#111827"), corner_radius=8)
        self.preview.grid(row=1, column=0, rowspan=4, padx=14, pady=(4, 10))
        ctk.CTkLabel(editor, text=self.tr("Title · 70 characters", "Název · 70 znaků"),
                     text_color=muted, anchor="w").grid(row=1, column=1, sticky="ew", padx=(0, 14))
        self.title_field = ctk.CTkEntry(editor, height=34, corner_radius=7)
        self.title_field.grid(row=2, column=1, sticky="ew", padx=(0, 14))
        ctk.CTkLabel(editor, text=self.tr("Description · 250 characters", "Popis · 250 znaků"),
                     text_color=muted, anchor="w").grid(row=3, column=1, sticky="ew", padx=(0, 14))
        self.description = ctk.CTkTextbox(editor, height=76, corner_radius=7)
        self.description.grid(row=4, column=1, sticky="nsew", padx=(0, 14), pady=(0, 10))
        ctk.CTkLabel(editor, text=self.tr("Keywords · most important first", "Klíčová slova · důležitá jako první"),
                     text_color=muted, anchor="w").grid(row=1, column=2, sticky="ew", padx=(0, 14))
        self.keywords = ctk.CTkTextbox(editor, height=134, corner_radius=7)
        self.keywords.grid(row=2, column=2, rowspan=3, sticky="nsew", padx=(0, 14), pady=(0, 10))
        actions = ctk.CTkFrame(editor, fg_color="transparent")
        actions.grid(row=5, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 12))
        actions.grid_columnconfigure(0, weight=1)
        button(actions, "Apply edits", "Použít úpravy", self.save, primary=True).grid(row=0, column=0, sticky="w")
        button(actions, "Keywords to selected", "Slova do vybraných", lambda: self.save(keywords_only=True),
               width=155).grid(row=0, column=1, padx=(8, 12))
        button(actions, "↑", "↑", lambda: self.move_word(-1), width=36).grid(row=0, column=2, padx=3)
        button(actions, "↓", "↓", lambda: self.move_word(1), width=36).grid(row=0, column=3, padx=3)

        exports = ctk.CTkFrame(self, fg_color="transparent")
        exports.grid(row=4, column=0, sticky="ew", padx=20, pady=(0, 6))
        exports.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(exports, text=self.tr("Save copies to JPG + CSV", "Uložit kopie do JPG + CSV"),
                     text_color=muted).grid(row=0, column=0, sticky="w")
        button(exports, "Save selected", "Uložit vybrané", lambda: self.export(selected=True),
               width=140).grid(row=0, column=1, padx=(8, 8))
        button(exports, "Save all", "Uložit vše", self.export, primary=True, width=130).grid(row=0, column=2)
        self.notice = ctk.CTkLabel(self, text=self.tr(
            "Ctrl / Shift: select multiple images. Apply edits before saving.",
            "Ctrl / Shift: výběr více obrázků. Před uložením použijte úpravy."),
            text_color=muted, anchor="w", wraplength=780)
        self.notice.grid(row=5, column=0, sticky="ew", padx=20, pady=(0, 10))
        self.after(100, self.refresh)

    def show(self):
        """Activate after CTk finishes its asynchronous Windows title-bar redraw."""
        self.deiconify()
        self.lift()
        if self._show_after is not None:
            self.after_cancel(self._show_after)
        self._show_after = self.after(100, self._activate)

    def _activate(self):
        self._show_after = None
        if self.winfo_exists():
            self.lift()
            self.focus_force()

    def destroy(self):
        if self._show_after is not None:
            self.after_cancel(self._show_after)
            self._show_after = None
        super().destroy()

    def tr(self, en, cz):
        return cz if self.app.language.get() == "Čeština" else en

    @property
    def job(self):
        return getattr(self.app, "batch_queue", None)

    def _editor_content(self):
        if not hasattr(self, "keywords"):
            return None
        return (self.title_field.get(), self.description.get("1.0", "end").strip(),
                self.keywords.get("1.0", "end").strip())

    @property
    def dirty(self):
        """True when the editor differs from what was loaded or saved last.

        Comparing content also catches text pasted with the mouse and ignores
        key presses that change nothing (arrows, Ctrl+C).
        """
        if self._forced_dirty:
            return True
        return self._clean_content is not None and self._editor_content() != self._clean_content

    @dirty.setter
    def dirty(self, value):
        self._forced_dirty = bool(value)
        if not value:
            self._clean_content = self._editor_content()

    def mark_dirty(self):
        self.dirty = True

    def discard(self):
        if self._discard_pending:
            return False
        if not self.dirty:
            return True
        self._discard_pending = True
        try:
            return messagebox.askyesno(self.title(), self.tr(
                "Discard unsaved edits?", "Zahodit neuložené úpravy?"), parent=self)
        finally:
            self._discard_pending = False

    def reset_view(self):
        self.loaded_id = self.loaded_metadata = self.last_rows = None
        self.tree.delete(*self.tree.get_children())
        for widget in (self.title_field, self.description, self.keywords):
            widget.configure(state="normal")
        self.title_field.delete(0, "end")
        self.description.delete("1.0", "end")
        self.keywords.delete("1.0", "end")
        self.editor_heading.configure(text=self.tr("Metadata editor", "Úprava metadat"))
        self.preview.configure(image=self.empty_preview, text=self.tr("Select an image", "Vyberte obrázek"))
        self.preview_image = None
        self.notice.configure(text="")
        self.dirty = False
        self.sync()

    def close(self):
        if not self.exporting and self.discard():
            self.destroy()

    def error(self, exc):
        messagebox.showerror(self.title(), str(exc), parent=self)

    def load(self, path):
        if self.app.processing or self.exporting or not self.discard():
            return
        try:
            job = BatchQueue.load(path)
            self.app.batch_queue = job
            self.reset_view()
            self.app.selected_folder.set(job.data["folder"])
        except Exception as exc:
            self.error(exc)

    def open_batch(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[("Batch", "*.json")],
                   initialdir=str(Path(self.app.selected_folder.get() or ".") / ".microstockforge"))
        if path:
            self.load(path)

    def open_latest(self):
        path = BatchQueue.latest(self.app.selected_folder.get() or ".")
        if path:
            self.load(path)
        else:
            self.error(self.tr("No saved batch in this folder.", "V této složce není uložená dávka."))

    def select_all(self):
        self.tree.selection_set(self.tree.get_children())

    def generate_selected(self):
        if not self.job or self.app.processing or self.exporting:
            return
        ids = list(self.tree.selection())
        if not ids:
            self.error(self.tr("Select images first.", "Nejdříve vyberte obrázky."))
            return
        if self.dirty:
            self.error(self.tr("Apply edits before starting.", "Před spuštěním použijte úpravy."))
            return
        if any(i.get("metadata") and i["id"] in ids for i in self.job.snapshot()["items"]):
            if not messagebox.askyesno(self.title(), self.tr(
                "Generate new metadata for selected images, replacing their existing metadata?",
                "Vygenerovat nová metadata vybraným obrázkům a nahradit jejich současná metadata?"), parent=self):
                return
        options = self.app.processing_options()
        if self.job.data["options"].get("mode") == "3":
            # Use the current Complete Process settings; do not repeat creation.
            options.update(mode="3", complete_create_enabled=False, complete_metadata_enabled=True)
        else:
            options["mode"] = "2"
        options.update(folder=self.job.data["folder"], _batch_path=str(self.job.path),
                       _selected=ids, _regenerate=True)
        self.app.start_processing_thread(options)

    def resume(self, selected=False):
        if not self.job or self.app.processing or self.exporting or not self.discard():
            return
        data = self.job.snapshot()
        if data.get("creation") == "running":
            if not messagebox.askyesno(self.title(), self.tr(
                "Source creation was interrupted. Continue with images already in the source folder, without generating another image?",
                "Tvorba zdroje byla přerušena. Pokračovat s obrázky již uloženými ve zdrojové složce bez tvorby dalšího obrázku?"), parent=self):
                return
            files = self.app.collect_image_files(data["folder"])
            if not files:
                self.error(self.tr("No source images found. Start a new batch to generate an image.",
                                   "Nejsou dostupné zdrojové obrázky. Pro vytvoření obrázku spusťte novou dávku."))
                return
            self.job.add_files(files)
            self.job.data["creation"] = "done"
            self.job.save()
            data = self.job.snapshot()
        ids = list(self.tree.selection()) if selected else None
        if selected and not ids:
            return
        if ids and any(i["done"] and i["id"] in ids for i in data["items"]):
            self.error(self.tr("Select unfinished rows only.", "Vyberte pouze nedokončené řádky."))
            return
        options = dict(data["options"], _batch_path=str(self.job.path), _selected=ids)
        options.update(google_api_key=self.app.google_api_key.get(), openai_api_key=self.app.openai_api_key.get(),
                       stability_api_key=self.app.stability_api_key.get(), language=self.app.language.get())
        self.dirty = False
        self.app.start_processing_thread(options)

    def refresh(self):
        if not self.winfo_exists():
            return
        self.sync()
        self.after(700, self.refresh)

    def sync(self):
        """Bring buttons, table and editor up to date with the batch; safe to call any time."""
        self.tree.set_theme(ctk.get_appearance_mode() == "Dark")
        busy = self.app.processing or self.exporting or self.app.generating_images
        self.stop_button.configure(state="normal" if self.app.processing else "disabled")
        self.selection_label.configure(text=self.tr("Selected: ", "Vybráno: ") + str(len(self.tree.selection())))
        for button in self.buttons:
            button.configure(state="disabled" if busy else "normal")
        for widget in (self.title_field, self.description, self.keywords):
            widget.configure(state="disabled" if busy else "normal")
        # Avoid taking the queue lock while an export writes images on the worker.
        if self.job and not self.exporting:
            data = self.job.snapshot()
            rows = [(i["id"], Path(i["source"]).name, i["status"], i["error"],
                     bool(i.get("metadata") and not i["done"])) for i in data["items"]]
            if rows != self.last_rows:
                labels = {"pending": ("Waiting", "Čeká"), "preparing": ("Preparing / upscale", "Příprava / zvětšení"),
                          "prepared": ("Image ready", "Obrázek připraven"), "metadata": ("Generating metadata", "Tvoří metadata"),
                          "review": ("Ready to review", "Ke kontrole"), "done": ("Done", "Hotovo"),
                          "failed": ("Failed", "Chyba"), "exported": ("Exported", "Exportováno")}
                for ident, name, status, error, has_metadata in rows:
                    label = self.tr(*labels.get(status, (status, status)))
                    if has_metadata:
                        label += self.tr(" · Has metadata", " · Má metadata")
                    values = (name, label, error)
                    if self.tree.exists(ident):
                        self.tree.item(ident, values=values)
                    else:
                        self.tree.insert("", "end", iid=ident, values=values)
                for ident in self.tree.get_children():
                    if ident not in {row[0] for row in rows}:
                        self.tree.delete(ident)
                self.last_rows = rows
            for item in data["items"]:
                self.tree.set_source(item["id"], item.get("output") or item["source"])
            # The editor is reloaded only when it can really be filled: while a batch
            # runs, select() does nothing, so the comparison must wait until it ends.
            current = next((i for i in data["items"] if i["id"] == self.loaded_id), None)
            if (current and current.get("metadata") != self.loaded_metadata
                    and not self.dirty and not self.app.processing):
                self.loaded_id = None
                self.select()
            elif not busy and not self.dirty and not self._discard_pending and self.tree.selection() and self.loaded_id not in self.tree.selection():
                # Selection events during processing/export were deferred.
                self.select()
            done = sum(i["done"] for i in data["items"])
            folder_label = Path(data["folder"]).name or data["folder"]
            self.summary.configure(text=f"{folder_label[:35]}  ·  {done}/{len(rows)} " + self.tr("ready", "hotovo") + f"\n{self.job.path.name}")

    def select(self, _event=None):
        selection = self.tree.selection()
        self.selection_label.configure(text=self.tr("Selected: ", "Vybráno: ") + str(len(selection)))
        if self._discard_pending:
            return
        if not selection or not self.job or self.exporting or self.app.processing or self.app.generating_images:
            return
        if self.loaded_id in selection:
            # Adding rows (above or below) to the one being edited keeps the editor
            # as it is, so its keywords can be applied to the whole selection.
            return
        ident = selection[0]
        if not self.discard():
            if self.loaded_id and self.tree.exists(self.loaded_id):
                self.tree.selection_set(self.loaded_id)
            return
        item = next((i for i in self.job.snapshot()["items"] if i["id"] == ident), None)
        if item is None:
            return
        # Export may finish between periodic syncs; never fill disabled text fields.
        for widget in (self.title_field, self.description, self.keywords):
            widget.configure(state="normal")
        self.loaded_id = ident
        self.editor_heading.configure(text=self.tr("Metadata · ", "Metadata · ") + Path(item["source"]).name[:60])
        metadata = item.get("metadata") or {}
        self.loaded_metadata = item.get("metadata")
        if item.get("error"):
            self.notice.configure(text=item["error"])
        self.title_field.delete(0, "end")
        self.title_field.insert(0, metadata.get("title", ""))
        for widget, value in ((self.description, metadata.get("description", "")),
                              (self.keywords, "\n".join(metadata.get("keywords", [])))):
            widget.delete("1.0", "end")
            widget.insert("1.0", value)
        self.dirty = False  # the freshly loaded content is the new baseline
        try:
            with Image.open(item.get("output") or item["source"]) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail((180, 160))
            self.preview_image = ctk.CTkImage(image, image, size=image.size)
            self.preview.configure(image=self.preview_image, text="")
        except Exception:
            self.preview.configure(image=self.empty_preview, text=Path(item["source"]).name)
            self.preview_image = None

    def save(self, keywords_only=False):
        if not self.job or self.app.processing or self.exporting:
            return
        ids = self.tree.selection()
        if len(ids) > 1 and not keywords_only and not messagebox.askyesno(self.title(), self.tr(
            "Replace title, description and keywords in all selected rows?",
            "Nahradit název, popis a klíčová slova ve všech vybraných řádcích?"), parent=self):
            return
        try:
            self.job.edit(ids, self.title_field.get(), self.description.get("1.0", "end").strip(),
                          self.keywords.get("1.0", "end").strip(), keywords_only=keywords_only)
            if keywords_only and self._clean_content is not None:
                # Only keywords were saved; keep pending title/description edits dirty.
                self._clean_content = (*self._clean_content[:2], self._editor_content()[2])
            else:
                self.dirty = False
            self.notice.configure(text=self.tr("Edits saved. Export writes them to JPG and CSV.",
                                               "Úpravy uloženy. Export je zapíše do JPG a CSV."))
        except Exception as exc:
            self.error(exc)

    def move_word(self, direction):
        lines = self.keywords.get("1.0", "end-1c").splitlines()
        index = int(self.keywords.index("insert").split(".")[0]) - 1
        other = index + direction
        if 0 <= index < len(lines) and 0 <= other < len(lines):
            lines[index], lines[other] = lines[other], lines[index]
            self.keywords.delete("1.0", "end")
            self.keywords.insert("1.0", "\n".join(lines))
            self.keywords.mark_set("insert", f"{other + 1}.0")

    def export(self, selected=False):
        if not self.job or self.app.processing or self.exporting:
            return
        if self.dirty:
            self.error(self.tr("Save edits before exporting.", "Před exportem uložte úpravy."))
            return
        ids = list(self.tree.selection()) if selected else None
        if selected and not ids:
            self.error(self.tr("Select images first.", "Nejdříve vyberte obrázky."))
            return
        self.exporting = True
        self.app.review_exporting = True
        job = self.job
        prefix = self.tr("Exported: ", "Exportováno: ")
        skipped = self.tr("\nNot exported — ", "\nNeexportováno — ")
        def worker():
            try:
                paths = job.export(selected=ids, prepare=lambda source, target:
                    self.app.gui_process_image_ai(source, False, None, None, output_path=target))
                message = prefix + ", ".join(str(p) for p in paths)
                if job.export_errors:
                    message += skipped + "; ".join(f"{name}: {error}" for name, error in job.export_errors)
            except Exception as exc:
                message = str(exc)
            def finished():
                self.exporting = False
                self.app.review_exporting = False
                self.sync()
                self.notice.configure(text=message)
                self.app.log(message)
            self.app.run_on_ui(finished)
        threading.Thread(target=worker, daemon=True).start()
