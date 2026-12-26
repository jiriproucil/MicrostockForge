"""Folder-first desktop workspace for MicrostockForge."""
import threading
import re
from pathlib import Path
from tkinter import filedialog, messagebox
import tkinter as tk

import customtkinter as ctk
from PIL import Image
from filelock import FileLock, Timeout

from ai_backends import OFFLINE_IMAGE_MODELS, OFFLINE_METADATA_MODELS, ONLINE_UPSCALE_MODELS
from batch_queue import export_skip_reason, output_issue
from embedded_metadata import iptc_text
from gallery_ui import ThumbnailGallery
from studio_library import discard_link_issue, edit_fields, import_link_copy, open_library, workspace_path
from version import APP_VERSION


BG, PANEL, INSET = "#14191f", "#20262d", "#171c22"
LINE, MUTED, WHITE = "#37404b", "#a5afb9", "#f0f2f4"
ACCENT, HOVER = "#ffae58", "#ffc180"


def font(size, bold=False):
    return ctk.CTkFont(family="Segoe UI", size=size, weight="bold" if bold else "normal")


def label(parent, text="", size=13, bold=False, color=WHITE, **kwargs):
    return ctk.CTkLabel(parent, text=text, font=font(size, bold), text_color=color,
                        anchor="w", height=22, **kwargs)


def button(parent, text, command, primary=False, **kwargs):
    return ctk.CTkButton(parent, text=text, command=command, height=34, corner_radius=7,
                         font=font(13, primary), fg_color=ACCENT if primary else "#303842",
                         hover_color=HOVER if primary else "#424c58",
                         text_color=INSET if primary else WHITE, **kwargs)


class StudioSidebar(ctk.CTkFrame):
    pages = (("workspace", "Knihovna", "Library"), ("generate_images", "Generátor obrázků", "Image generator"),
             ("photo_trends", "Trendy fotobank", "Stock trends"), ("settings", "Nastavení", "Settings"),
             ("about", "O aplikaci", "About"))

    def __init__(self, app):
        super().__init__(app, width=184, fg_color="#101419", corner_radius=0)
        self.app = app
        self.grid_propagate(False)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(7, weight=1)
        with Image.open(Path(__file__).parent / "Logo" / "Logo MicrostockForge.png") as brand:
            brand.thumbnail((306, 110))
            self.logo = ctk.CTkImage(brand.copy(), size=(153, round(153 * brand.height / brand.width)))
        ctk.CTkLabel(self, text="", image=self.logo).grid(row=0, padx=15, pady=(22, 17))
        self.open = button(self, "", lambda: app.workspace.choose_folder())
        self.open.grid(row=1, sticky="ew", padx=12, pady=(0, 22))
        self.section = label(self, size=11, bold=True, color=MUTED)
        self.section.grid(row=2, sticky="w", padx=18, pady=(0, 4))
        self.buttons = {}
        for row, (page, _, _) in zip((3, 4, 5, 8, 9), self.pages):
            item = button(self, "", lambda p=page: app.select_page(p), anchor="w")
            item.grid(row=row, sticky="ew", padx=10, pady=2)
            self.buttons[page] = item
        ctk.CTkFrame(self, fg_color=LINE, height=1).grid(row=10, sticky="ew", padx=16, pady=12)
        label(self, f"MicrostockForge   /   v{APP_VERSION}", size=11, color=MUTED).grid(row=11, sticky="w", padx=18, pady=(0, 16))

    def translate(self):
        cz = self.app.language.get() == "Čeština"
        self.open.configure(text="Otevřít složku…" if cz else "Open folder…")
        self.section.configure(text="PRACOVNÍ PROSTOR" if cz else "WORKSPACE")
        for page, cs, en in self.pages:
            self.buttons[page].configure(text=cs if cz else en)

    def highlight(self, active):
        for page, widget in self.buttons.items():
            widget.configure(fg_color="#463628" if page == active else "transparent",
                             text_color=ACCENT if page == active else MUTED)


class StudioWorkspace(ctk.CTkFrame):
    statuses = {"pending": ("Bez metadat", "No metadata"), "draft": ("Koncept", "Draft"),
                "review": ("K exportu", "Ready to export"), "exported": ("Exportováno", "Exported"),
                "preparing": ("Zpracovává se", "Processing"), "prepared": ("Připraveno", "Prepared"),
                "metadata": ("Generují se metadata", "Generating metadata"), "failed": ("Chyba", "Failed"),
                "missing_upscale": ("Zopakujte zvětšení", "Run upscale again"),
                "output_read_failed": ("JPEG nelze přečíst", "Cannot read JPEG"),
                "done": ("Zpracováno", "Processed")}
    actions = {"2": ("Generovat metadata", "Generate metadata"), "1": ("Zvětšit obrázky", "Upscale images"),
               "3": ("Kompletní proces", "Complete process")}

    def __init__(self, parent, app):
        super().__init__(parent, fg_color=BG, corner_radius=0)
        self.app = app
        self.loading = False
        self.lock = None
        self.rows = {}
        self.link_issues = []
        self.edit_ids = ()
        self.selection_position = (None, None)
        self.applied_search = ""
        self.baseline = ("", "", "")
        self.action = "2"
        self.advanced = False
        self.panel = "editor"
        self.translations = []
        self.filter_id = 0
        self.search = tk.StringVar()
        self.action_var = tk.StringVar()
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(1, 15))
        header.grid_columnconfigure(0, weight=1)
        self.heading = label(header, size=28, bold=True)
        self.heading.grid(row=0, column=0, sticky="w")
        self.path_label = label(header, size=12, color=MUTED)
        self.path_label.grid(row=1, column=0, sticky="ew")
        self.export_btn = self.btn(header, "Exportovat výběr", "Export selection", self.export, width=122)
        self.export_btn.grid(row=0, column=1, rowspan=2, padx=(8, 6))
        self.tools_btn = self.btn(header, "Zpracovat výběr…", "Process selection…", self.toggle_drawer, True, width=146)
        self.tools_btn.grid(row=0, column=2, rowspan=2)

        bar = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=9)
        bar.grid(row=1, column=0, sticky="ew", padx=(0, 10), pady=(0, 8))
        bar.grid_columnconfigure(1, weight=1)
        self.txt(bar, "Hledat", "Search").grid(row=0, column=0, padx=(10, 0))
        self.search_box = ctk.CTkEntry(bar, textvariable=self.search, height=32, width=100,
                                       fg_color=INSET, border_color=LINE)
        self.search_box.grid(row=0, column=1, sticky="ew", padx=(8, 5), pady=7)
        self.filter = ctk.CTkOptionMenu(bar, values=[""], width=110, height=32, fg_color="#303842",
                                        button_color="#37414d", command=self.filter_changed)
        self.filter.grid(row=0, column=2, padx=(0, 5))
        self.all_btn = self.btn(bar, "Vybrat vše", "Select all", self.select_all, width=80)
        self.all_btn.grid(row=0, column=3, padx=(0, 7))

        gallery = ctk.CTkFrame(self, fg_color=INSET, corner_radius=9)
        gallery.grid(row=2, column=0, sticky="nsew", padx=(0, 10))
        gallery.grid_columnconfigure(0, weight=1)
        gallery.grid_rowconfigure(0, weight=1)
        self.tree = ThumbnailGallery(gallery, dark=True, scale=self._get_widget_scaling())
        self.tree.grid(row=0, column=0, sticky="nsew", padx=(5, 0), pady=5)
        scroll = ctk.CTkScrollbar(gallery, width=12, command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns", pady=6)
        self.tree.configure(yscrollcommand=scroll.set)
        self.empty = ctk.CTkFrame(gallery, fg_color=INSET)
        self.empty_title = label(self.empty, size=20, bold=True)
        self.empty_title.pack()
        self.empty_hint = label(self.empty, color=MUTED, wraplength=300, justify="center")
        self.empty_hint.pack(pady=(2, 13))
        self.empty_open = self.btn(self.empty, "Otevřít složku…", "Open folder…", self.choose_folder, True)
        self.empty_open.pack()
        self.tree.bind("<<TreeviewSelect>>", self.selection_changed)
        self.tree.bind("<Double-Button-1>", self.open_preview)
        self.search.trace_add("write", lambda *_: self.apply_filter())

        self.right = ctk.CTkFrame(self, fg_color=PANEL, width=306, corner_radius=10)
        self.right.grid(row=1, column=1, rowspan=2, sticky="nsew")
        self.right.grid_propagate(False)
        self.right.grid_columnconfigure(0, weight=1)
        self.right.grid_rowconfigure(0, weight=1)
        self.editor = ctk.CTkScrollableFrame(self.right, fg_color="transparent", corner_radius=0)
        self.editor.grid(row=0, column=0, sticky="nsew", padx=(8, 3), pady=8)
        self.edit_heading = self.txt(self.editor, "Editor metadat", "Metadata editor", 19, True)
        self.edit_heading.pack(fill="x", padx=6, pady=(1, 0))
        self.edit_context = label(self.editor, size=12, color=MUTED, wraplength=258)
        self.edit_context.pack(fill="x", padx=6, pady=(0, 7))
        self.charset_btn = self.btn(self.editor, "Zvolit kódování IPTC…", "Choose IPTC encoding…", self.choose_iptc_charset)
        self.blank_image = ctk.CTkImage(Image.new("RGBA", (1, 1)), size=(1, 1))
        self.preview = ctk.CTkLabel(self.editor, text="", fg_color=INSET, height=115, corner_radius=7)
        self.preview.pack(fill="x", padx=6)
        self.preview.bind("<Button-1>", self.open_preview)
        self.fields = []
        self.counters = []
        self.mixed_fields = set()
        self.replace_boxes = []
        for idx, (cs, en) in enumerate((("Název", "Title"), ("Popis", "Description"), ("Klíčová slova", "Keywords"))):
            line = ctk.CTkFrame(self.editor, fg_color="transparent")
            line.pack(fill="x", padx=6, pady=(10, 3))
            self.txt(line, cs, en, 13, True).pack(side="left")
            counter = label(line, size=11, color=MUTED)
            counter.pack(side="right")
            self.counters.append(counter)
            cs, en = "Různé hodnoty · nahradit všem", "Mixed values · replace for all"
            replace = ctk.CTkCheckBox(self.editor, text=self.tr(cs, en), font=font(12),
                                      command=lambda index=idx: self.toggle_replacement(index))
            self.translations.append((replace, cs, en))
            self.replace_boxes.append(replace)
            if idx == 0:
                widget = ctk.CTkEntry(self.editor, height=32, fg_color=INSET, border_color=LINE)
            else:
                widget = ctk.CTkTextbox(self.editor, height=67 if idx == 1 else 82, fg_color=INSET,
                                        border_width=1, border_color=LINE, wrap="word", font=font(13))
            widget.pack(fill="x", padx=6)
            widget.bind("<KeyRelease>", lambda _e: self.update_counts(), add="+")
            self.fields.append(widget)
        self.save_btn = self.btn(self.editor, "Uložit úpravy", "Save edits", self.save_edits, width=145)
        self.save_btn.pack(fill="x", padx=6, pady=(12, 6))
        self.drawer = ctk.CTkScrollableFrame(self.right, fg_color="transparent", corner_radius=0)

        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        bottom.grid_columnconfigure(1, weight=1)
        self.count = label(bottom, size=12, color=MUTED)
        self.count.grid(row=0, column=0, sticky="w")
        self.notice = label(bottom, size=12, color=ACCENT, width=5)
        self.notice.grid(row=0, column=1, sticky="ew", padx=10)
        self.reload_btn = self.btn(bottom, "Obnovit", "Refresh", self.reload, width=75)
        self.reload_btn.grid(row=0, column=2, padx=3)
        self.log_btn = self.btn(bottom, "Protokol", "Activity", self.show_log, width=74)
        self.log_btn.grid(row=0, column=3, padx=3)
        self.stop = self.btn(bottom, "Zastavit", "Stop", app.request_stop, width=77)
        self.stop.grid(row=0, column=4)
        self.stop.grid_remove()
        self.links_btn = button(bottom, "", self.show_link_recovery, width=100)
        self.links_btn.grid(row=0, column=5, padx=(5, 0))
        self.links_btn.grid_remove()
        self.progress = ctk.CTkProgressBar(bottom, height=3, progress_color=ACCENT)
        self.progress.grid(row=1, column=0, columnspan=6, sticky="ew", pady=(5, 0))
        self.progress.grid_remove()
        self.log_window = None

    def tr(self, cs, en):
        return cs if self.app.language.get() == "Čeština" else en

    def txt(self, parent, cs, en, size=13, bold=False):
        widget = label(parent, self.tr(cs, en), size, bold)
        self.translations.append((widget, cs, en))
        return widget

    def btn(self, parent, cs, en, cmd, primary=False, **kw):
        widget = button(parent, self.tr(cs, en), cmd, primary, **kw)
        self.translations.append((widget, cs, en))
        return widget

    @property
    def busy(self):
        return self.loading or self.app.processing or self.app.review_exporting or self.app.generating_images

    def translate(self):
        for widget, cs, en in self.translations:
            widget.configure(text=self.tr(cs, en))
        self.search_box.configure(placeholder_text=self.tr("Hledat název nebo metadata", "Search filename or metadata"))
        self.filter_values = [self.tr(*pair) for pair in (("Všechny", "All files"), ("Bez metadat", "Missing metadata"),
                                                          ("K exportu", "Ready"), ("Exportované", "Exported"))]
        self.filter.configure(values=self.filter_values)
        self.filter.set(self.filter_values[self.filter_id])
        self.render()
        if self.panel == "drawer":
            self.draw_settings()

    def choose_folder(self):
        if self.busy:
            return
        folder = filedialog.askdirectory(parent=self.app, initialdir=self.app.selected_folder.get() or None)
        if folder:
            self.app.select_page("workspace")
            self.open_folder(folder)

    def reload(self):
        if self.app.selected_folder.get():
            self.open_folder(self.app.selected_folder.get())

    def open_folder(self, folder, link_import=None, link_discard=None, iptc_choice=None):
        if self.busy or not self.settle_edits(refresh=False):
            return
        from microstock_utils import IMAGE_EXTENSIONS
        self.loading = True
        self.notice.configure(text=self.tr("Načítám obrázky…", "Reading images…"))
        self.controls()
        old_lock = self.lock

        def scan():
            lock = None
            try:
                lock_path = workspace_path(folder).with_suffix(".lock")
                library = lock_path.parent.parent
                same = old_lock is not None and Path(old_lock.lock_file) == lock_path
                lock = old_lock if same else FileLock(lock_path, thread_local=False)
                if not same:
                    lock_path.parent.mkdir(exist_ok=True)
                    lock.acquire(timeout=0)
                job = open_library(library, IMAGE_EXTENSIONS, iptc_choice=iptc_choice)
                if link_import is not None:
                    import_link_copy(job, *link_import)
                    job = open_library(library, IMAGE_EXTENSIONS)
                elif link_discard is not None:
                    discard_link_issue(job, link_discard)
                    job = open_library(library, IMAGE_EXTENSIONS)
            except Exception as exc:
                if lock is not None and lock is not old_lock and lock.is_locked:
                    lock.release()
                def failed(error=exc):
                    self.loading = False
                    self.controls()
                    self.notice.configure(text="")
                    self.error(self.tr("Složka je otevřená v jiné v3.", "Folder is open in another v3 window.")
                               if isinstance(error, Timeout) else error)
                self.app.run_on_ui(failed)
                return
            def loaded():
                if not same and old_lock is not None:
                    old_lock.release()
                self.lock = lock
                self.app.batch_queue = job
                self.link_issues = job.link_issues
                self.app.selected_folder.set(str(library))
                self.loading = False
                self.edit_ids = ()
                self.clear_fields()
                self.show_preview()
                self.filter_id = 0
                self.filter.set(self.filter_values[0])
                self.search.set("")
                self.tree.delete(*self.tree.get_children())
                self.tree.yview_moveto(0)
                self.notice.configure(text="")
                self.render()
                if self.tree.get_children():
                    self.tree.selection_set(iptc_choice[0] if iptc_choice else self.tree.get_children()[:1])
                if job.scan_errors:
                    count = len(job.scan_errors)
                    self.notice.configure(text=self.tr(f"Chyby čtení ({count}) · viz Protokol. Zkuste Obnovit.",
                                                       f"Read errors ({count}) · see Activity. Try Refresh."))
                    for name, reason in job.scan_errors:
                        self.app.log(f"[!] {name} · {reason}")
            self.app.run_on_ui(loaded)
        threading.Thread(target=scan, daemon=True).start()

    def choose_iptc_charset(self):
        if self.busy or len(self.edit_ids) != 1 or not self.settle_edits():
            return
        ident, = self.edit_ids
        row = self.rows[ident]
        dialog = ctk.CTkToplevel(self)
        dialog.title(Path(row["source"]).name)
        dialog.transient(self.app)
        label(dialog, row.get("error", ""), wraplength=480, justify="left").pack(padx=16, pady=12)

        def choose(charset):
            dialog.destroy()
            self.open_folder(self.app.selected_folder.get(), iptc_choice=(ident, charset))

        for charset in ("1250", "1252"):
            button(dialog, "Windows-" + charset, lambda c=charset: choose("cp" + c)).pack(side="left", padx=8, pady=8)
        dialog.grab_set()

    def show_link_recovery(self):
        if self.busy or not self.link_issues or not self.settle_edits():
            return
        dialog = ctk.CTkToplevel(self)
        dialog.title(self.tr("Externí odkazy v knihovně", "External library links"))
        dialog.transient(self.app)
        dialog.geometry("600x430")
        label(dialog, self.tr("Vyberte odkaz. Do knihovny se uloží kopie fotky a její uložená metadata.",
                              "Select a link to import a photo copy and recover its saved metadata."),
              wraplength=550).pack(anchor="w", padx=16, pady=12)
        choices = tk.Listbox(dialog, exportselection=False, bg=INSET, fg=WHITE, selectbackground="#465361")
        choices.pack(fill="both", expand=True, padx=16)
        for alias, origin, record in self.link_issues:
            choices.insert("end", str(alias or origin))
        detail = label(dialog, wraplength=550, justify="left")
        detail.pack(fill="x", padx=16, pady=8)
        actions = ctk.CTkFrame(dialog, fg_color="transparent")
        actions.pack(fill="x", padx=16, pady=(0, 14))

        def selected():
            return self.link_issues[choices.curselection()[0]]

        def recover(replace=False):
            issue = selected()
            replacement = filedialog.askopenfilename(parent=dialog) if replace else None
            if replace and not replacement:
                return
            dialog.destroy()
            self.open_folder(self.app.selected_folder.get(), (issue, replacement))

        def discard():
            issue = selected()
            alias, origin, record = issue
            if record and (record.get("draft") or record.get("metadata")):
                name = (alias or origin).name
                if not messagebox.askyesno(
                    self.tr("Odebrat uložená metadata?", "Remove saved metadata?"),
                    self.tr(f"Trvale smazat uložený koncept nebo metadata fotografie „{name}“ z knihovny?",
                            f"Permanently delete the saved draft or metadata for “{name}” from the library?"),
                    parent=dialog, icon=messagebox.WARNING, default=messagebox.NO,
                ):
                    return
            dialog.destroy()
            self.open_folder(self.app.selected_folder.get(), link_discard=issue)

        copy_btn = button(actions, self.tr("Importovat kopii", "Import copy"), recover, True)
        copy_btn.pack(side="left")
        button(actions, self.tr("Vybrat náhradní fotku…", "Choose replacement photo…"),
               lambda: recover(True)).pack(side="left", padx=8)
        button(actions, self.tr("Odebrat ze seznamu", "Dismiss"), discard).pack(side="left")

        def describe(_event=None):
            if not choices.curselection():
                return
            _, origin, record = selected()
            fields = ((record or {}).get("draft") or (record or {}).get("metadata") or {})
            try:
                available = origin.is_file()
            except OSError:
                available = False
            detail.configure(text="\n".join(filter(None, (str(origin), fields.get("title"),
                fields.get("description"), ", ".join(fields.get("keywords") or [])))))
            copy_btn.configure(state="normal" if available else "disabled")

        choices.bind("<<ListboxSelect>>", describe)
        choices.selection_set(0)
        describe()
        dialog.grab_set()

    def error(self, message):
        messagebox.showerror("MicrostockForge v3", str(message), parent=self.app)

    def filter_changed(self, value):
        if not self.settle_edits(refresh=False):
            self.filter.set(self.filter_values[self.filter_id])
            return
        self.filter_id = self.filter_values.index(value)
        self.apply_filter()

    def apply_filter(self):
        if self.busy:
            return
        query = self.search.get().strip().casefold()
        visible = []
        for ident, item in self.rows.items():
            data = item.get("draft") or item.get("metadata") or {}
            if self.filter_id == 1 and item.get("metadata"):
                continue
            if self.filter_id in (2, 3) and output_issue(item):
                continue
            if self.filter_id == 2 and (export_skip_reason(item) or item["status"] == "exported"):
                continue
            if self.filter_id == 3 and item["status"] != "exported":
                continue
            name = Path(item["source"]).name
            if query and query not in " ".join((name, data.get("title", ""), data.get("description", ""),
                                                 *data.get("keywords", []))).casefold():
                continue
            visible.append(ident)
        keep = set(visible)
        if self.dirty and not keep.issuperset(self.edit_ids):
            if not self.settle_edits(refresh=False):
                # A write trace on this variable does not recurse during its own callback.
                self.search.set(self.applied_search)
                return
            # Saving can change which images match the active search.
            return self.apply_filter()
        self.applied_search = self.search.get()
        for ident in self.tree.get_children():
            if ident not in keep:
                self.tree.delete(ident)
        for ident in visible:
            item = self.rows[ident]
            key = output_issue(item) or item["status"]
            status = self.tr(*self.statuses.get(key, (key, key)))
            vals = (Path(item["source"]).name, status, item.get("error", ""))
            if not self.tree.exists(ident):
                self.tree.insert("", "end", iid=ident, values=vals)
            else:
                self.tree.item(ident, values=vals)
            self.tree.set_source(ident, item.get("output") or item["source"])
        self.tree.rows = {ident: self.tree.rows[ident] for ident in visible}
        self.update_empty()
        self.selection_changed()

    def render(self):
        job = self.app.batch_queue
        self.rows = {i["id"]: i for i in job.snapshot()["items"]} if job else {}
        folder = Path(job.data["folder"]) if job else None
        self.heading.configure(text=(folder.name or str(folder)) if folder else self.tr("Knihovna", "Library"))
        self.path_label.configure(text=str(folder) if folder else self.tr("Fotografie a metadata", "Photos and metadata"))
        if self.link_issues:
            self.links_btn.configure(text=self.tr(f"Externí odkazy ({len(self.link_issues)})",
                                                  f"External links ({len(self.link_issues)})"))
            self.links_btn.grid()
        else:
            self.links_btn.grid_remove()
        self.apply_filter()

    def update_empty(self):
        if self.tree.get_children():
            self.empty.place_forget()
            return
        folder = self.app.batch_queue is not None
        self.empty_title.configure(text=self.tr("Žádné výsledky", "No results") if self.rows else
                                   self.tr("Složka je prázdná", "Folder is empty") if folder else
                                   self.tr("Otevřete složku fotografií", "Open a photo folder"))
        self.empty_hint.configure(text=self.tr("Změňte hledání nebo filtr.", "Change the search or filter.") if self.rows else
                                  self.tr("Vyberte složku s obrázky JPG, PNG, TIFF, HEIC nebo RAW.",
                                          "Choose a folder with JPG, PNG, TIFF, HEIC or RAW images."))
        self.empty.place(relx=.5, rely=.48, anchor="center")

    def select_all(self):
        if not self.busy:
            self.tree.selection_set(self.tree.get_children())

    def values(self):
        return (self.fields[0].get(), *(w.get("1.0", "end-1c") for w in self.fields[1:]))

    @property
    def dirty(self):
        return bool(self.edit_ids) and (self.values() != self.baseline or
                                        any(self.replace_boxes[i].get() for i in self.mixed_fields))

    def clear_fields(self, values=("", "", ""), mixed=()):
        self.mixed_fields = set(mixed)
        for idx, (widget, value) in enumerate(zip(self.fields, values)):
            box = self.replace_boxes[idx]
            box.deselect()
            if idx in self.mixed_fields:
                box.pack(before=widget, anchor="w", padx=6, pady=(0, 3))
            else:
                box.pack_forget()
            widget.configure(state="normal")
            start = 0 if idx == 0 else "1.0"
            widget.delete(start, "end")
            widget.insert(start, value)
            if idx in self.mixed_fields:
                widget.configure(state="disabled")
        self.baseline = self.values()
        self.update_counts()

    def toggle_replacement(self, idx):
        if not self.replace_boxes[idx].get():
            self.fields[idx].delete(0 if idx == 0 else "1.0", "end")
        self.controls()
        self.update_counts()

    def update_counts(self):
        title, desc, words = self.values()
        counts = (len(title), len(desc), len({w.strip().casefold() for w in re.split(r"[,;\n]", words) if w.strip()}))
        for widget, count, maximum in zip(self.counters, counts, (70, 250, 50)):
            widget.configure(text=f"{count} / {maximum}", text_color="#ff9285" if count > maximum else MUTED)

    def selection_changed(self, _event=None, force=False):
        ids = self.tree.selection()
        self.count.configure(text=self.tr(f"Výběr {len(ids)}  /  {len(self.rows)} souborů",
                                          f"Selected {len(ids)}  /  {len(self.rows)} files"))
        if self.busy:
            return
        if ids != self.edit_ids or force:
            if not self.settle_edits():
                self.tree.anchor_id, self.tree.focused_id = self.selection_position
                self.tree.selection_set(self.edit_ids)
                return
            ids = self.tree.selection()
            if ids != self.edit_ids or force:
                self.edit_ids = ids
                common = []
                mixed = set()
                for idx, key in enumerate(("title", "description", "keywords")):
                    empty = [] if key == "keywords" else ""
                    vals = [(self.rows[i].get("draft") or self.rows[i].get("metadata") or {}).get(key) or empty for i in ids]
                    value = vals[0] if vals else empty
                    if any(v != value for v in vals):
                        mixed.add(idx)
                        value = empty
                    common.append(", ".join(value) if isinstance(value, list) else value or "")
                self.clear_fields(common, mixed)
                self.show_preview()
        if ids and self.tree.anchor_id not in self.tree.rows:
            self.tree.anchor_id = ids[0]
        if ids and self.tree.focused_id not in self.tree.rows:
            self.tree.focused_id = ids[-1]
        self.selection_position = (self.tree.anchor_id, self.tree.focused_id)
        if len(ids) == 1 and self.rows[ids[0]].get("ambiguous_iptc"):
            self.charset_btn.pack(before=self.preview, fill="x", padx=6, pady=(0, 5))
        else:
            self.charset_btn.pack_forget()
        self.edit_context.configure(text=(Path(self.rows[ids[0]]["source"]).name if len(ids) == 1 else
            self.tr(f"{len(ids)} souborů · uloží se jen změněná pole", f"{len(ids)} files · only changed fields are saved")
            if ids else self.tr("Vyberte fotografii v knihovně.", "Select a photo in the library.")))
        if len(ids) > 1 and any(self.rows[i].get("ambiguous_iptc") for i in ids):
            self.edit_context.configure(text=self.tr("U jednotlivých fotek nejdřív zvolte kódování IPTC.",
                                                     "Choose the IPTC encoding for individual photos first."))
        self.controls()

    def show_preview(self):
        self.tree.cancel_preview(self.preview)
        self.preview.configure(image=self.blank_image, text="")
        if not self.edit_ids:
            return
        item = self.rows[self.edit_ids[0]]
        def display(future):
            try:
                photo = future.result()
            except Exception:
                self.preview.configure(text=self.tr("Náhled není dostupný", "Preview unavailable"))
                return
            self.preview_photo = ctk.CTkImage(photo, size=photo.size)
            self.preview.configure(image=self.preview_photo, text="")
        self.tree.request_preview(self.preview, item.get("output") or item["source"], (256, 126), display)

    def open_preview(self, _event=None):
        if not self.edit_ids or self.busy:
            return
        item = self.rows[self.edit_ids[0]]
        size = (min(1100, self.app.winfo_screenwidth() - 100), min(760, self.app.winfo_screenheight() - 140))
        win = ctk.CTkToplevel(self.app)
        win.title(Path(item["source"]).name)
        win.transient(self.app)
        preview = ctk.CTkLabel(win, text=self.tr("Načítám náhled…", "Loading preview…"))
        preview.pack()
        win.bind("<Escape>", lambda _e: win.destroy())
        def display(future):
            try:
                photo = future.result()
            except Exception as exc:
                preview.configure(text=str(exc))
                return
            image = ctk.CTkImage(photo, size=photo.size)
            preview.configure(text="", image=image)
        self.tree.request_preview(win, item.get("output") or item["source"], size, display)

    def settle_edits(self, *, refresh=True):
        if not self.dirty:
            return True
        answer = messagebox.askyesnocancel("MicrostockForge v3", self.tr("Uložit změny metadat?",
                                           "Save metadata changes?"), parent=self.app)
        if answer is None:
            return False
        if answer:
            return self.save_edits(refresh=refresh)
        self.clear_fields(self.baseline, self.mixed_fields)
        return True

    def keyboard_save(self):
        if self.app.current_page == "workspace":
            self.save_edits()
            return "break"

    def save_edits(self, refresh=True):
        if self.busy or not self.edit_ids:
            return False
        values = self.values()
        keys = ("title", "description", "keywords")
        changes = {key: values[i] for i, key in enumerate(keys)
                   if (self.replace_boxes[i].get() if i in self.mixed_fields else values[i] != self.baseline[i])}
        if not changes:
            return True
        try:
            edit_fields(self.app.batch_queue, set(self.edit_ids), changes)
        except Exception as exc:
            self.error(exc)
            return False
        self.clear_fields(values, [i for i in self.mixed_fields if keys[i] not in changes])
        self.rows = {i["id"]: i for i in self.app.batch_queue.snapshot()["items"]}
        self.notice.configure(text=self.tr("Úpravy uloženy", "Edits saved"))
        if refresh:
            self.render()
            self.selection_changed(force=True)
        return True

    def controls(self):
        busy, selected = self.busy, bool(self.tree.selection())
        state = lambda enabled: "normal" if enabled else "disabled"
        self.tree.set_enabled(not busy)
        self.tools_btn.configure(state=state(not busy and self.app.batch_queue is not None))
        self.export_btn.configure(state=state(not busy and selected))
        self.reload_btn.configure(state=state(not busy and self.app.batch_queue is not None))
        self.links_btn.configure(state=state(not busy))
        self.all_btn.configure(state=state(not busy and bool(self.rows)))
        can_edit = not busy and selected and not any(self.rows[i].get("ambiguous_iptc") for i in self.edit_ids)
        self.save_btn.configure(state=state(can_edit))
        self.app.sidebar.open.configure(state=state(not busy))
        self.search_box.configure(state=state(not busy))
        self.filter.configure(state=state(not busy))
        for i, widget in enumerate(self.fields):
            self.replace_boxes[i].configure(state=state(can_edit))
            editable = i not in self.mixed_fields or self.replace_boxes[i].get()
            widget.configure(state=state(can_edit and editable))
        if self.app.processing:
            self.stop.configure(state="disabled" if self.app.stop_event.is_set() else "normal")
            self.stop.grid()
            self.progress.grid()
        else:
            self.stop.grid_remove()
            self.progress.grid_remove()
        if self.panel == "drawer" and hasattr(self, "run_btn") and self.run_btn.winfo_exists():
            creates = self.action == "3" and self.app.complete_create_enabled.get()
            self.run_btn.configure(state=state(not busy and (selected or creates)),
                text=self.tr(f"Spustit pro výběr ({len(self.tree.selection())})",
                             f"Run for selection ({len(self.tree.selection())})") if selected else
                     self.tr("Spustit proces", "Run process"))

    def toggle_drawer(self):
        if self.busy or not self.settle_edits():
            return
        if self.panel == "drawer":
            self.close_drawer()
            return
        self.set_action(self.action)

    def set_action(self, action):
        if self.busy or not self.settle_edits():
            return
        self.action = action
        self.panel = "drawer"
        self.editor.grid_remove()
        self.drawer.grid(row=0, column=0, sticky="nsew", padx=(8, 3), pady=8)
        self.draw_settings()

    def close_drawer(self):
        self.panel = "editor"
        self.drawer.grid_remove()
        self.editor.grid()
        self.controls()

    def draw_settings(self):
        app, panel = self.app, self.drawer
        for child in panel.winfo_children():
            child.destroy()
        def heading(cs, en):
            label(panel, self.tr(cs, en), 13, True).pack(fill="x", padx=6, pady=(10, 3))
        def menu(variable, choices, command=None):
            ctk.CTkOptionMenu(panel, values=list(choices), variable=variable, command=command, height=32,
                              fg_color=INSET, button_color=LINE, dynamic_resizing=False,
                              font=font(12)).pack(fill="x", padx=6, pady=(2, 5))
        title = ctk.CTkFrame(panel, fg_color="transparent")
        title.pack(fill="x", padx=6)
        label(title, self.tr("Zpracování", "Processing"), 19, True).pack(side="left")
        button(title, "×", self.close_drawer, width=32).pack(side="right")
        heading("Operace", "Operation")
        choices = {self.tr(*v): k for k, v in self.actions.items()}
        self.action_var.set(self.tr(*self.actions[self.action]))
        menu(self.action_var, choices, lambda value: self.set_action(choices[value]))

        def refresh(*_):
            app.update_complete_model_lists()
            self.draw_settings()
        def stage(cs, en, enabled, mode, model, online, offline):
            if self.action == "3":
                ctk.CTkCheckBox(panel, text=self.tr(cs, en), variable=enabled, command=refresh,
                                font=font(13, True), height=27, checkbox_width=18, checkbox_height=18,
                                fg_color="#af6426").pack(fill="x", padx=6, pady=(12, 3))
                if not enabled.get():
                    return False
            else:
                heading(cs, en)
            ctk.CTkSegmentedButton(panel, variable=mode, values=["Offline", "Online"], command=refresh,
                                   selected_color="#855123", selected_hover_color="#986030",
                                   unselected_color=INSET).pack(fill="x", padx=6, pady=(2, 4))
            menu(model, online if mode.get() == "Online" else offline, refresh)
            return True
        if self.action == "3" and stage("Vytvořit nový obrázek", "Create a new image", app.complete_create_enabled,
                app.complete_create_mode, app.complete_create_model, app._online_generation_models(), OFFLINE_IMAGE_MODELS):
            heading("Zadání obrázku", "Image prompt")
            ctk.CTkEntry(panel, textvariable=app.complete_create_prompt, fg_color=INSET,
                         border_color=LINE).pack(fill="x", padx=6)
        if self.action in ("1", "3") and stage("Zvětšení", "Upscaling", app.complete_upscale_enabled,
                app.complete_upscale_mode, app.complete_upscale_model, ONLINE_UPSCALE_MODELS, app._offline_upscale_models()):
            if app.complete_upscale_mode.get() == "Offline":
                heading("Měřítko", "Scale")
                menu(app.upscale_multiplier, ("2x", "3x", "4x"))
                heading("Obnova obličejů", "Face restoration")
                ctk.CTkSlider(panel, variable=app.face_fix_weight, from_=0, to=1, number_of_steps=20,
                              progress_color=ACCENT).pack(fill="x", padx=10, pady=6)
        if self.action in ("2", "3") and stage("Metadata", "Metadata", app.complete_metadata_enabled,
                app.complete_metadata_mode, app.complete_metadata_model, app._online_metadata_models(), OFFLINE_METADATA_MODELS):
            if app.complete_metadata_mode.get() == "Online" and "Custom model" in app.complete_metadata_model.get():
                heading("ID modelu", "Model ID")
                ctk.CTkEntry(panel, textvariable=app.custom_model_name, fg_color=INSET,
                             border_color=LINE).pack(fill="x", padx=6)
        self.run_btn = button(panel, "", self.run, True)
        self.run_btn.pack(fill="x", padx=6, pady=(16, 5))
        def toggle_advanced():
            self.advanced = not self.advanced
            self.draw_settings()
        button(panel, self.tr("Pokročilé volby", "Advanced options"), toggle_advanced).pack(fill="x", padx=6, pady=3)
        if self.advanced:
            heading("Výpočetní zařízení", "Compute device")
            menu(app.compute_engine, app.t("opt_compute_engine"))
            if self.action != "2":
                heading("Velikost bloku", "Tile size")
                menu(app.tile_size, app.t("opt_tile_size"))
            ctk.CTkCheckBox(panel, text=self.tr("Omezit JPG na 46 MB", "Limit JPG to 46 MB"),
                            variable=app.limit_file_size).pack(fill="x", padx=6, pady=8)
        button(panel, self.tr("Nastavení a API klíče", "Settings and API keys"),
               lambda: app.select_page("settings")).pack(fill="x", padx=6, pady=(2, 8))
        self.controls()

    def run(self):
        if self.busy or not self.app.batch_queue or not self.settle_edits():
            return
        ids = list(self.tree.selection())
        options = self.app.processing_options()
        create = self.action == "3" and options["complete_create_enabled"]
        upscale = self.action == "1" or self.action == "3" and options["complete_upscale_enabled"]
        meta = self.action == "2" or self.action == "3" and options["complete_metadata_enabled"]
        if not ids and not create:
            return
        if self.action == "2" and any(self.rows[i].get("metadata") or self.rows[i].get("draft") for i in ids):
            if not messagebox.askyesno("MicrostockForge v3", self.tr(
                "Nahradit dosavadní metadata ve výběru novým návrhem AI?",
                "Replace existing metadata in the selection with a new AI suggestion?"), parent=self.app):
                return
        job = self.app.batch_queue
        options.update(mode="3", complete_create_enabled=create, complete_upscale_enabled=upscale,
                       complete_metadata_enabled=meta, _regenerate=self.action == "2", _selected=ids,
                       _workspace=True, _batch_path=str(job.path))
        self.app.start_processing_thread(options)
        if self.app.processing:
            self.close_drawer()
            self.controls()
        else:
            self.notice.configure(text=(self.app.activity_lines[-1] if self.app.activity_lines else "")[:180])

    def export(self):
        # Saving can filter rows out of the gallery after the user clicks Export.
        job, ids = self.app.batch_queue, self.tree.selection()
        if self.busy or not ids or job is None or not self.settle_edits():
            return
        affected = [Path(self.rows[i]["source"]).name for i in ids
                    if not export_skip_reason(self.rows[i]) and
                    any(iptc_text(word) != word for word in self.rows[i]["metadata"]["keywords"])]
        if affected:
            count = len(affected)
            sample = "\n".join(affected[:5]) + ("\n…" if count > 5 else "")
            if not messagebox.askyesno(
                    "IPTC · MicrostockForge v3",
                    self.tr(f"Počet fotek s dlouhými klíčovými slovy je {count}. V IPTC se tato slova zkrátí "
                            "na nejvýše 64 bajtů. V XMP zůstanou celá. Pokračovat v exportu?",
                            f"Photos with long keywords ({count}). IPTC will shorten these keywords to at most "
                            "64 bytes. XMP will keep the full text. Continue exporting?") + "\n\n" + sample,
                    parent=self.app, icon=messagebox.WARNING, default=messagebox.NO):
                return
        from microstock_utils import MAX_JPEG_BYTES
        limit_size = self.app.limit_file_size.get()
        self.app.review_exporting = True
        self.controls()
        self.notice.configure(text=self.tr("Exportuji JPG a CSV…", "Exporting JPG and CSV…"))
        def worker():
            failed = False
            try:
                paths = job.export(ids, lambda source, target: self.app.gui_process_image_ai(
                    source, False, None, None, limit_file_size=limit_size, output_path=target),
                    max_jpeg_bytes=MAX_JPEG_BYTES if limit_size else None)
                messages = [str(p) for p in paths]
            except Exception as exc:
                failed = True
                messages = [str(exc)]
            count = job.exported_count
            messages.extend(f"{name}: {reason}" for name, reason in job.export_errors)
            detail = "\n".join(messages)
            def done():
                self.app.review_exporting = False
                self.render()
                self.app.log(detail)
                self.notice.configure(text=self.tr(f"Exportováno {count}/{len(ids)} do JPG-v3",
                                                   f"Exported {count}/{len(ids)} to JPG-v3"))
                if failed or count != len(ids):
                    self.error(detail)
            self.app.run_on_ui(done)
        threading.Thread(target=worker, daemon=True).start()

    def activity(self, message):
        if self.log_window is not None and self.log_window.winfo_exists():
            self.log_view.configure(state="normal")
            self.log_view.insert("end", str(message) + "\n")
            self.log_view.see("end")
            self.log_view.configure(state="disabled")
        if self.app.processing:
            line = str(message).strip().splitlines()
            if line:
                self.notice.configure(text=line[-1][:140])

    def show_log(self):
        if self.log_window is not None and self.log_window.winfo_exists():
            self.log_window.lift()
            return
        self.log_window = ctk.CTkToplevel(self.app)
        self.log_window.title(self.tr("Protokol zpracování", "Processing activity"))
        self.log_window.geometry("760x420")
        self.log_window.transient(self.app)
        self.log_view = ctk.CTkTextbox(self.log_window, wrap="word", font=font(13))
        self.log_view.pack(fill="both", expand=True, padx=10, pady=10)
        self.log_view.insert("1.0", "\n".join(self.app.activity_lines))
        self.log_view.see("end")
        self.log_view.configure(state="disabled")

    def finished(self, success):
        self.render()
        self.selection_changed(force=True)
        status = self.tr("Zpracování dokončeno", "Processing complete") if success else (
            self.tr("Zastaveno", "Stopped") if self.app.stop_event.is_set() else
            self.tr("Zpracování se nezdařilo · viz Protokol", "Processing failed · see Activity"))
        self.notice.configure(text=status)

    def close_app(self):
        if self.busy:
            messagebox.showinfo("MicrostockForge v3", self.tr("Před zavřením dokončete nebo zastavte zpracování.",
                                "Finish or stop processing before closing."), parent=self.app)
            return
        if self.settle_edits(refresh=False):
            self.app.trends_stop.set()
            if self.lock is not None:
                self.lock.release()
            self.app.destroy()
