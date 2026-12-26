"""Scrollable thumbnail gallery with stable image IDs and extended selection."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk

from PIL import Image, ImageOps, ImageTk
from pathlib import Path
from microstock_utils import RAW_EXTENSIONS, open_stock_image, profiled_rgb, upright_image


class ThumbnailGallery(tk.Canvas):
    def __init__(self, master, *, scale=1.0, dark=True, **kwargs):
        self.dark = dark
        self.scale = scale
        self.background = "#171c22" if dark else "#edf2f7"
        super().__init__(master, background=self.background, highlightthickness=0,
                         takefocus=True, **kwargs)
        self.rows = {}
        self.enabled = True
        self.selected = set()
        self.anchor_id = None
        self.focused_id = None
        self.cache = OrderedDict()
        self.workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="thumbnail")
        self.requests = {}
        self.previews = {}
        self.poll_id = None
        self.columns = 1
        self.min_cell_width, self.cell_height = int(162 * scale), int(167 * scale)
        self.cell_width = self.min_cell_width
        self.pending_draw = None
        self.bind("<Configure>", self._schedule_draw)
        self.bind("<Button-1>", self._click)
        self.bind("<Control-a>", self._all)
        self.bind("<Command-a>", self._all)
        self.bind("<MouseWheel>", self._wheel)
        self.bind("<Button-4>", lambda e: self._scroll(-1))
        self.bind("<Button-5>", lambda e: self._scroll(1))
        for key in ("Left", "Right", "Up", "Down"):
            self.bind(f"<{key}>", self._arrow)
        self.bind("<Destroy>", self._destroy, add="+")

    def set_theme(self, dark):
        if dark != self.dark:
            self.dark = dark
            self.background = "#171c22" if dark else "#edf2f7"
            self.configure(background=self.background)
            self._schedule_draw()

    def _destroy(self, event):
        if event.widget is self:
            for timer in (self.pending_draw, self.poll_id):
                if timer is not None:
                    self.after_cancel(timer)
            self.workers.shutdown(wait=False, cancel_futures=True)
            self.previews.clear()

    def get_children(self):
        return tuple(self.rows)

    def exists(self, ident):
        return ident in self.rows

    def insert(self, parent, position, *, iid, values):
        self.rows[iid] = {"values": values, "path": None}
        self._schedule_draw()

    def item(self, ident, *, values):
        self.rows[ident]["values"] = values
        self._schedule_draw()

    def set_source(self, ident, path):
        path = str(path)
        if self.rows[ident]["path"] != path:
            self.rows[ident]["path"] = path
            self.cache.pop(ident, None)
            self._schedule_draw()

    def delete(self, *ids):
        for ident in ids:
            self.rows.pop(ident, None)
            self.cache.pop(ident, None)
            self.selected.discard(ident)
        self._schedule_draw()

    def selection(self):
        return tuple(ident for ident in self.rows if ident in self.selected)

    def selection_set(self, ids):
        if isinstance(ids, str):
            ids = (ids,)
        selected = set(ids).intersection(self.rows)
        if selected != self.selected:
            self.selected = selected
            self.event_generate("<<TreeviewSelect>>", when="tail")
            self._schedule_draw()

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)

    def _all(self, event=None):
        if not self.enabled:
            return "break"
        self.selection_set(self.get_children())
        return "break"

    def _choose(self, ident, state):
        self.focused_id = ident
        ids = self.get_children()
        if state & 1 and self.anchor_id in self.rows:
            a, b = sorted((ids.index(self.anchor_id), ids.index(ident)))
            selection = set(ids[a:b + 1])
            self.selection_set(selection | self.selected if state & 4 else selection)
        elif state & 4:
            self.selection_set(self.selected ^ {ident})
            self.anchor_id = ident
        else:
            self.selection_set((ident,))
            self.anchor_id = ident

    def _click(self, event):
        if not self.enabled:
            return
        self.focus_set()
        column = int(self.canvasx(event.x) // self.cell_width)
        row = int(self.canvasy(event.y) // self.cell_height)
        index = row * self.columns + column
        ids = self.get_children()
        if column < self.columns and 0 <= index < len(ids):
            self._choose(ids[index], event.state)

    def _arrow(self, event):
        if not self.enabled:
            return "break"
        ids = self.get_children()
        if not ids:
            return "break"
        current = self.focused_id if self.focused_id in self.rows else next(iter(self.selection()), ids[0])
        offset = {"Left": -1, "Right": 1, "Up": -self.columns, "Down": self.columns}[event.keysym]
        index = max(0, min(len(ids) - 1, ids.index(current) + offset))
        self._choose(ids[index], event.state)
        top = (index // self.columns) * self.cell_height
        if top < self.canvasy(0) or top + self.cell_height > self.canvasy(self.winfo_height()):
            total = max(1, ((len(ids) + self.columns - 1) // self.columns) * self.cell_height)
            self.yview_moveto(top / total)
        return "break"

    def _wheel(self, event):
        return self._scroll(-1 if event.delta > 0 else 1)

    def _scroll(self, units):
        self.yview_scroll(units, "units")
        return "break"

    def yview(self, *args):
        result = super().yview(*args)
        if args:
            self._schedule_draw()
        return result

    def yview_scroll(self, number, what):
        super().yview_scroll(number, what)
        self._schedule_draw()

    def yview_moveto(self, fraction):
        super().yview_moveto(fraction)
        self._schedule_draw()

    def _schedule_draw(self, event=None):
        if self.pending_draw is None:
            self.pending_draw = self.after_idle(self._draw)

    @staticmethod
    def preview_image(path, size):
        if Path(path).suffix.lower() in RAW_EXTENSIONS:
            import io
            import rawpy
            with rawpy.imread(str(path)) as raw:
                try:
                    thumb = raw.extract_thumb()
                    if thumb.format == rawpy.ThumbFormat.JPEG:
                        with Image.open(io.BytesIO(thumb.data)) as source:
                            image = ImageOps.exif_transpose(source).convert("RGB")
                    else:
                        image = Image.fromarray(thumb.data)
                except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
                    image = Image.fromarray(raw.postprocess(half_size=True, use_camera_wb=True))
        else:
            with open_stock_image(path) as source:
                source.draft("RGB", size)
                image = upright_image(source)
                image.thumbnail(size)
                return profiled_rgb(image)
        image.thumbnail(size)
        return image.convert("RGB")

    def _thumbnail(self, ident):
        if ident in self.cache:
            self.cache.move_to_end(ident)
            return self.cache[ident]
        path = self.rows[ident]["path"]
        if not path:
            return None
        if ident not in self.requests:
            size = (max(1, self.cell_width - int(18 * self.scale)), int(104 * self.scale))
            future = self.workers.submit(self.preview_image, path, size)
            self.requests[ident] = (path, self.cell_width, future)
        if self.poll_id is None:
            self.poll_id = self.after(40, self._collect)
        return None

    def cancel_preview(self, owner):
        previous = self.previews.pop(owner, None)
        if previous:
            previous[0].cancel()

    def request_preview(self, owner, path, size, on_ready):
        self.cancel_preview(owner)
        self.previews[owner] = (self.workers.submit(self.preview_image, path, size), on_ready)
        if self.poll_id is None:
            self.poll_id = self.after(40, self._collect)

    def _collect(self):
        self.poll_id = None
        changed = False
        for ident, (path, width, future) in list(self.requests.items()):
            if not future.done():
                continue
            del self.requests[ident]
            if self.rows.get(ident, {}).get("path") != path or width != self.cell_width:
                changed = True
                continue
            try:
                self.cache[ident] = ImageTk.PhotoImage(future.result(), master=self)
            except Exception:
                self.cache[ident] = None
            changed = True
        while len(self.cache) > 128:
            self.cache.popitem(last=False)
        for owner, (future, on_ready) in list(self.previews.items()):
            if not owner.winfo_exists():
                self.cancel_preview(owner)
            elif future.done():
                del self.previews[owner]
                on_ready(future)
        if self.requests or self.previews:
            self.poll_id = self.after(40, self._collect)
        if changed:
            self._schedule_draw()

    def _draw(self):
        self.pending_draw = None
        super().delete("all")
        self.columns = max(1, self.winfo_width() // self.min_cell_width)
        width = max(1, self.winfo_width() // self.columns)
        if width != self.cell_width:
            self.cell_width = width
            self.cache.clear()
        ids = self.get_children()
        total_rows = (len(ids) + self.columns - 1) // self.columns
        self.configure(scrollregion=(0, 0, self.columns * self.cell_width, total_rows * self.cell_height),
                       yscrollincrement=max(1, self.cell_height // 3))
        first = max(0, int(self.canvasy(0) // self.cell_height))
        last = min(total_rows, int(self.canvasy(self.winfo_height()) // self.cell_height) + 1)
        visible = set(ids[first * self.columns:last * self.columns])
        for ident in self.requests.keys() - visible:
            if self.requests[ident][2].cancel():
                del self.requests[ident]
        dark = self.dark
        for index in range(first * self.columns, min(len(ids), last * self.columns)):
            ident = ids[index]
            x, y = (index % self.columns) * self.cell_width, (index // self.columns) * self.cell_height
            pad = int(5 * self.scale)
            selected = ident in self.selected
            self.create_rectangle(x + pad, y + pad, x + self.cell_width - pad, y + self.cell_height - pad,
                                  fill=("#372f27" if dark else "#fff3dd") if selected else ("#242a31" if dark else "#ffffff"),
                                  outline="#ffae58" if selected else ("#333a44" if dark else "#d5deea"), width=2 if selected else 1)
            photo = self._thumbnail(ident)
            center = x + self.cell_width / 2
            if photo:
                self.create_image(center, y + 62 * self.scale, image=photo)
            else:
                self.create_text(center, y + 62 * self.scale, text="▧", fill="#94a3b8",
                                 font=("Segoe UI", -int(32 * self.scale)))
            name, status, error = self.rows[ident]["values"]
            label = name if len(name) <= 23 else name[:20] + "…"
            left = x + int(12 * self.scale)
            self.create_text(left, y + 128 * self.scale, anchor="w", text=label, fill="#f1f5f9" if dark else "#172033",
                             font=("Segoe UI", -int(13 * self.scale)))
            self.create_text(left, y + 148 * self.scale, anchor="w", text=("!  " if error else "") + status,
                             fill=("#fca5a5" if dark else "#b91c1c") if error else ("#b4bfca" if dark else "#526176"), width=self.cell_width - 12,
                             font=("Segoe UI", -int(11 * self.scale)))
