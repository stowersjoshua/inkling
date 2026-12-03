"""Background drawing, and pictures in and out of GTK."""

from __future__ import annotations

import threading
import traceback

import cairo
import numpy as np
from gi.repository import Gdk, GdkPixbuf, GLib
from PIL import Image

from .vision import load_photo

try:  # phone photos
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass


class Painter(threading.Thread):
    """Draws in the background. Only the newest request of each kind is kept."""

    def __init__(self):
        super().__init__(daemon=True)
        self._jobs: dict = {}
        self._wake = threading.Condition()
        self.start()

    def ask(self, kind, work, done):
        with self._wake:
            self._jobs.pop(kind, None)
            self._jobs[kind] = (work, done)
            self._wake.notify()

    def forget(self, kind):
        with self._wake:
            self._jobs.pop(kind, None)

    def run(self):
        while True:
            with self._wake:
                while not self._jobs:
                    self._wake.wait()
                kind = "view" if "view" in self._jobs else next(iter(self._jobs))
                work, done = self._jobs.pop(kind)
            in_background(work, done, wait=True)


def in_background(work, done, wait=False):
    """Run work() off the main thread, then done(result, error) on it."""
    def run():
        try:
            result, error = work(), None
        except Exception as e:
            traceback.print_exc()
            result, error = None, e
        GLib.idle_add(lambda: done(result, error) and False)
    if wait:
        run()
    else:
        threading.Thread(target=run, daemon=True).start()


def texture(surface: cairo.ImageSurface) -> Gdk.Texture:
    return Gdk.MemoryTexture.new(surface.get_width(), surface.get_height(), Gdk.MemoryFormat.B8G8R8X8,
                                 GLib.Bytes.new(bytes(surface.get_data())), surface.get_stride())


def open_image(path: str) -> np.ndarray:
    try:
        return load_photo(path)
    except Exception:  # an unusual format: let the desktop's own loaders try
        pb = GdkPixbuf.Pixbuf.new_from_file(path).apply_embedded_orientation()
        mode = "RGBA" if pb.get_has_alpha() else "RGB"
        return load_photo(Image.frombytes(mode, (pb.get_width(), pb.get_height()),
                                          pb.get_pixels(), "raw", mode, pb.get_rowstride()))
