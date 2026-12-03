from __future__ import annotations

import sys
import threading
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk

from . import APP_ID
from .vision import Vision
from .window import Window

CSS = """
.look { padding: 4px; border-radius: 12px; }
.look:checked { background: alpha(@accent_bg_color, .25); box-shadow: inset 0 0 0 2px @accent_color; }
.look picture { border-radius: 8px; }
.swatch { min-width: 26px; min-height: 26px; padding: 0; border-radius: 99px; box-shadow: inset 0 0 0 1px alpha(currentColor, .2); }
.swatch:hover { transform: scale(1.12); }
.stage { background: shade(@window_bg_color, .95); }
.rail { padding: 8px; }
.rail button { padding: 9px 6px 7px; min-width: 46px; border-radius: 12px; }
.rail button:checked { background: alpha(@accent_bg_color, .18); color: @accent_color; }
.strip { min-height: 54px; }
.drop-here { box-shadow: inset 0 0 0 3px @accent_color; }
.welcome .icon { -gtk-icon-size: 144px; }
"""


class App(Adw.Application):
    def __init__(self):
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.HANDLES_OPEN)
        self.vision = Vision()

    def do_startup(self):
        Adw.Application.do_startup(self)
        display = Gdk.Display.get_default()
        css = Gtk.CssProvider()
        css.load_from_string(CSS)
        Gtk.StyleContext.add_provider_for_display(display, css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        Gtk.IconTheme.get_for_display(display).add_search_path(str(Path(__file__).parent / "icons"))
        threading.Thread(target=self.vision.warm_up, daemon=True).start()

    def do_activate(self):
        (self.get_active_window() or Window(self, self.vision)).present()

    def do_open(self, files, _n, _hint):
        self.do_activate()
        self.get_active_window().load_file(files[0])


def main():
    GLib.set_application_name("Inkling")
    return App().run(sys.argv)
