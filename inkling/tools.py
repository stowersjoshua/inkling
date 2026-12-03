"""The tool rail beside the page and the options strip below it."""

from __future__ import annotations

from gi.repository import GObject, Gtk

from .art import Tweak
from .vision import BG, HAIR, SKIN, TOP

TOOLS = [("move", "Move", "Move and zoom the picture"), ("face", "Face", "Move, resize or hide parts of a face"),
         ("areas", "Areas", "Paint what should be hair, skin, clothes or background"),
         ("pens", "Pens", "Draw your own lines"), ("lines", "Lines", "Remove lines, or bring back ones that were left out"),
         ("restore", "Restore", "Undo your touch-ups in one spot")]

# label, value, trail color
AREAS = [("Hair", HAIR, (0.2, 0.4, 0.95)), ("Skin", SKIN, (1, 0.6, 0.45)),
         ("Clothes", TOP, (0.2, 0.75, 0.4)), ("Background", BG, (0.95, 0.3, 0.3))]
PENS = [("Ink", "ink", (0, 0, 0)), ("White", "paper", (1, 1, 1))]
LINES = [("Remove", "remove", None), ("Bring back", "add", None)]
FEATURE_NAMES = {"eye0": "Eye", "eye1": "Eye", "brow0": "Eyebrow", "brow1": "Eyebrow", "nose": "Nose", "mouth": "Mouth"}


def _label(text, *css):
    lab = Gtk.Label(label=text)
    for c in css:
        lab.add_css_class(c)
    return lab


class Tools(GObject.Object):
    __gsignals__ = {
        "changed": (GObject.SignalFlags.RUN_FIRST, None, ()),         # another tool or option
        "tweaked": (GObject.SignalFlags.RUN_FIRST, None, (str, object)),  # a face control: name, value
        "fit": (GObject.SignalFlags.RUN_FIRST, None, ()),
        "restore-all": (GObject.SignalFlags.RUN_FIRST, None, ()),
    }

    def __init__(self):
        super().__init__()
        self.tool = "move"
        self.value = dict(areas=HAIR, pens="ink", lines="remove")
        self.sizes = dict(areas=34.0, pens=5.0, restore=44.0)
        self.snap = True
        self._syncing = False
        self._scales: dict[str, Gtk.Scale] = {}
        self._build_rail()
        self._build_strip()

    # -- rail --------------------------------------------------------------

    def _build_rail(self):
        self.rail = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4, halign=Gtk.Align.CENTER, valign=Gtk.Align.CENTER)
        self.rail.add_css_class("rail")
        self.buttons, self.captions = {}, []
        first = None
        for i, (key, name, tip) in enumerate(TOOLS):
            box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
            box.append(Gtk.Image(icon_name=f"inkling-{key}-symbolic"))
            caption = _label(name, "caption")
            box.append(caption)
            self.captions.append(caption)
            b = Gtk.ToggleButton(child=box, tooltip_text=f"{tip} ({i + 1})")
            b.update_property([Gtk.AccessibleProperty.LABEL], [name])
            b.add_css_class("flat")
            if first: b.set_group(first)
            else: first = b
            b.connect("toggled", self._on_tool, key)
            self.rail.append(b)
            self.buttons[key] = b

    def _on_tool(self, button, key):
        if button.get_active():
            self.tool = key
            if hasattr(self, "strip"):
                self.pages.set_visible_child_name(key)
            self.emit("changed")

    def pick(self, key):
        self.buttons[key].set_active(True)

    # -- strip -------------------------------------------------------------

    def _build_strip(self):
        self.pages = Gtk.Stack(transition_type=Gtk.StackTransitionType.CROSSFADE, transition_duration=120,
                               hhomogeneous=False, halign=Gtk.Align.CENTER)
        self.strip = Gtk.ScrolledWindow(child=self.pages, vscrollbar_policy=Gtk.PolicyType.NEVER,
                                        hscrollbar_policy=Gtk.PolicyType.EXTERNAL)
        self.strip.add_css_class("strip")

        row = self._page("move")
        row.append(_label("Drag to move, scroll to zoom", "dim-label"))
        row.append(self._button("Fit to page", "fit"))

        row = self._page("face")
        self.face_hint = _label("Click an eye, eyebrow, nose or mouth", "dim-label")
        row.append(self.face_hint)
        self.face_box = Gtk.Box(spacing=12, visible=False)
        self.face_name = _label("", "heading")
        self.face_box.append(self.face_name)
        self.face_size = self._scale(0.4, 2, 0.02, "Size")
        self.face_size.connect("value-changed", lambda s: self._tweak("size", s.get_value()))
        self.face_smile = self._scale(-1.5, 2, 0.05, "Smile")
        self.face_smile.add_mark(0, Gtk.PositionType.BOTTOM, None)
        self.face_smile.connect("value-changed", lambda s: self._tweak("smile", s.get_value()))
        self.face_box.append(self._titled("Size", self.face_size))
        self.smile_box = self._titled("Smile", self.face_smile)
        self.face_box.append(self.smile_box)
        self.face_hide = Gtk.ToggleButton(label="Hide", valign=Gtk.Align.CENTER)
        self.face_hide.connect("toggled", lambda b: self._tweak("hidden", b.get_active()))
        self.face_box.append(self.face_hide)
        reset = Gtk.Button(label="Reset", valign=Gtk.Align.CENTER)
        reset.connect("clicked", lambda _b: self._tweak("reset", True))
        self.face_box.append(reset)
        row.append(self.face_box)

        row = self._page("areas")
        row.append(self._choice("areas", AREAS))
        row.append(self._size("areas", 8, 120))
        snap = Gtk.CheckButton(label="Follow edges", active=True, tooltip_text="Line your strokes up with edges in the photo")
        snap.connect("toggled", lambda b: setattr(self, "snap", b.get_active()))
        row.append(snap)

        row = self._page("pens")
        row.append(self._choice("pens", PENS))
        row.append(self._size("pens", 1, 40))

        row = self._page("lines")
        row.append(self._choice("lines", LINES))
        self.lines_hint = _label("", "dim-label")
        row.append(self.lines_hint)

        row = self._page("restore")
        row.append(_label("Brush over a touch-up to undo it", "dim-label"))
        row.append(self._size("restore", 8, 120))
        row.append(self._button("Undo all touch-ups", "restore-all"))

    def _page(self, name):
        row = Gtk.Box(spacing=14, margin_start=12, margin_end=12, halign=Gtk.Align.CENTER)
        self.pages.add_named(row, name)
        return row

    def _button(self, label, signal):
        b = Gtk.Button(label=label, valign=Gtk.Align.CENTER)
        b.connect("clicked", lambda _b: self.emit(signal))
        return b

    def _scale(self, lo, hi, step, name):
        s = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, lo, hi, step)
        s.set_size_request(110, -1)
        s.set_valign(Gtk.Align.CENTER)
        s.update_property([Gtk.AccessibleProperty.LABEL], [name])
        return s

    def _titled(self, title, widget):
        box = Gtk.Box(spacing=2)
        box.append(_label(title, "dim-label"))
        box.append(widget)
        return box

    def _size(self, tool, lo, hi):
        s = self._scale(lo, hi, 1, "Brush size")
        s.set_value(self.sizes[tool])
        self._scales[tool] = s

        def changed(s):
            self.sizes[tool] = s.get_value()
            self.emit("changed")
        s.connect("value-changed", changed)
        return self._titled("Size", s)

    def _choice(self, tool, options):
        box = Gtk.Box(valign=Gtk.Align.CENTER)
        box.add_css_class("linked")
        first = None
        for name, value, _color in options:
            b = Gtk.ToggleButton(label=name)
            if first: b.set_group(first)
            else: first = b
            b.set_active(value == self.value[tool])

            def toggled(b, value=value):
                if b.get_active():
                    self.value[tool] = value
                    self.emit("changed")
            b.connect("toggled", toggled)
            box.append(b)
        return box

    def resize(self, step):
        """Make the current brush a little bigger or smaller."""
        if self.tool in self._scales:
            s = self._scales[self.tool]
            s.set_value(s.get_value() * (1.2 if step > 0 else 1 / 1.2) + step * 0.5)

    @property
    def color(self):
        options = {"areas": AREAS, "pens": PENS}.get(self.tool, [])
        return next((c for _n, v, c in options if v == self.value[self.tool]), (0.1, 0.45, 0.95))

    # -- faces -------------------------------------------------------------

    def _tweak(self, name, value):
        if not self._syncing:
            self.emit("tweaked", name, value)

    def show_feature(self, key: str | None, tweak: Tweak):
        self._syncing = True
        self.face_hint.set_visible(key is None)
        self.face_box.set_visible(key is not None)
        if key:
            name = key.split(":")[1]
            self.face_name.set_label(FEATURE_NAMES[name])
            self.face_size.set_value(tweak.size)
            self.face_smile.set_value(tweak.smile)
            self.smile_box.set_visible(name == "mouth")
            self.face_hide.set_active(tweak.hidden)
        self._syncing = False

    def set_hint(self, text):
        self.lines_hint.set_label(text)
