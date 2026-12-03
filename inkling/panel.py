"""The sidebar: looks, colors, drawing style and page shape."""

from __future__ import annotations

from gi.repository import Adw, Gdk, GObject, Gtk

from .art import Look
from .looks import BACKGROUNDS, LOOKS, apply

# name, aspect (None = the photo's own), output pixels or None
PAGES = [("Same as photo", None, None), ("Square", 1.0, (3600, 3600)), ("Portrait 4:5", 0.8, (3200, 4000)),
         ("Letter sheet", 8.5 / 11, (2550, 3300)), ("Letter sheet, wide", 11 / 8.5, (3300, 2550)),
         ("A4 sheet", 210 / 297, (2480, 3508)), ("A4 sheet, wide", 297 / 210, (3508, 2480)),
         ("Photo print 4×6", 4 / 6, (2400, 3600)), ("Photo print 6×4", 6 / 4, (3600, 2400)),
         ("Phone wallpaper", 1290 / 2796, (1290, 2796))]
CLOTHES = [("ink", "Solid"), ("paper", "White"), ("pattern", "Pattern"), ("accent", "Tint")]


def to_hex(c: Gdk.RGBA) -> str:
    return "#%02x%02x%02x" % tuple(round(v * 255) for v in (c.red, c.green, c.blue))


class Panel(Adw.Bin):
    __gsignals__ = {
        "changed": (GObject.SignalFlags.RUN_FIRST, None, (object,)),  # dict of Look values
        "look": (GObject.SignalFlags.RUN_FIRST, None, (object,)),
        "page": (GObject.SignalFlags.RUN_FIRST, None, ()),
    }

    def __init__(self):
        super().__init__()
        self._syncing = False
        view = Adw.ToolbarView()
        view.add_top_bar(Adw.HeaderBar(show_title=False))
        page = Adw.PreferencesPage()
        view.set_content(page)
        self.set_child(view)
        for group in (self._looks(), self._swatches(), self._colors(), self._drawing(), self._shape()):
            page.add(group)

    def _change(self, **values):
        if not self._syncing:
            self.emit("changed", values)

    def _looks(self):
        group = Adw.PreferencesGroup(title="Look")
        grid = Gtk.Grid(column_spacing=6, row_spacing=6, column_homogeneous=True)
        self.looks = []
        for i, (name, values) in enumerate(LOOKS):
            box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=3)
            pic = Gtk.Picture(content_fit=Gtk.ContentFit.COVER, overflow=Gtk.Overflow.HIDDEN)
            pic.set_size_request(86, 86)
            box.append(pic)
            caption = Gtk.Label(label=name)
            caption.add_css_class("caption")
            box.append(caption)
            b = Gtk.ToggleButton(child=box)
            b.update_property([Gtk.AccessibleProperty.LABEL], [name])
            b.add_css_class("flat")
            b.add_css_class("look")
            if self.looks: b.set_group(self.looks[0][0])
            b.connect("clicked", lambda _b, v=values: self.emit("look", v))
            self.looks.append((b, pic, values))
            grid.attach(b, i % 3, i // 3, 1, 1)
        group.add(grid)
        return group

    def _swatches(self):
        group = Adw.PreferencesGroup(title="Colors")
        row = Gtk.Box(spacing=7, halign=Gtk.Align.CENTER)
        for name, value in BACKGROUNDS:
            b = Gtk.Button(tooltip_text=f"{name} background")
            b.add_css_class("swatch")
            css = Gtk.CssProvider()
            css.load_from_string(f"button {{ background: {value}; }}")
            b.get_style_context().add_provider(css, Gtk.STYLE_PROVIDER_PRIORITY_USER)
            b.connect("clicked", lambda _b, v=value: self._change(background=v))
            row.append(b)
        group.add(row)
        return group

    def _colors(self):
        group = Adw.PreferencesGroup()
        self.colors = {}
        for key, label in (("background", "Background"), ("ink", "Ink"), ("paper", "Paper"), ("accent", "Clothing tint")):
            r = Adw.ActionRow(title=label)
            b = Gtk.ColorDialogButton(dialog=Gtk.ColorDialog(with_alpha=False, title=label), valign=Gtk.Align.CENTER)
            b.connect("notify::rgba", lambda b, _p, k=key: self._change(**{k: to_hex(b.get_rgba())}))
            r.add_suffix(b)
            r.set_activatable_widget(b)
            group.add(r)
            self.colors[key] = b
        return group

    def _drawing(self):
        group = Adw.PreferencesGroup(title="Drawing")
        self.sliders, self.choices = {}, {}
        for key, label, lo, hi in (("line", "Line weight", 0.3, 2.2), ("detail", "Detail", 0, 1),
                                   ("smoothness", "Smoothness", 0, 1), ("shine", "Hair strands", 0, 1)):
            r = Adw.ActionRow(title=label)
            s = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, lo, hi, 0.05)
            s.set_size_request(170, -1)
            s.set_valign(Gtk.Align.CENTER)
            s.update_property([Gtk.AccessibleProperty.LABEL], [label])
            s.connect("value-changed", lambda s, k=key: self._change(**{k: round(s.get_value(), 3)}))
            r.add_suffix(s)
            group.add(r)
            self.sliders[key] = s
        for key, label, options in (("hair", "Hair", [("solid", "Solid"), ("strands", "Line drawing")]),
                                    ("top", "Top", CLOTHES), ("bottom", "Bottoms", CLOTHES),
                                    ("scene", "Backdrop", [("flat", "Plain color"), ("lines", "Line drawing"), ("tones", "Shaded scene")])):
            r = Adw.ComboRow(title=label, model=Gtk.StringList.new([o[1] for o in options]))
            r.connect("notify::selected", lambda r, _p, k=key, o=options: self._change(**{k: o[r.get_selected()][0]}))
            group.add(r)
            self.choices[key] = (r, [o[0] for o in options])
        self.lashes = Adw.SwitchRow(title="Lash marks", subtitle="Three little dots under each eye")
        self.lashes.connect("notify::active", lambda r, _p: self._change(lashes=r.get_active()))
        group.add(self.lashes)
        return group

    def _shape(self):
        group = Adw.PreferencesGroup(title="Page")
        self.pages = list(PAGES)
        seen = set()
        for m in Gdk.Display.get_default().get_monitors():
            g, k = m.get_geometry(), m.get_scale()
            size = (round(g.width * k), round(g.height * k))
            if size not in seen:
                seen.add(size)
                self.pages.insert(1, (f"My screen ({size[0]}×{size[1]})", size[0] / size[1], size))
        self.page_row = Adw.ComboRow(title="Shape", model=Gtk.StringList.new([p[0] for p in self.pages]))
        self.page_row.connect("notify::selected", lambda *_: self._syncing or self.emit("page"))
        group.add(self.page_row)
        return group

    @property
    def page(self):
        return self.pages[self.page_row.get_selected()]

    def choose_page(self, name: str):
        """Quietly select a page shape, if this computer has it."""
        self._syncing = True
        self.page_row.set_selected(next((i for i, p in enumerate(self.pages) if p[0] == name), 0))
        self._syncing = False

    def sync(self, look: Look, suggested: tuple[str, str]):
        self._syncing = True
        for k, b in self.colors.items():
            c = Gdk.RGBA()
            c.parse(getattr(look, k))
            b.set_rgba(c)
        for k, s in self.sliders.items():
            s.set_value(getattr(look, k))
        for k, (r, keys) in self.choices.items():
            r.set_selected(keys.index(getattr(look, k)))
        self.lashes.set_active(look.lashes)
        for b, _pic, values in self.looks:
            b.set_active(apply(look, values, *suggested) == look)
        self._syncing = False
