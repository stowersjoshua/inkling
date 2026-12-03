"""The page on screen, and everything the pointer can do to it."""

from __future__ import annotations

import cairo
import numpy as np
from gi.repository import Gdk, GObject, Graphene, Gsk, Gtk

from .framing import View

RED, VIOLET, BLUE = (0.93, 0.2, 0.23), (0.85, 0.15, 0.85), (0.1, 0.45, 0.95)


class Stage(Gtk.Widget):
    """Shows the page. `mode` decides what dragging does: move, brush, pick or face."""

    __gsignals__ = {
        "moved": (GObject.SignalFlags.RUN_FIRST, None, (float, float, float, float, float)),
        "brushed": (GObject.SignalFlags.RUN_FIRST, None, (object,)),
        "picked": (GObject.SignalFlags.RUN_FIRST, None, (object,)),
        "selected": (GObject.SignalFlags.RUN_FIRST, None, ()),
        "nudged": (GObject.SignalFlags.RUN_FIRST, None, (float, float, float, int)),  # dx, dy, size, which drag
        "resized": (GObject.SignalFlags.RUN_FIRST, None, ()),
        "reframe": (GObject.SignalFlags.RUN_FIRST, None, ()),
    }

    def __init__(self):
        super().__init__(hexpand=True, vexpand=True, focusable=True, overflow=Gtk.Overflow.HIDDEN)
        self.add_css_class("stage")
        self.picture: Gdk.Texture | None = None
        self.aspect = 1.0
        self.view = View(0, 0, 1)
        self.mode = "move"
        self.color = (0, 0, 0)            # of the brush trail
        self.brush_size = 30.0            # on-screen pixels
        self.pick_color = RED
        self.hint_lines = False           # show every line that can be picked
        self.features: dict[str, tuple] = {}
        self.hidden: set[str] = set()
        self.selected: str | None = None
        self._hover: str | None = None
        self._grip = False
        self._serial = 0
        self._picked: list[np.ndarray] = []
        self._trail: list = []
        self._settling: tuple | None = None  # a finished stroke, until the picture catches up
        self._pointer = None
        self._start = self._last = (0.0, 0.0)
        self._pinch = 1.0
        self.set_lines([])

        for button in (Gdk.BUTTON_PRIMARY, Gdk.BUTTON_MIDDLE):
            drag = Gtk.GestureDrag(button=button)
            pan = button == Gdk.BUTTON_MIDDLE  # works with every tool
            drag.connect("drag-begin", self._begin, pan)
            drag.connect("drag-update", self._update, pan)
            drag.connect("drag-end", self._end, pan)
            self.add_controller(drag)
        click = Gtk.GestureClick()
        click.connect("pressed", lambda g, n, x, y: n == 2 and self.mode == "move" and self.emit("reframe"))
        self.add_controller(click)
        scroll = Gtk.EventControllerScroll(flags=Gtk.EventControllerScrollFlags.VERTICAL)
        scroll.connect("scroll", self._scroll)
        self.add_controller(scroll)
        pinch = Gtk.GestureZoom()
        pinch.connect("begin", lambda *_: setattr(self, "_pinch", 1.0))
        pinch.connect("scale-changed", self._pinched)
        self.add_controller(pinch)
        motion = Gtk.EventControllerMotion()
        motion.connect("motion", self._motion)
        motion.connect("leave", lambda *_: self._motion(None, None, None))
        self.add_controller(motion)

    # -- where things are --------------------------------------------------

    def page(self):
        """x, y, width and height of the page on screen."""
        w, h = self.get_width(), self.get_height()
        m = 24 if min(w, h) > 400 else 10
        pw = max(10, min(w - 2 * m, (h - 2 * m) * self.aspect))
        ph = pw / self.aspect
        return (w - pw) / 2, (h - ph) / 2, pw, ph

    @property
    def zoom(self):
        """Screen pixels per photo pixel."""
        return self.page()[2] / self.view.span

    def to_photo(self, points):
        x, y, w, h = self.page()
        return (np.asarray(points, np.float64) - [x + w / 2, y + h / 2]) / self.zoom + [self.view.cx, self.view.cy]

    def to_screen(self, points):
        x, y, w, h = self.page()
        return (np.asarray(points, np.float64) - [self.view.cx, self.view.cy]) * self.zoom + [x + w / 2, y + h / 2]

    def show(self, picture, view):
        self.picture, self.view, self._settling = picture, view, None
        self.queue_draw()

    def set_mode(self, mode):
        self.mode = mode
        self._near = self._hover = None
        self._picked, self._trail = [], []
        self._update_cursor()
        self.queue_draw()

    def set_lines(self, lines):
        """The lines that can be picked, in photo pixels."""
        self.lines, self._near = lines, None
        self._ends = np.cumsum([len(p) for p in lines])
        self._points = np.vstack(lines) if len(lines) else np.empty((0, 2))
        self.queue_draw()

    def _line_at(self, x, y):
        """The line nearest the pointer, if one is close enough to mean it."""
        if not len(self._points):
            return None
        d = np.linalg.norm(self._points - self.to_photo([x, y]), axis=1)
        i = int(d.argmin())
        return self.lines[int(np.searchsorted(self._ends, i, side="right"))] if d[i] * self.zoom < 12 else None

    def _feature_at(self, x, y):
        best = None
        for key, box in self.features.items():
            (x0, y0), (x1, y1) = self.to_screen([box[:2], box[2:]])
            if x0 - 6 < x < x1 + 6 and y0 - 6 < y < y1 + 6:
                far = np.hypot(x - (x0 + x1) / 2, y - (y0 + y1) / 2)
                if best is None or far < best[0]:
                    best = (far, key)
        return best and best[1]

    def _corner(self):
        box = self.features.get(self.selected)
        return None if box is None else self.to_screen(box[2:])

    # -- drawing -----------------------------------------------------------

    def do_size_allocate(self, w, h, b):
        self.emit("resized")

    def do_snapshot(self, snap):
        if self.picture is None:
            return
        x, y, w, h = self.page()
        rect = Graphene.Rect().init(x, y, w, h)
        rounded = Gsk.RoundedRect()
        rounded.init_from_rect(rect, 2)
        shade = Gdk.RGBA()
        shade.parse("rgba(0,0,0,0.28)")
        snap.append_outset_shadow(rounded, shade, 0, 4, 0, 18)
        snap.append_scaled_texture(self.picture, Gsk.ScalingFilter.LINEAR, rect)
        if self.mode == "pick":
            self._draw_lines(snap.append_cairo(rect))
        elif self.mode == "face":
            self._draw_boxes(snap.append_cairo(rect))
        everywhere = Graphene.Rect().init(0, 0, self.get_width(), self.get_height())
        strokes = [(self._trail, self.brush_size, self.color)] if self._trail else []
        strokes += [self._settling] if self._settling else []
        if strokes or (self.mode == "brush" and self._pointer):
            ctx = snap.append_cairo(everywhere)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.set_line_join(cairo.LINE_JOIN_ROUND)
            for trail, size, color in strokes:
                ctx.set_source_rgba(*color, 0.6)
                ctx.set_line_width(size)
                for q in trail[:1] + trail:
                    ctx.line_to(*q)
                ctx.stroke()
            if self.mode == "brush" and self._pointer:
                for color, width in ((0, 2.5), (1, 1)):
                    ctx.set_source_rgba(color, color, color, 0.8)
                    ctx.set_line_width(width)
                    ctx.arc(*self._pointer, self.brush_size / 2, 0, 6.2832)
                    ctx.stroke()

    def _draw_lines(self, ctx):
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        marked = self._picked + ([self._near] if self._near is not None else [])
        for lines, alpha, width in ((self.lines if self.hint_lines else [], 0.55, 2), (marked, 0.9, 5)):
            ctx.set_source_rgba(*self.pick_color, alpha)
            ctx.set_line_width(width)
            for line in lines:
                for q in self.to_screen(line):
                    ctx.line_to(*q)
                ctx.stroke()

    def _draw_boxes(self, ctx):
        for key, box in self.features.items():
            (x0, y0), (x1, y1) = self.to_screen([box[:2], box[2:]])
            r, on = 5, key == self.selected
            ctx.new_sub_path()
            for cx, cy, a in ((x1 - r, y0 + r, -1.5708), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 1.5708), (x0 + r, y0 + r, 3.1416)):
                ctx.arc(cx, cy, r, a, a + 1.5708)
            ctx.close_path()
            ctx.set_dash([5, 4] if key in self.hidden else [])
            ctx.set_source_rgba(*BLUE, 1 if on else 0.75 if key == self._hover else 0.35)
            ctx.set_line_width(2.5 if on else 1.5)
            ctx.stroke()
            if on:
                ctx.set_dash([])
                for color, size in (((1, 1, 1), 8), (BLUE, 5.5)):
                    ctx.set_source_rgb(*color)
                    ctx.arc(x1, y1, size, 0, 6.2832)
                    ctx.fill()

    # -- pointer -----------------------------------------------------------

    def _update_cursor(self):
        name = {"move": "grab", "brush": "none", "pick": "pointer"}.get(self.mode)
        if self.mode == "face":
            name = "nwse-resize" if self._over_grip() else "move" if self._hover else "default"
        self.set_cursor_from_name(name)

    def _over_grip(self):
        c = self._corner()
        return bool(c is not None and self._pointer and np.hypot(*(c - self._pointer)) < 14)

    def _motion(self, _c, x, y):
        self._pointer = None if x is None else (x, y)
        if self.mode == "pick":
            self._near = None if x is None else self._line_at(x, y)
        elif self.mode == "face":
            self._hover = None if x is None else self._feature_at(x, y)
            self._update_cursor()
        if self.mode != "move":
            self.queue_draw()

    def _pick(self, x, y):
        hit = self._line_at(x, y)
        if hit is not None and not any(hit is p for p in self._picked):
            self._picked.append(hit)
        self.queue_draw()

    def _begin(self, g, x, y, pan):
        self.grab_focus()
        self._last, self._start = (0.0, 0.0), (x, y)
        self._pointer = (x, y)
        if pan or self.mode == "move":
            self.set_cursor_from_name("grabbing")
        elif self.mode == "pick":
            self._picked = []
            self._pick(x, y)
        elif self.mode == "brush":
            self._trail = [(x, y)]
        elif self.mode == "face":
            self._serial += 1
            self._grip = self._over_grip()
            if not self._grip:
                self.selected = self._feature_at(x, y)
                self.emit("selected")
            elif (box := self.features.get(self.selected)) is not None:
                self._middle = self.to_screen([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        self.queue_draw()

    def _update(self, g, dx, dy, pan):
        last, self._last = np.array(self._last), (dx, dy)
        now = np.array((dx, dy))
        if pan or self.mode == "move":
            self.emit("moved", *(now - last), 1.0, 0.0, 0.0)
        elif self.mode == "pick":
            for t in np.linspace(0, 1, int(np.linalg.norm(now - last) / 6) + 2)[1:]:  # fast swipes skip nothing
                self._pick(*(self._start + last + (now - last) * t))
        elif self.mode == "brush":
            self._pointer = (self._start[0] + dx, self._start[1] + dy)
            self._trail.append(self._pointer)
        elif self.mode == "face" and self.selected:
            if self._grip:
                before, after = (np.linalg.norm(self._start + d - self._middle) for d in (last, now))
                self.emit("nudged", 0.0, 0.0, float(after / max(before, 4)), self._serial)
            else:
                self.emit("nudged", *((now - last) / self.zoom), 1.0, self._serial)
        self.queue_draw()

    def _end(self, g, dx, dy, pan):
        if pan:
            pass
        elif self.mode == "brush" and self._trail:
            trail, self._trail = self._trail, []
            self._settling = (trail, self.brush_size, self.color)
            self.emit("brushed", trail)
        elif self.mode == "pick" and self._picked:
            picked, self._picked, self._near = self._picked, [], None
            self.emit("picked", picked)
        self._update_cursor()

    def settle(self):
        """The last stroke changed nothing, so stop showing it."""
        self._settling = None
        self.queue_draw()

    def _scroll(self, c, dx, dy):
        x, y = self._pointer or (self.get_width() / 2, self.get_height() / 2)
        self.emit("moved", 0.0, 0.0, 1.1 ** -dy, x, y)
        return True

    def _pinched(self, g, scale):
        _, x, y = g.get_bounding_box_center()
        self.emit("moved", 0.0, 0.0, scale / self._pinch, x, y)
        self._pinch = scale
