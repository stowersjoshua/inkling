"""The main window: ties the stage, tools and sidebar to the picture being edited."""

from __future__ import annotations

import io
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from gi.repository import Adw, Gdk, Gio, GLib, GObject, Gtk
from PIL import Image

from . import APP_ID, brushes, project
from .art import Edits, Look, Scene, Tweak, paint, render, resample
from .export import KINDS, export
from .framing import View, clamp, suggest
from .looks import LOOKS, apply
from .models import MissingModels
from .painter import Painter, in_background, open_image, texture
from .panel import Panel
from .stage import RED, VIOLET, Stage
from .strokes import smooth
from .tools import TOOLS, Tools
from .vision import Vision, load_photo


@dataclass(frozen=True)
class State:
    """Everything undo needs to remember."""
    look: Look
    edits: Edits


class Window(Adw.ApplicationWindow):
    def __init__(self, app, vision: Vision):
        super().__init__(application=app, title="Inkling", default_width=1280, default_height=840)
        self.vision = vision
        self.painter = Painter()
        self.scene: Scene | None = None
        self.state: State | None = None
        self.saved: State | None = None       # as of the last save
        self.project: str | None = None       # file being edited
        self.view: View | None = None
        self.name = "picture"
        self.undo_stack: list[State] = []
        self.redo_stack: list[State] = []
        self._last_change = ("", 0)
        self._loading = 0
        self._thumbs_due = 0
        self._found: tuple[list, list] = ([], [])  # lines on the page, lines left out
        self._build()
        self.connect("close-request", self._on_close)

    # -- building ----------------------------------------------------------

    def _build(self):
        self.set_size_request(360, 480)
        self.toasts = Adw.ToastOverlay()
        self.set_content(self.toasts)
        self.split = Adw.OverlaySplitView(sidebar_position=Gtk.PackType.END, min_sidebar_width=330,
                                          max_sidebar_width=380, show_sidebar=False)
        self.toasts.set_child(self.split)
        main = Adw.ToolbarView()
        self.split.set_content(main)
        head = Adw.HeaderBar()
        main.add_top_bar(head)

        open_btn = self._button("document-open-symbolic", "Open a photo or project (Ctrl+O)", "win.open", "Open")
        head.pack_start(open_btn)
        self.history = Gtk.Box(spacing=6)
        redo = self._button("edit-redo-symbolic", "Redo (Ctrl+Shift+Z)", "win.redo")
        self.history.append(self._button("edit-undo-symbolic", "Undo (Ctrl+Z)", "win.undo"))
        self.history.append(redo)
        head.pack_start(self.history)

        self.panel_btn = Gtk.ToggleButton(icon_name="sidebar-show-right-symbolic", tooltip_text="Show or hide the controls")
        self.split.bind_property("show-sidebar", self.panel_btn, "active",
                                 GObject.BindingFlags.BIDIRECTIONAL | GObject.BindingFlags.SYNC_CREATE)
        head.pack_end(self.panel_btn)
        menu = Gio.Menu()
        menu.append("Keyboard shortcuts", "win.shortcuts")
        menu.append("About Inkling", "win.about")
        head.pack_end(Gtk.MenuButton(icon_name="open-menu-symbolic", menu_model=menu, tooltip_text="Menu", primary=True))
        menu = Gio.Menu()
        part = Gio.Menu()
        part.append("Save project", "win.save-project")
        part.append("Save project as…", "win.save-project-as")
        menu.append_section(None, part)
        part = Gio.Menu()
        part.append("Copy picture", "win.copy")
        part.append("Print…", "win.print")
        menu.append_section(None, part)
        self.save_btn = Adw.SplitButton(label="Save picture", menu_model=menu, action_name="win.save",
                                        tooltip_text="Save as PNG, JPEG, SVG or PDF (Ctrl+S)",
                                        dropdown_tooltip="Save the project, copy or print")
        self.save_btn.add_css_class("suggested-action")
        head.pack_end(self.save_btn)
        self.compare_btn = Gtk.ToggleButton(icon_name="view-reveal-symbolic", tooltip_text="Show the original photo")
        self.compare_btn.connect("toggled", lambda b: self._compare(b.get_active()))
        head.pack_end(self.compare_btn)

        self.stack = Gtk.Stack(transition_type=Gtk.StackTransitionType.CROSSFADE)
        main.set_content(self.stack)
        welcome = Adw.StatusPage(icon_name=APP_ID, title="Drop a photo here",
                                 description="Portraits and people work best.\nYour photos never leave this computer.")
        welcome.add_css_class("welcome")
        go = Gtk.Button(label="Choose a photo", action_name="win.open", halign=Gtk.Align.CENTER)
        go.add_css_class("pill")
        go.add_css_class("suggested-action")
        welcome.set_child(go)
        self.stack.add_named(welcome, "welcome")
        busy = Adw.StatusPage(title="Studying your photo…", description="Finding faces, hair and lines")
        if hasattr(Adw, "SpinnerPaintable"):
            busy.set_paintable(Adw.SpinnerPaintable(widget=busy))
        else:  # libadwaita 1.5
            busy.set_child(Gtk.Spinner(spinning=True, width_request=48, height_request=48, halign=Gtk.Align.CENTER))
        self.stack.add_named(busy, "busy")

        self.stage = Stage()
        self.stage.connect("resized", lambda *_: self._draw())
        self.stage.connect("moved", self._on_moved)
        self.stage.connect("brushed", self._on_brushed)
        self.stage.connect("picked", self._on_picked)
        self.stage.connect("selected", lambda *_: self._show_feature())
        self.stage.connect("nudged", self._on_nudged)
        self.stage.connect("reframe", lambda *_: self._reframe())
        self.tools = Tools()
        self.tools.connect("changed", lambda *_: self._use_tool())
        self.tools.connect("tweaked", self._on_tweaked)
        self.tools.connect("fit", lambda *_: self._reframe())
        self.tools.connect("restore-all", lambda *_: self._edit(self.scene.untouched()))
        middle = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        middle.append(self.stage)
        middle.append(self.tools.strip)
        desk = Gtk.Box()
        rail = Gtk.ScrolledWindow(child=self.tools.rail, hscrollbar_policy=Gtk.PolicyType.NEVER,
                                  vscrollbar_policy=Gtk.PolicyType.EXTERNAL, propagate_natural_width=True)
        desk.append(rail)
        desk.append(middle)
        self.stack.add_named(desk, "stage")

        drop = Gtk.DropTarget.new(GObject.TYPE_NONE, Gdk.DragAction.COPY)
        drop.set_gtypes([Gdk.FileList, Gio.File, Gdk.Texture])
        drop.connect("drop", self._on_drop)
        drop.connect("enter", lambda *_: (self.stack.add_css_class("drop-here"), Gdk.DragAction.COPY)[1])
        drop.connect("leave", lambda *_: self.stack.remove_css_class("drop-here"))
        self.stack.add_controller(drop)

        self.panel = Panel()
        self.panel.connect("changed", lambda _p, values: self._change(**values))
        self.panel.connect("look", lambda _p, values: self._choose_look(values))
        self.panel.connect("page", lambda *_: self.scene and self._reframe())
        self.split.set_sidebar(self.panel)

        # Narrow windows: the sidebar slides over, then the tools move to the top.
        for width in (900, 640):
            b = Adw.Breakpoint.new(Adw.BreakpointCondition.parse(f"max-width: {width}sp"))
            b.add_setter(self.split, "collapsed", True)
            if width == 640:
                b.add_setter(head, "show-title", False)
                b.add_setter(open_btn.get_child(), "label", "")
                b.add_setter(self.save_btn, "label", "Save")
                b.add_setter(redo, "visible", False)
                b.add_setter(desk, "orientation", Gtk.Orientation.VERTICAL)
                b.add_setter(self.tools.rail, "orientation", Gtk.Orientation.HORIZONTAL)
                b.add_setter(rail, "vscrollbar-policy", Gtk.PolicyType.NEVER)
                b.add_setter(rail, "hscrollbar-policy", Gtk.PolicyType.EXTERNAL)
                for caption in self.tools.captions:
                    b.add_setter(caption, "visible", False)
            self.add_breakpoint(b)

        app = self.get_application()
        self.shortcuts = []
        for name, title, run, *keys in (
                ("open", "Open a photo or project", self._open_dialog, "<Ctrl>o"),
                ("paste", "Paste a photo", self._paste, "<Ctrl>v"),
                ("save", "Save the picture", self._save_dialog, "<Ctrl>s"),
                ("save-project", "Save the project", self._save_project, "<Ctrl><Shift>s"),
                ("save-project-as", None, lambda: self._save_project(ask=True)),
                ("copy", "Copy the picture", self._copy, "<Ctrl>c"), ("print", "Print", self._print, "<Ctrl>p"),
                ("undo", "Undo", lambda: self._step(self.undo_stack, self.redo_stack), "<Ctrl>z"),
                ("redo", "Redo", lambda: self._step(self.redo_stack, self.undo_stack), "<Ctrl><Shift>z", "<Ctrl>y"),
                ("compare", "Show the original photo", lambda: self.compare_btn.set_active(not self.compare_btn.get_active()), "o"),
                *((f"tool-{key}", f"{label} tool", lambda k=key: self.tools.pick(k), str(i + 1))
                  for i, (key, label, _tip) in enumerate(TOOLS)),
                ("smaller", "Smaller brush", lambda: self.tools.resize(-1), "bracketleft"),
                ("bigger", "Bigger brush", lambda: self.tools.resize(1), "bracketright"),
                ("shortcuts", "Keyboard shortcuts", self._shortcuts_dialog, "<Ctrl>question"),
                ("about", None, self._about), ("close", "Close the window", self.close, "<Ctrl>w")):
            act = Gio.SimpleAction.new(name, None)
            act.connect("activate", lambda _a, _p, f=run: f())
            self.add_action(act)
            app.set_accels_for_action(f"win.{name}", keys)
            if title and keys:
                self.shortcuts.append((title, keys[0]))
        self._use_tool()
        self._sync_actions()

    def _button(self, icon, tip, action, label=None):
        b = Gtk.Button(tooltip_text=tip, action_name=action)
        if label:
            b.set_child(Adw.ButtonContent(icon_name=icon, label=label))
        else:
            b.set_icon_name(icon)
        return b

    # -- photos and projects in --------------------------------------------

    def load(self, source, name="picture"):
        """source: a path, or a callable returning an RGB array."""
        is_project = isinstance(source, str) and source.endswith(project.SUFFIX)

        def work():
            if is_project:
                return project.load(source)
            rgb = open_image(source) if isinstance(source, str) else source()
            return Scene(self.vision.analyze(rgb)), None, None, {}

        self._loading += 1
        ticket = self._loading
        self.stack.set_visible_child_name("busy")

        def done(result, error):
            if ticket != self._loading:
                return
            self.stack.set_visible_child_name("stage" if self.scene or result else "welcome")
            if error:
                self._sync_actions()
                what = str(error) if isinstance(error, (project.NewerVersion, MissingModels)) else \
                    "That project couldn't be opened" if is_project else "That file couldn't be opened as a photo"
                return self.toast(what)
            self._start(*result, name, source if is_project else None)
        in_background(work, done)  # its own thread, so the current picture stays interactive

    def _start(self, scene, edits, look, info, name, path):
        self.scene, self.name, self.project = scene, name, path
        if look is None:
            look = self.state.look if self.state else apply(Look(), LOOKS[0][1], "ink", "ink")
            if not scene.has_person:
                look = look.with_(scene="tones")
                self.toast("No people found, so the whole scene is drawn")
        self.state = self.saved = State(look, edits or scene.edits)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._last_change = ("", 0)
        self.stage.selected = None
        self._show_feature()
        if not self.split.get_collapsed():
            self.split.set_show_sidebar(True)
        if "page" in info:
            self.panel.choose_page(info["page"])
        self._sync()
        self._reframe()
        if "view" in info:
            self.view = clamp(View(*info["view"]), scene, self.stage.aspect, self._free())
            self._draw()
        self._draw_thumbs()

    def _open_dialog(self):
        f = Gtk.FileFilter(name="Photos and projects")
        f.add_mime_type("image/*")
        f.add_pattern("*" + project.SUFFIX)
        for ext in ("heic", "heif"):
            f.add_suffix(ext)
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(f)

        def picked(d, res):
            try:
                file = d.open_finish(res)
            except GLib.Error:
                return
            self.load_file(file)
        Gtk.FileDialog(title="Open a photo or project", filters=filters).open(self, None, picked)

    def load_file(self, file):
        path = file.get_path()
        if path:
            self._unless_unsaved(lambda: self.load(path, Path(path).stem))
        else:
            self.toast("That file isn't on this computer")

    def _load_texture(self, tex):
        data = tex.save_to_png_bytes().get_data()
        self._unless_unsaved(lambda: self.load(lambda: load_photo(Image.open(io.BytesIO(data)))))

    def _on_drop(self, _t, value, _x, _y):
        self.stack.remove_css_class("drop-here")
        if isinstance(value, Gdk.FileList):
            files = value.get_files()
            if files: self.load_file(files[0])
        elif isinstance(value, Gio.File):
            self.load_file(value)
        elif isinstance(value, Gdk.Texture):
            self._load_texture(value)
        return True

    def _paste(self):
        clip = self.get_clipboard()

        def files(c, res):
            try:
                got = c.read_value_finish(res).get_files()
                if got: self.load_file(got[0])
            except GLib.Error:
                self.toast("There's no picture on the clipboard")

        def picture(c, res):
            try:
                self._load_texture(c.read_texture_finish(res))
            except GLib.Error:
                c.read_value_async(Gdk.FileList, GLib.PRIORITY_DEFAULT, None, files)
        clip.read_texture_async(None, picture)

    # -- unsaved work ------------------------------------------------------

    @property
    def unsaved(self) -> bool:
        """Touch-ups take work, so they are worth a warning. Trying on looks is not,
        unless a project is open."""
        if not self.state or self.state is self.saved:
            return False
        return True if self.project else self.state.edits is not self.saved.edits

    def _unless_unsaved(self, go):
        """Run go() now, or after the user has decided about unsaved changes."""
        if not self.unsaved:
            return go()
        ask = Adw.AlertDialog(heading="Save your changes?",
                              body="Your touch-ups will be lost unless you save them as a project.")
        ask.add_response("cancel", "Cancel")
        ask.add_response("discard", "Discard")
        ask.add_response("save", "Save project")
        ask.set_response_appearance("discard", Adw.ResponseAppearance.DESTRUCTIVE)
        ask.set_response_appearance("save", Adw.ResponseAppearance.SUGGESTED)
        ask.set_default_response("save")
        ask.set_close_response("cancel")

        def answered(_d, response):
            if response == "discard":
                go()
            elif response == "save":
                self._save_project(then=go)
        ask.connect("response", answered)
        ask.present(self)

    def _on_close(self, _w):
        if not self.unsaved:
            return False

        def go():
            self.saved = self.state
            self.close()
        self._unless_unsaved(go)
        return True

    def _save_project(self, ask=False, then=None):
        if not self.state:
            return

        def write(path):
            scene, st = self.scene, self.state
            extra = dict(page=self.panel.page[0], view=[self.view.cx, self.view.cy, self.view.span])

            def done(_r, error):
                if error:
                    return self.toast("The project couldn't be saved there")
                if scene is self.scene:
                    self.project, self.saved, self.name = path, st, Path(path).stem
                self.toast(f"Saved {Path(path).name}")
                if then: then()
            self.painter.ask("project", lambda: project.save(path, scene, st.edits, st.look, extra), done)

        if self.project and not ask:
            return write(self.project)

        def picked(d, res):
            try:
                path = d.save_finish(res).get_path()
            except GLib.Error:
                return
            write(path if path.endswith(project.SUFFIX) else path + project.SUFFIX)
        self._save_as("Save project", f"{self.name}{project.SUFFIX}", picked)

    def _save_as(self, title, name, picked):
        pictures = GLib.get_user_special_dir(GLib.UserDirectory.DIRECTORY_PICTURES) or str(Path.home())
        Gtk.FileDialog(title=title, initial_name=name, initial_folder=Gio.File.new_for_path(pictures)).save(self, None, picked)

    # -- changing things ---------------------------------------------------

    def _push(self, state: State, kind="", one_drag=False):
        """Move to a new state. Quick changes to one control count as one undo step."""
        self.compare_btn.set_active(False)
        now = GLib.get_monotonic_time()
        same = kind and kind == self._last_change[0] and (one_drag or now - self._last_change[1] < 900_000)
        if not same:
            self.undo_stack.append(self.state)
            del self.undo_stack[:-60]
        self._last_change = (kind, now)
        self.redo_stack.clear()
        self.state = state
        self._sync_actions()

    def _edit(self, edits: Edits, kind="", one_drag=False):
        self._push(replace(self.state, edits=edits), kind, one_drag)
        self._draw()
        self._show_feature()
        if self._thumbs_due:  # they can wait for a pause
            GLib.source_remove(self._thumbs_due)
        self._thumbs_due = GLib.timeout_add(600, self._draw_thumbs)

    def _change(self, **values):
        if not self.state:
            return
        look = self.state.look.with_(**values)
        if look == self.state.look:
            return
        self._push(replace(self.state, look=look), ",".join(values))
        if "scene" in values:
            self.view = clamp(self.view, self.scene, self.stage.aspect, self._free())
        self._sync()
        self._draw()
        if not set(values) & {"ink", "paper", "background", "hair", "top", "bottom", "scene"}:
            self._draw_thumbs()

    def _choose_look(self, values):
        if self.state:
            look = apply(self.state.look, values, *self._suggested())
            self._change(**{k: getattr(look, k) for k in values})

    def _suggested(self):
        return tuple(self.scene.suggest.values())

    def _step(self, source, target):
        if source:
            target.append(self.state)
            self.state = source.pop()
            self._last_change = ("", 0)
            self.view = clamp(self.view, self.scene, self.stage.aspect, self._free())
            self._sync()
            self._show_feature()
            self._draw()
            self._draw_thumbs()

    def _sync(self):
        self.panel.sync(self.state.look, self._suggested())
        self._sync_actions()

    def _sync_actions(self):
        ready = self.state is not None
        for name in ("save", "save-project", "save-project-as", "copy", "print"):
            self.lookup_action(name).set_enabled(ready)
        self.lookup_action("undo").set_enabled(bool(self.undo_stack))
        self.lookup_action("redo").set_enabled(bool(self.redo_stack))
        for w in (self.compare_btn, self.panel_btn, self.history, self.save_btn):
            w.set_visible(ready)
        self.set_title(f"{self.name} – Inkling" if ready else "Inkling")

    # -- framing -----------------------------------------------------------

    def _free(self):
        return self.state.look.scene == "flat"

    def _reframe(self):
        w, h = self.scene.size
        aspect = self.panel.page[1]
        self.stage.aspect = aspect or w / h
        self.view = suggest(self.scene, aspect, self._free())
        self._draw()

    def _on_moved(self, _s, dx, dy, zoom, px, py):
        if not self.scene:
            return
        x, y, w, h = self.stage.page()
        k, v = self.view.span / w, self.view
        span = v.span / zoom
        fx, fy = (px - x - w / 2), (py - y - h / 2)  # zoom around the pointer
        shift = k - span / w
        new = View(v.cx - dx * k + fx * shift, v.cy - dy * k + fy * shift, span)
        self.view = clamp(new, self.scene, self.stage.aspect, self._free())
        self._draw()

    # -- tools -------------------------------------------------------------

    def _use_tool(self):
        t = self.tools
        mode = {"move": "move", "face": "face", "lines": "pick"}.get(t.tool, "brush")
        self.stage.color = t.color
        self.stage.brush_size = t.sizes.get(t.tool, 30.0)
        if mode != self.stage.mode:
            self.stage.set_mode(mode)
        self._show_lines()
        self.stage.queue_draw()

    def _show_lines(self):
        adding = self.tools.value["lines"] == "add"
        lines = self._found[adding]
        self.stage.pick_color = VIOLET if adding else RED
        self.stage.hint_lines = adding
        self.stage.set_lines(lines if self.tools.tool == "lines" else [])
        self.tools.set_hint("Click a line, or drag across several" if lines or not adding else "Every line is already shown")

    def _on_picked(self, _s, lines):
        change = brushes.add_lines if self.tools.value["lines"] == "add" else brushes.remove_lines
        self._edit(change(self.state.edits, lines, self.scene.a.unit * 0.02))

    def _on_brushed(self, _s, trail):
        if not self.scene:
            return
        pts = self.stage.to_photo(trail)
        size = self.stage.brush_size / self.stage.zoom
        w, h = self.scene.size
        tool, value = self.tools.tool, self.tools.value.get(self.tools.tool)
        edits, scene = self.state.edits, self.scene
        if tool == "pens":
            if len(pts) < 3:
                pts = np.vstack([pts[0], pts[-1] + [size * 0.1, 0]])
            length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
            pts = resample(pts, int(np.clip(length / max(size, 2), 6, 300)))
            self._edit(replace(edits, marks=edits.marks + ((value, size, smooth(pts, 1.5)),)))
        elif tool == "restore":
            new = brushes.restore(edits, brushes.trail((h, w), pts, size), self.stage.features)
            if new is edits:
                self.stage.settle()
            else:
                self._edit(new)
        elif tool == "areas":
            find = brushes.snap if self.tools.snap else lambda rgb, p, s: brushes.trail((h, w), p, s)

            def done(mask, error):
                if scene is self.scene and mask is not None:
                    self._edit(brushes.paint(self.state.edits, mask, value))
            self.painter.ask(f"brush{GLib.get_monotonic_time()}", lambda: find(scene.a.rgb, pts, size), done)

    def _tweak(self):
        return self.state.edits.face.get(self.stage.selected, Tweak()) if self.state else Tweak()

    def _set_tweak(self, kind, one_drag=False, **values):
        key, edits = self.stage.selected, self.state.edits
        tweak = replace(self._tweak(), **values)
        face = {k: t for k, t in edits.face.items() if k != key}
        if tweak != Tweak():
            face[key] = tweak
        self._edit(replace(edits, face=face), f"{key}{kind}", one_drag)

    def _on_nudged(self, _s, dx, dy, size, drag):
        key, t = self.stage.selected, self._tweak()
        width = self.scene.a.faces[int(key.split(":")[0])].width
        self._set_tweak(f"drag{drag}", True, dx=float(np.clip(t.dx + dx / width, -1, 1)),
                        dy=float(np.clip(t.dy + dy / width, -1, 1)), size=float(np.clip(t.size * size, 0.4, 2)))

    def _on_tweaked(self, _t, name, value):
        if not self.stage.selected:
            return
        if name == "reset":
            if self._tweak() != Tweak():
                blank = Tweak()
                self._set_tweak("reset", **{k: getattr(blank, k) for k in ("dx", "dy", "size", "smile", "hidden")})
        else:
            self._set_tweak(name, **{name: value})

    def _show_feature(self):
        self.stage.hidden = {k for k, t in self.state.edits.face.items() if t.hidden} if self.state else set()
        self.tools.show_feature(self.stage.selected, self._tweak())

    # -- drawing -----------------------------------------------------------

    def _draw(self):
        if not self.scene or not self.view or self.stage.get_width() < 20:
            return
        if self.compare_btn.get_active():
            return self._compare(True)
        _x, _y, w, h = self.stage.page()
        native = self.get_native()
        surface = native.get_surface() if native else None
        k = surface.get_scale() if surface else 1
        pw, ph = max(1, round(w * k)), max(1, round(h * k))
        scene, st, view, t = self.scene, self.state, self.view, self.view.transform(pw, ph)

        def work():
            with scene.lock:
                return texture(render(scene, st.look, pw, ph, t, st.edits)), scene.drawn, scene.unused, scene.features

        def done(result, error):
            if result and scene is self.scene and not self.compare_btn.get_active():
                pic, drawn, unused, self.stage.features = result
                if self.stage.selected not in self.stage.features and self.stage.selected:
                    self.stage.selected = None
                    self._show_feature()
                self._found = (drawn, unused)
                self._show_lines()
                self.stage.show(pic, view)
        self.painter.ask("view", work, done)

    def _draw_thumbs(self):
        if self._thumbs_due:
            GLib.source_remove(self._thumbs_due)
            self._thumbs_due = 0
        scene, st = self.scene, self.state
        if scene.a.faces:
            f = max(scene.a.faces, key=lambda f: f.width)
            c, span = f.points.mean(0), f.width * 2.3
        else:
            c, span = (scene.size[0] / 2, scene.size[1] / 2), min(scene.size)
        n = 86 * max(1, self.get_scale_factor()) * 2
        t = View(float(c[0]), float(c[1]), span).transform(n, n)
        for i, (_b, pic, values) in enumerate(self.panel.looks):
            look = apply(st.look, values, *self._suggested())
            self.painter.ask(f"thumb{i}", lambda look=look: texture(render(scene, look, n, n, t, st.edits)),
                             lambda tex, e, p=pic: tex and p.set_paintable(tex))

    def _compare(self, on):
        if not self.scene:
            return
        if not on:
            return self._draw()
        self.stage.set_lines([])
        self.stage.features = {}
        self.stage.grab_focus()
        _x, _y, w, h = self.stage.page()
        pw, ph = int(w), int(h)
        k, dx, dy = self.view.transform(pw, ph)
        img = cv2.warpAffine(self.scene.a.rgb, np.float32([[k, 0, dx], [0, k, dy]]), (pw, ph),
                             flags=cv2.INTER_AREA, borderValue=(128, 128, 128))
        self.painter.forget("view")
        self.stage.show(Gdk.MemoryTexture.new(pw, ph, Gdk.MemoryFormat.R8G8B8, GLib.Bytes.new(img.tobytes()), pw * 3), self.view)

    # -- picture out -------------------------------------------------------

    def output_size(self):
        size = self.panel.page[2]
        if size:
            return size
        a = self.stage.aspect
        return (4000, round(4000 / a)) if a >= 1 else (round(4000 * a), 4000)

    def _save_dialog(self):
        def picked(d, res):
            try:
                path = d.save_finish(res).get_path()
            except GLib.Error:
                return
            if Path(path).suffix.lower() not in KINDS:
                path += ".png"
            self.save_picture(path)
        self._save_as("Save picture", f"{self.name}-ink.png", picked)

    def save_picture(self, path):
        scene, st, view, size = self.scene, self.state, self.view, self.output_size()

        def done(_r, error):
            if error:
                return self.toast("The picture couldn't be saved there")
            if not self.project and scene is self.scene:
                self.saved = st
            toast = Adw.Toast(title=f"Saved {Path(path).name}", button_label="Show")
            toast.connect("button-clicked", lambda *_: Gtk.FileLauncher.new(Gio.File.new_for_path(path))
                          .open_containing_folder(self, None, None))
            self.toasts.add_toast(toast)
        self.painter.ask("export", lambda: export(path, scene, st.edits, st.look, view, size), done)

    def _copy(self):
        w, h = self.output_size()
        scene, st, t = self.scene, self.state, self.view.transform(w, h)

        def done(tex, error):
            if tex:
                self.get_clipboard().set(tex)
                self.toast("Picture copied")
        self.painter.ask("copy", lambda: texture(render(scene, st.look, w, h, t, st.edits)), done)

    def print_operation(self):
        op = Gtk.PrintOperation(n_pages=1, job_name=self.name)
        setup = Gtk.PageSetup()
        setup.set_orientation(Gtk.PageOrientation.LANDSCAPE if self.stage.aspect > 1 else Gtk.PageOrientation.PORTRAIT)
        op.set_default_page_setup(setup)
        scene, st, view, aspect = self.scene, self.state, self.view, self.stage.aspect

        def page(_op, context, _n):
            pw, ph = context.get_width(), context.get_height()
            w = min(pw, ph * aspect)
            h = w / aspect
            ctx = context.get_cairo_context()
            ctx.translate((pw - w) / 2, (ph - h) / 2)
            ctx.rectangle(0, 0, w, h)
            ctx.clip()
            paint(ctx, scene, st.look, w, h, view.transform(w, h), st.edits)
        op.connect("draw-page", page)
        return op

    def _print(self):
        try:
            self.print_operation().run(Gtk.PrintOperationAction.PRINT_DIALOG, self)
        except GLib.Error as e:
            self.toast(f"Printing didn't work: {e.message}")

    # -- the rest ----------------------------------------------------------

    def toast(self, text):
        self.toasts.add_toast(Adw.Toast(title=text))

    def _shortcuts_dialog(self):
        page = Adw.PreferencesPage()
        group = Adw.PreferencesGroup()
        page.add(group)
        for title, keys in self.shortcuts:
            row = Adw.ActionRow(title=title)
            _ok, key, mods = Gtk.accelerator_parse(keys)
            text = Gtk.Label(label=Gtk.accelerator_get_label(key, mods))
            text.add_css_class("dim-label")
            row.add_suffix(text)
            group.add(row)
        view = Adw.ToolbarView(content=page)
        view.add_top_bar(Adw.HeaderBar())
        Adw.Dialog(title="Keyboard shortcuts", child=view, content_width=420, content_height=620).present(self)

    def _about(self):
        from .about import about
        about().present(self)
