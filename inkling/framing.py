"""Which part of the picture ends up on the page."""

from __future__ import annotations

from dataclasses import dataclass

from .art import Scene


@dataclass(frozen=True)
class View:
    """Center of the page and how much of the photo it spans, in working pixels."""
    cx: float
    cy: float
    span: float  # width

    def transform(self, width: float, height: float):
        k = width / self.span
        return k, width / 2 - self.cx * k, height / 2 - self.cy * k


def clamp(view: View, scene: Scene, aspect: float, free: bool) -> View:
    """Never show a cut-off body floating, or run out of scenery."""
    w, h = scene.size
    t = scene.touches if free else dict(left=True, right=True, top=True, bottom=True)
    span = max(view.span, min(w, h) * 0.12)
    if t["left"] and t["right"]:
        span = min(span, w)
    if t["top"] and t["bottom"]:
        span = min(span, h * aspect)
    span = min(span, 5 * max(w, h * aspect))
    vh, cx, cy = span / aspect, view.cx, view.cy
    if t["left"]: cx = max(cx, span / 2)
    if t["right"]: cx = min(cx, w - span / 2)
    if t["top"]: cy = max(cy, vh / 2)
    if t["bottom"]: cy = min(cy, h - vh / 2)
    if free:  # keep the subject reachable
        x0, x1, y0, y1 = scene.bounds
        cx = min(max(cx, x0 - span * 0.4), x1 + span * 0.4)
        cy = min(max(cy, y0 - vh * 0.4), y1 + vh * 0.4)
    return View(cx, cy, span)


def suggest(scene: Scene, aspect: float | None, free: bool) -> View:
    """A pleasing starting crop. aspect None keeps the photo's own framing."""
    w, h = scene.size
    if aspect is None:
        return View(w / 2, h / 2, w)
    if not free or not scene.has_person:
        return clamp(View(w / 2, h / 2, min(w, h * aspect)), scene, aspect, free)
    x0, x1, y0, y1 = scene.bounds
    span = max((x1 - x0) / 0.84, (y1 - y0) / 0.86 * aspect)
    return clamp(View((x0 + x1) / 2, (y0 + y1) / 2, span), scene, aspect, free)
