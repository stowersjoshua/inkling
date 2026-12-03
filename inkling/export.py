"""Writing the finished picture."""

from __future__ import annotations

from pathlib import Path

import cairo
import numpy as np
from PIL import Image

from .art import Edits, Look, Scene, paint, render
from .framing import View

KINDS = (".png", ".jpg", ".jpeg", ".svg", ".pdf")


def export(path: str | Path, scene: Scene, edits: Edits, look: Look, view: View, size: tuple[int, int]):
    """PNG, JPEG, SVG or PDF, chosen by the file name."""
    w, h = size
    t = view.transform(w, h)
    kind = Path(path).suffix.lower()
    if kind in (".svg", ".pdf"):
        # Vector pages are sized in points; keep them at 300 px per inch.
        k = 72 / 300
        make = cairo.SVGSurface if kind == ".svg" else cairo.PDFSurface
        surface = make(str(path), w * k, h * k)
        ctx = cairo.Context(surface)
        ctx.scale(k, k)
        paint(ctx, scene, look, w, h, t, edits)
        surface.finish()
    else:
        s = render(scene, look, w, h, t, edits)
        px = np.frombuffer(bytes(s.get_data()), np.uint8).reshape(h, s.get_stride())[:, :w * 4].reshape(h, w, 4)
        Image.fromarray(px[..., 2::-1].copy()).save(path, dpi=(300, 300), **(dict(quality=95) if kind in (".jpg", ".jpeg") else {}))
