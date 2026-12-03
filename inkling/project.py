"""Save everything about a picture in one file, so it can be reopened and changed later.

An .inkling file is a zip holding the photo, what was found in it, and the edits.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
from PIL import Image

from .art import Edits, Look, Scene, Tweak
from .strokes import Stroke
from .vision import Analysis, Face

SUFFIX = ".inkling"
VERSION = 1


class NewerVersion(ValueError):
    pass


def _pack(lines) -> dict[str, np.ndarray]:
    """Many short point lists as two flat arrays."""
    return dict(points=np.vstack(lines).astype(np.float32) if len(lines) else np.zeros((0, 2), np.float32),
                ends=np.cumsum([len(p) for p in lines]).astype(np.int64))


def _unpack(a, name) -> list[np.ndarray]:
    return np.split(a[f"{name}_points"], a[f"{name}_ends"][:-1]) if len(a[f"{name}_ends"]) else []


def save(path: str | Path, scene: Scene, edits: Edits, look: Look, extra: dict):
    a = scene.a
    arrays = dict(probs=np.round(a.probs * 255).astype(np.uint8), hands=np.packbits(a.hands), paint=edits.paint,
                  faces=np.array([f.points for f in a.faces], np.float32).reshape(-1, 478, 2),
                  smiles=np.array([f.smile for f in a.faces], np.float32))
    groups = dict(lines=[s.points for s in a.lines], strands=[s.points for s in a.strands],
                  marks=[m[2] for m in edits.marks], removed=edits.removed, added=edits.added)
    for name, lines in groups.items():
        arrays |= {f"{name}_{k}": v for k, v in _pack(lines).items()}
    for name in ("lines", "strands"):
        arrays[f"{name}_info"] = np.array([[s.strength, s.length] for s in getattr(a, name)], np.float32).reshape(-1, 2)
    info = dict(version=VERSION, look=asdict(look), marks=[m[:2] for m in edits.marks],
                face={k: asdict(t) for k, t in edits.face.items()}, **extra)
    photo, data = io.BytesIO(), io.BytesIO()
    Image.fromarray(a.rgb).save(photo, "png", compress_level=4)
    np.savez_compressed(data, **arrays)
    temp = Path(f"{path}.part")  # never leave a half-written project behind
    try:
        with zipfile.ZipFile(temp, "w") as z:
            z.writestr("project.json", json.dumps(info, indent=1), zipfile.ZIP_DEFLATED)
            z.writestr("photo.png", photo.getvalue())
            z.writestr("data.npz", data.getvalue())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _known(cls, values: dict):
    """Ignore settings from newer versions."""
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in values.items() if k in names})


def load(path: str | Path) -> tuple[Scene, Edits, Look, dict]:
    with zipfile.ZipFile(path) as z:
        info = json.loads(z.read("project.json"))
        if info["version"] > VERSION:
            raise NewerVersion("This project was made with a newer version of Inkling")
        rgb = np.asarray(Image.open(io.BytesIO(z.read("photo.png"))).convert("RGB")).copy()
        with np.load(io.BytesIO(z.read("data.npz")), allow_pickle=False) as f:
            d = {k: f[k] for k in f.files}
    h, w = rgb.shape[:2]
    strokes = {name: [Stroke(p, float(s), float(n)) for p, (s, n) in zip(_unpack(d, name), d[f"{name}_info"])]
               for name in ("lines", "strands")}
    analysis = Analysis(rgb, d["probs"].astype(np.float32) / 255,
                        [Face(p, float(s)) for p, s in zip(d["faces"], d["smiles"])],
                        hands=np.unpackbits(d["hands"], count=h * w).reshape(h, w).astype(bool), **strokes)
    marks = tuple((color, width, p) for (color, width), p in zip(info["marks"], _unpack(d, "marks")))
    edits = Edits(d["paint"], marks, tuple(_unpack(d, "removed")), tuple(_unpack(d, "added")),
                  {k: _known(Tweak, t) for k, t in info["face"].items()})
    return Scene(analysis), edits, _known(Look, info["look"]), info
