"""Understand a photo: who is in it, and which pixels are hair, skin or clothes.

Everything runs locally. This is the slow part (a second or two) and happens
once per photo; the drawing in art.py reuses the result.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
from PIL import Image, ImageOps

from .models import FOLDER as MODELS
from .models import MissingModels, missing
from .strokes import Stroke, trace

WORK_SIZE = 1600  # long side of the working copy, in pixels

BG, SKIN, HAIR, TOP, BOTTOM = range(5)
N_LABELS = 5

# 18 clothing-parser classes -> our labels
_CLOTHES_MAP = [BG, TOP, HAIR, SKIN, TOP, BOTTOM, BOTTOM, TOP, TOP, BOTTOM, BOTTOM,
                SKIN, SKIN, SKIN, SKIN, SKIN, BOTTOM, TOP]

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class Face:
    points: np.ndarray            # (478, 2) landmarks in working pixels
    smile: float = 0.0            # 0..1, as seen in the photo

    @property
    def turn(self) -> float:
        """0 facing us, about +-0.3 in three-quarter view, beyond +-0.5 near profile."""
        p = self.points
        mid, across = (p[234] + p[454]) / 2, p[454] - p[234]
        return float(np.clip((p[1] - mid) @ across / (across @ across + 1e-6), -1, 1))

    @property
    def profile(self) -> bool:
        return abs(self.turn) > 0.5

    @property
    def width(self) -> float:
        p = self.points
        # Use the larger of two measures so a turned head is not seen as a tiny one.
        across = np.linalg.norm(p[234] - p[454])
        down = np.linalg.norm(p[10] - p[152]) * 0.78
        return float(max(across, down))


@dataclass
class Analysis:
    rgb: np.ndarray               # (h, w, 3) uint8 working copy
    probs: np.ndarray             # (h, w, N_LABELS) float32
    faces: list[Face]
    lines: list[Stroke]           # contours and folds
    strands: list[Stroke]         # individual locks of hair
    hands: np.ndarray             # boolean mask, used to keep faces behind hands

    @property
    def unit(self) -> float:
        """Reference length for pen widths: the width of the biggest face."""
        short = min(self.size)
        if not self.faces:
            return short * 0.28
        return float(np.clip(max(f.width for f in self.faces), short * 0.13, short * 0.6))

    @property
    def size(self) -> tuple[int, int]:
        return self.rgb.shape[1], self.rgb.shape[0]


def load_photo(source) -> np.ndarray:
    """Open a file path or PIL image as upright RGB at working size."""
    img = source if isinstance(source, Image.Image) else Image.open(source)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        img = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
    img = img.convert("RGB")
    scale = WORK_SIZE / max(img.size)
    # Even sizes, so that half-size maps line up exactly.
    size = (max(16, round(img.width * scale / 2) * 2), max(16, round(img.height * scale / 2) * 2))
    return np.asarray(img.resize(size, Image.Resampling.LANCZOS)).copy()


class Vision:
    """Loads the models once and analyzes photos one at a time."""

    def __init__(self):
        self._lock = threading.Lock()
        self._ready = False

    def _load(self):
        if self._ready:
            return
        if missing():
            raise MissingModels("Inkling's models are missing. Please run install.sh again.")
        from mediapipe.tasks import python as tasks
        from mediapipe.tasks.python import vision as mpv
        self._landmarker = mpv.FaceLandmarker.create_from_options(mpv.FaceLandmarkerOptions(
            base_options=tasks.BaseOptions(model_asset_path=str(MODELS / "face_landmarker.task")),
            num_faces=8, output_face_blendshapes=True, min_face_detection_confidence=0.35, min_face_presence_confidence=0.35))
        self._hands = mpv.HandLandmarker.create_from_options(mpv.HandLandmarkerOptions(
            base_options=tasks.BaseOptions(model_asset_path=str(MODELS / "hand_landmarker.task")),
            num_hands=8, min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3))
        self._lines = cv2.dnn.readNet(str(MODELS / "lines.onnx"))
        self._strands = cv2.dnn.readNet(str(MODELS / "strands.onnx"))
        self._clothes = cv2.dnn.readNet(str(MODELS / "clothes.onnx"))
        self._head = mpv.ImageSegmenter.create_from_options(mpv.ImageSegmenterOptions(
            base_options=tasks.BaseOptions(model_asset_path=str(MODELS / "head.tflite")),
            output_confidence_masks=True))
        self._ready = True

    def warm_up(self):
        with self._lock:
            self._load()

    def analyze(self, rgb: np.ndarray) -> Analysis:
        with self._lock:
            self._load()
            probs = self._segment(rgb)
            faces = [f for f in self._faces(rgb) if self._on_person(probs, f)]
            for face in faces:
                self._refine_head(rgb, probs, face)
            hands, bones = self._hand_masks(rgb)
            probs = probs * (1 - bones) + np.eye(N_LABELS, dtype=np.float32)[SKIN] * bones
            probs = _snap_to_edges(rgb, probs)
            result = Analysis(rgb, probs, faces, [], [], hands)
            result.lines = self._find_lines(result)
            result.strands = self._find_strands(result)
            return result

    # -- models -----------------------------------------------------------

    @staticmethod
    def _run(net, rgb):
        x = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None]
        net.setInput(x)
        out = net.forward()
        out = (out[0] if isinstance(out, (tuple, list)) else out)
        out = out.reshape(out.shape[-3:]).transpose(1, 2, 0)
        out = np.exp(out - out.max(-1, keepdims=True))
        out /= out.sum(-1, keepdims=True)
        return out

    def _clothes_probs(self, rgb):
        h, w = rgb.shape[:2]
        a = self._run(self._clothes, rgb)
        b = self._run(self._clothes, rgb[:, ::-1].copy())
        raw = (a + b[:, ::-1]) / 2
        small = np.zeros(raw.shape[:2] + (N_LABELS,), np.float32)
        for i, label in enumerate(_CLOTHES_MAP):
            small[..., label] += raw[..., i]
        return np.clip(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)

    def _segment(self, rgb):
        """Whole photo first, then a closer look at just the people."""
        h, w = rgb.shape[:2]
        probs = self._clothes_probs(rgb)
        ys, xs = np.where(probs[..., BG] < 0.5)
        if len(xs) < 200:
            return probs
        x0, x1 = np.percentile(xs, [0.5, 99.5])
        y0, y1 = np.percentile(ys, [0.5, 99.5])
        side = max(x1 - x0, y1 - y0)
        pad = side * 0.12
        x0, x1 = int(max(0, x0 - pad)), int(min(w, x1 + pad))
        y0, y1 = int(max(0, y0 - pad)), int(min(h, y1 + pad))
        if (x1 - x0) * (y1 - y0) < 0.72 * w * h:
            close = self._clothes_probs(rgb[y0:y1, x0:x1].copy())
            weight = _feather(y1 - y0, x1 - x0, (x0 > 0, y0 > 0, x1 < w, y1 < h)) * 0.75
            part = probs[y0:y1, x0:x1]
            part[:] = part * (1 - weight) + close * weight
        return probs

    def _faces(self, rgb):
        import mediapipe as mp
        h, w = rgb.shape[:2]
        found: list[Face] = []

        def detect(img, ox, oy):
            ih, iw = img.shape[:2]
            res = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
            for marks, shapes in zip(res.face_landmarks, res.face_blendshapes):
                pts = np.array([[m.x * iw + ox, m.y * ih + oy] for m in marks], np.float32)
                smiles = [s.score for s in shapes if s.category_name in ("mouthSmileLeft", "mouthSmileRight")]
                face = Face(pts, float(np.mean(smiles or [0])))
                c = pts.mean(0)
                if all(np.linalg.norm(c - f.points.mean(0)) > 0.5 * max(f.width, face.width) for f in found):
                    found.append(face)

        detect(rgb, 0, 0)
        if not found:  # small or distant faces: look again in overlapping tiles
            side = int(min(h, w) * 0.6)
            for y in {0, (h - side) // 2, h - side}:
                for x in {0, (w - side) // 2, w - side}:
                    detect(rgb[y:y + side, x:x + side].copy(), x, y)
        return found

    @staticmethod
    def _on_person(probs, face):
        """Reflections, posters and patterns can look like faces too."""
        h, w = probs.shape[:2]
        q = np.clip(face.points[:468:5].astype(int), 0, [w - 1, h - 1])
        return probs[q[:, 1], q[:, 0]][:, [SKIN, HAIR]].sum(1).mean() > 0.35

    def _hand_masks(self, rgb):
        """(what a hand covers, what is certainly hand)"""
        import mediapipe as mp
        h, w = rgb.shape[:2]
        mask, sure = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
        found = self._hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        for marks in found.hand_landmarks:
            p = np.array([[m.x * w, m.y * h] for m in marks], np.float32)
            palm = np.linalg.norm(p[5] - p[17])
            cv2.fillConvexPoly(mask, cv2.convexHull(p).astype(np.int32), 255)
            grow = int(palm * 0.18) * 2 + 1
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
            cv2.fillConvexPoly(sure, cv2.convexHull(p[[0, 1, 5, 9, 13, 17]]).astype(np.int32), 255)
            for finger in ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
                cv2.polylines(sure, [p[list(finger)].astype(np.int32)], False, 255, max(2, int(palm * 0.2)))
        return mask > 0, cv2.GaussianBlur(sure.astype(np.float32) / 255, (0, 0), 2)[..., None]

    def _line_map(self, rgb, long_side):
        h, w = rgb.shape[:2]
        s = long_side / max(h, w)
        size = (max(64, round(w * s / 16) * 16), max(64, round(h * s / 16) * 16))
        x = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32)
        x = (x - np.array([103.5, 116.2, 123.6], np.float32)).transpose(2, 0, 1)[None]
        self._lines.setInput(x)
        out = np.asarray(self._lines.forward(self._lines.getUnconnectedOutLayersNames())[-1]).squeeze()
        return 1 / (1 + np.exp(-out))

    def _find_lines(self, a):
        h, w = a.rgb.shape[:2]
        full = cv2.resize(self._line_map(a.rgb, 896), (w // 2, h // 2))
        # Look closer at people who only fill part of the frame.
        ys, xs = np.where(a.probs[..., BG] < 0.5)
        if len(xs) > 500:
            x0, x1 = (int(v) for v in np.percentile(xs, [0.2, 99.8]))
            y0, y1 = (int(v) for v in np.percentile(ys, [0.2, 99.8]))
            pad = int(max(x1 - x0, y1 - y0) * 0.08)
            x0, y0 = max(0, x0 - pad) // 2 * 2, max(0, y0 - pad) // 2 * 2
            x1, y1 = min(w, x1 + pad) // 2 * 2, min(h, y1 + pad) // 2 * 2
            if max(x1 - x0, y1 - y0) < 0.75 * max(w, h):
                near = self._line_map(a.rgb[y0:y1, x0:x1].copy(), 896)
                part = full[y0 // 2:y1 // 2, x0 // 2:x1 // 2]
                near = cv2.resize(near, part.shape[::-1], interpolation=cv2.INTER_AREA)
                person = 1 - cv2.resize(a.probs[y0:y1, x0:x1, BG], part.shape[::-1])
                part[:] = part * (1 - person) + near * person
        # Knitwear, grass and rugs light up everywhere at once: that is texture, not line.
        r = int(a.unit * 0.11) | 1
        busy = cv2.GaussianBlur(full, (0, 0), r)
        calm = np.clip(1.6 - busy * 3.2, 0, 1)
        skin = cv2.resize(a.probs[..., SKIN], calm.shape[::-1])
        full = full * np.maximum(calm, skin)  # fingers are close together, but never texture
        return trace(full, 2.0, a.unit * 0.07)

    def _find_strands(self, a):
        hair = a.probs[..., HAIR] > 0.5
        if hair.sum() < 500:
            return []
        h, w = a.rgb.shape[:2]
        ys, xs = np.where(hair)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        crop = a.rgb[y0:y1, x0:x1]
        s = 640 / max(crop.shape[:2])
        size = (max(64, round(crop.shape[1] * s / 32) * 32), max(64, round(crop.shape[0] * s / 32) * 32))
        x = cv2.resize(crop, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        self._strands.setInput(x.transpose(2, 0, 1)[None])
        out = self._strands.forward()
        out = np.asarray(out[0] if isinstance(out, (tuple, list)) else out).squeeze()
        dark = np.clip((1 - cv2.resize(out, size)) * 1.6, 0, 1)
        inside = cv2.resize(hair[y0:y1, x0:x1].astype(np.float32), size)
        scale = (x1 - x0) / size[0]
        strands = trace(dark * inside, scale, a.unit * 0.16, threshold=0.22, sigma=11)
        for st in strands:
            st.points += np.array([x0, y0], np.float32)
        return strands

    def _refine_head(self, rgb, probs, face):
        """A close look at each head gives crisp fringes and necklines."""
        import mediapipe as mp
        h, w = rgb.shape[:2]
        c, size = face.points.mean(0), face.width * 1.5
        x0, x1 = int(max(0, c[0] - size)), int(min(w, c[0] + size))
        y0, y1 = int(max(0, c[1] - size)), int(min(h, c[1] + size))
        crop = rgb[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        out = 0
        for flip in (1, -1):
            found = self._head.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop[:, ::flip].copy()))
            masks = np.stack([np.squeeze(m.numpy_view()) for m in found.confidence_masks], -1).astype(np.float32)
            out = out + cv2.resize(masks, (cw, ch), interpolation=cv2.INTER_CUBIC)[:, ::flip] / 2
        hair, skin = np.clip(out[..., 1], 0, 1), np.clip(out[..., 2] + out[..., 3], 0, 1)
        part = probs[y0:y1, x0:x1]
        beard = _beard(crop, part[..., HAIR], face.points - np.float32([x0, y0]))
        hair, skin = np.maximum(hair, beard), skin * (1 - beard)
        rest = np.clip(1 - skin - hair, 0, 1)

        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dist = np.hypot(xx - c[0], yy - c[1]) / (size * 0.92)
        weight = (np.clip((1 - dist) / 0.25, 0, 1) * 0.8)[..., None]
        others = [BG, TOP, BOTTOM]  # the clothing parser knows these apart better
        mass = part[..., others].sum(-1) + 1e-4
        merged = np.zeros_like(part)
        merged[..., SKIN], merged[..., HAIR] = skin, hair
        for i in others:
            merged[..., i] = rest * (part[..., i] + 1e-4 / 3) / mass
        part[:] = part * (1 - weight) + merged * weight


def _beard(rgb, hair, p):
    """The head model takes beards for skin; the clothing parser half sees them."""
    h, w = hair.shape
    jaw = np.vstack([p[[234, 132, 172, 150, 152, 379, 397, 361, 454]], p[[425, 2, 205]]])
    chin = p[152] + (p[152] - p[1]) * 0.45   # beards hang below the jaw
    low = np.vstack([p[[172, 397]], chin[None], p[[2]]])
    area = np.zeros((h, w), np.uint8)
    cv2.fillPoly(area, [jaw.astype(np.int32)], 1)
    cv2.fillConvexPoly(area, cv2.convexHull(low.astype(np.int32)), 1)
    light = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0], (0, 0), 2).astype(np.float32)
    q = np.clip(p[[50, 280, 151, 205, 425]].astype(int), 0, [w - 1, h - 1])
    cheek = np.median(light[q[:, 1], q[:, 0]]) + 1
    dark = np.clip((0.72 - light / cheek) / 0.25, 0, 1)
    sure = (area > 0) & (hair > 0.3)
    if sure.sum() < 50 or hair[area > 0].mean() < 0.07 or np.median(light[sure]) > cheek * 0.8:
        return np.zeros((h, w), np.float32)  # none, or a white one, which stays white anyway
    beard = np.clip((hair + dark * 0.4 - 0.25) / 0.25, 0, 1) * area
    return cv2.GaussianBlur(beard.astype(np.float32), (0, 0), max(1.0, np.linalg.norm(p[234] - p[454]) * 0.012))


def _feather(h, w, sides):
    """Weight map that fades towards the cut sides (left, top, right, bottom)."""
    margin = max(8, int(min(h, w) * 0.06))
    x, y = np.ones(w, np.float32), np.ones(h, np.float32)
    ramp = np.linspace(0, 1, margin, dtype=np.float32)
    left, top, right, bottom = sides
    if left: x[:margin] = ramp
    if right: x[-margin:] = np.minimum(x[-margin:], ramp[::-1])
    if top: y[:margin] = ramp
    if bottom: y[-margin:] = np.minimum(y[-margin:], ramp[::-1])
    return (y[:, None] * x[None])[..., None]


def _snap_to_edges(rgb, probs):
    """Pull soft label borders onto real edges in the photo."""
    guide = cv2.GaussianBlur(rgb, (0, 0), 1.5)
    out = np.empty_like(probs)
    for i in range(probs.shape[-1]):
        out[..., i] = cv2.ximgproc.guidedFilter(guide, probs[..., i], 10, 120.0)
    out = np.clip(out, 0, 1)
    return out / np.maximum(out.sum(-1, keepdims=True), 1e-4)
