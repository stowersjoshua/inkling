"""Painting by hand, with a little help finding the edges."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .art import NO_PAINT, Edits, same_line


def trail(shape, points: np.ndarray, size: float) -> np.ndarray:
    """A round-tipped brush stroke as a 0/1 mask."""
    mask = np.zeros(shape, np.uint8)
    p = np.round(points).astype(np.int32)
    cv2.polylines(mask, [p], False, 1, max(1, round(size)))
    for q in (p[0], p[-1]):
        cv2.circle(mask, tuple(int(v) for v in q), max(1, round(size / 2)), 1, -1)
    return mask


def snap(rgb: np.ndarray, points: np.ndarray, size: float) -> np.ndarray:
    """A stroke whose rim follows edges in the photo.

    The middle of the stroke is always painted and nothing outside it ever is,
    so the result can be tidier than the hand but never surprising.
    """
    h, w = rgb.shape[:2]
    whole = trail((h, w), points, size)
    core = trail((h, w), points, size * 0.4)
    x0, y0 = np.maximum(points.min(0) - size * 1.2, 0).astype(int)
    x1, y1 = np.minimum(points.max(0) + size * 1.2, [w, h]).astype(int)
    if size < 10 or x1 - x0 < 8 or y1 - y0 < 8:
        return whole
    k = min(1.0, 420 / max(x1 - x0, y1 - y0))
    dim = (max(8, round((x1 - x0) * k)), max(8, round((y1 - y0) * k)))
    small = lambda m: cv2.resize(m[y0:y1, x0:x1], dim, interpolation=cv2.INTER_NEAREST)
    inside, sure = small(whole), small(core)
    state = np.where(sure > 0, cv2.GC_FGD, np.where(inside > 0, cv2.GC_PR_FGD, cv2.GC_BGD)).astype(np.uint8)
    if (state == cv2.GC_BGD).sum() < 30 or (state == cv2.GC_FGD).sum() < 10:
        return whole
    cv2.grabCut(cv2.resize(rgb[y0:y1, x0:x1], dim, interpolation=cv2.INTER_AREA), state, None,
                np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    keep = np.isin(state, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.float32)
    keep = cv2.GaussianBlur(keep, (0, 0), 1.2)
    out = np.zeros_like(whole)
    out[y0:y1, x0:x1] = cv2.resize(keep, (x1 - x0, y1 - y0)) > 0.5
    return (out | core) & whole


def paint(edits: Edits, mask: np.ndarray, label: int) -> Edits:
    return replace(edits, paint=np.where(mask > 0, np.uint8(label), edits.paint))


def remove_lines(edits: Edits, lines, reach: float) -> Edits:
    added = tuple(a for a in edits.added if not any(same_line(a, b, reach) for b in lines))
    return replace(edits, added=added, removed=edits.removed + tuple(lines))


def add_lines(edits: Edits, lines, reach: float) -> Edits:
    removed = tuple(a for a in edits.removed if not any(same_line(a, b, reach) for b in lines))
    return replace(edits, removed=removed, added=edits.added + tuple(lines))


def restore(edits: Edits, mask: np.ndarray, features: dict[str, tuple]) -> Edits:
    """Undo every touch-up under the mask. Returns the same object if there was none."""
    h, w = mask.shape

    def under(p):
        q = np.clip(np.asarray(p).astype(int), 0, [w - 1, h - 1])
        return mask[q[:, 1], q[:, 0]] > 0

    painted = edits.paint
    if ((painted != NO_PAINT) & (mask > 0)).any():
        painted = np.where(mask > 0, np.uint8(NO_PAINT), painted)
    marks = []
    for mark in edits.marks:  # pen strokes are cut, so the rest of a long one stays
        color, width, p = mark
        hit = under(p)
        if not hit.any():
            marks.append(mark)
            continue
        for part in np.split(np.arange(len(p)), np.where(np.diff(hit))[0] + 1):
            if not hit[part[0]] and len(part) > 3:
                marks.append((color, width, p[part]))
    removed = tuple(p for p in edits.removed if not under(p).any())
    added = tuple(p for p in edits.added if not under(p).any())
    face = {k: t for k, t in edits.face.items()
            if k not in features or not under([[(features[k][0] + features[k][2]) / 2,
                                                (features[k][1] + features[k][3]) / 2]]).any()}
    same = (painted is edits.paint and len(marks) == len(edits.marks) and all(a is b for a, b in zip(marks, edits.marks))
            and len(removed) == len(edits.removed) and len(added) == len(edits.added) and len(face) == len(edits.face))
    return edits if same else Edits(painted, tuple(marks), removed, added, face)
