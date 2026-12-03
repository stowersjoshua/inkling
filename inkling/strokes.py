"""Turn a soft "there is a line here" map into smooth vector strokes."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Stroke:
    points: np.ndarray   # (n, 2) in working pixels
    strength: float      # how sure the detector was, 0..1
    length: float


def trace(response: np.ndarray, scale: float, min_length: float, threshold=0.28, sigma=4.0) -> list[Stroke]:
    """response is small; `scale` maps it back to working pixels."""
    soft = cv2.GaussianBlur(response, (0, 0), 0.8)
    local = cv2.blur(soft, (17, 17))
    mask = ((soft > threshold) & (soft > local * 1.05)).astype(np.uint8) * 255
    skeleton = cv2.ximgproc.thinning(mask) > 0
    out = []
    for path in _link(_walk(skeleton)):
        pts = np.array(path, np.float32)[:, ::-1]
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) * scale
        if length < min_length:
            continue
        if length > 2.2 * float(np.linalg.norm(np.ptp(pts, axis=0))) * scale and length < min_length * 8:
            continue  # a squiggle, not a contour
        xy = pts.astype(int)
        strength = float(soft[xy[:, 1], xy[:, 0]].mean())
        out.append(Stroke(smooth(pts * scale + scale / 2, sigma)[::3], strength, length))
    return out


def smooth(pts: np.ndarray, sigma: float, closed=False) -> np.ndarray:
    """Gaussian smoothing along a polyline; open ends stay where they are."""
    n = len(pts)
    if n < 5 or sigma <= 0:
        return pts
    r = int(min(sigma * 3, n - 1))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    if closed:
        p = np.concatenate([pts[-r:], pts, pts[:r]])
    else:  # reflect through the endpoints
        p = np.concatenate([2 * pts[0] - pts[r:0:-1], pts, 2 * pts[-1] - pts[-2:-r - 2:-1]])
    return np.stack([np.convolve(p[:, i], k, "valid") for i in (0, 1)], 1).astype(np.float32)


_N8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def _touches(q, n4, y, x):
    return any(max(abs(q[0] - y - dy), abs(q[1] - x - dx)) <= 1 for dy, dx in n4)


def _walk(skeleton):
    """Split a one-pixel skeleton into paths between ends and junctions."""
    pixels = set(map(tuple, np.argwhere(skeleton).tolist()))
    # Staircase corners look like junctions; a diagonal step does the same job.
    for y, x in sorted(pixels):
        n4 = [(dy, dx) for dy, dx in _N8[:4] if (y + dy, x + dx) in pixels]
        if len(n4) == 2 and n4[0][0] + n4[1][0] != 0 and n4[0][1] + n4[1][1] != 0:
            corner = (y - n4[0][0] - n4[1][0], x - n4[0][1] - n4[1][1])
            others = [(y + dy, x + dx) for dy, dx in _N8[4:] if (y + dy, x + dx) in pixels]
            inner = (y + n4[0][0] + n4[1][0], x + n4[0][1] + n4[1][1])
            if corner not in pixels and all(q == inner or _touches(q, n4, y, x) for q in others):
                pixels.discard((y, x))

    def near(p):
        return [q for dy, dx in _N8 if (q := (p[0] + dy, p[1] + dx)) in pixels]

    degree = {p: len(near(p)) for p in pixels}
    seen, paths = set(), []

    def follow(start, first):
        path, prev, cur = [start], start, first
        while True:
            path.append(cur)
            if degree[cur] != 2:
                return path
            seen.add(cur)
            step = [q for q in near(cur) if q != prev and q not in seen]
            if not step:
                return path
            prev, cur = cur, step[0]

    for p, d in degree.items():
        if d != 2:
            for q in near(p):
                if q not in seen:
                    path = follow(p, q)
                    if len(path) > 2:
                        paths.append(path)
    for p, d in degree.items():  # closed loops have no ends
        if d == 2 and p not in seen:
            seen.add(p)
            paths.append(follow(p, near(p)[0]))
    return paths


def _link(paths, reach=7.0, min_cos=0.8):
    """Join paths that meet and carry on in the same direction."""
    paths = [p for p in paths if len(p) > 3]
    ends = []
    for i, p in enumerate(paths):
        a = np.array(p, np.float32)
        k = min(10, len(a) - 1)
        for side, (tip, inner) in enumerate(((a[0], a[k]), (a[-1], a[-1 - k]))):
            v = tip - inner
            ends.append((i, side, tip, v / (np.linalg.norm(v) + 1e-6)))
    if not ends:
        return paths
    grid: dict[tuple[int, int], list[int]] = {}
    for e, (_, _, tip, _) in enumerate(ends):
        grid.setdefault((int(tip[0] // 7), int(tip[1] // 7)), []).append(e)
    pairs = []
    for e, (i, _, tip, v) in enumerate(ends):
        gy, gx = int(tip[0] // 7), int(tip[1] // 7)
        for y in (gy - 1, gy, gy + 1):
            for x in (gx - 1, gx, gx + 1):
                for f in grid.get((y, x), ()):
                    if f > e and ends[f][0] != i and np.linalg.norm(ends[f][2] - tip) <= reach:
                        c = -float(v @ ends[f][3])
                        if c > min_cos:
                            pairs.append((c, e, f))
    partner = {}
    for _, e, f in sorted(pairs, reverse=True):
        if e not in partner and f not in partner:
            partner[e], partner[f] = f, e
    out, used = [], set()
    order = sorted(range(len(paths)), key=lambda i: (2 * i in partner) + (2 * i + 1 in partner))
    for i in order:
        if i in used:
            continue
        # Start from a free end when there is one.
        enter = 2 * i if 2 * i not in partner else 2 * i + 1
        chain = []
        while True:
            j, side = enter // 2, enter % 2
            if j in used:
                break
            used.add(j)
            chain += paths[j] if side == 0 else paths[j][::-1]
            leave = 2 * j + (1 - side)
            if leave not in partner:
                break
            enter = partner[leave]
        out.append(chain)
    return out
