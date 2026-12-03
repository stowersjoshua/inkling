"""Draw the analyzed photo as flat ink artwork.

`Scene` holds geometry derived from the analysis and the user's touch-ups.
`draw()` paints it on any cairo context, so the same code makes the live
preview, the PNG, the SVG/PDF and the printed page.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field, replace

import cairo
import cv2
import numpy as np

from .strokes import smooth
from .vision import BG, BOTTOM, HAIR, N_LABELS, SKIN, TOP, Analysis

NO_PAINT = 255
PAD = 48  # labels are extended past the photo edge so shapes run off the page


@dataclass(frozen=True)
class Look:
    ink: str = "#1b1a1c"
    paper: str = "#ffffff"
    background: str = "#00a3e4"
    accent: str = "#8fd3f2"
    line: float = 1.0            # pen width multiplier
    detail: float = 0.5          # how many contour lines are kept
    smoothness: float = 0.45     # how simplified the shapes are
    hair: str = "solid"          # solid | strands
    shine: float = 0.45          # slivers of light in solid hair / strand count
    top: str = "ink"             # ink | paper | pattern | accent
    bottom: str = "ink"
    scene: str = "flat"          # flat | lines | tones
    lashes: bool = True

    def with_(self, **kw) -> "Look":
        return replace(self, **kw)


@dataclass(frozen=True)
class Tweak:
    """The user's adjustment to one facial feature. Distances are in face widths."""
    dx: float = 0.0
    dy: float = 0.0
    size: float = 1.0
    smile: float = 0.0
    hidden: bool = False


@dataclass(frozen=True)
class Edits:
    """Everything changed by hand. Never edited in place, so undo can keep old copies."""
    paint: np.ndarray                          # label per pixel, or NO_PAINT
    marks: tuple = ()                          # ("ink" | "paper", width, points)
    removed: tuple[np.ndarray, ...] = ()       # found lines to leave out
    added: tuple[np.ndarray, ...] = ()         # found lines to bring back
    face: dict[str, Tweak] = field(default_factory=dict)  # "0:mouth" -> Tweak


def same_line(a: np.ndarray, b: np.ndarray, reach: float) -> bool:
    """Whether most of line a lies on line b."""
    d = np.linalg.norm(a[:, None] - b[None], axis=2).min(1)
    return bool((d < reach).mean() > 0.6)


def rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def mix(a: str, b: str, t: float) -> str:
    return "#" + "".join(f"{round((x * (1 - t) + y * t) * 255):02x}" for x, y in zip(rgb(a), rgb(b)))


# -- geometry --------------------------------------------------------------

def outlines(mask: np.ndarray, soften: float, offset: int, scale: float, min_area: float,
             calm: float = 0.0, pins: np.ndarray | None = None) -> list[np.ndarray]:
    """Smooth closed curves around a soft mask (0..1).

    `calm` (mask pixels) irons out wobbles up to that size while leaving real
    corners, like the tip of a lock of hair, where they are. `pins` marks spots
    that must not move, so neighboring shapes keep meeting there.
    """
    m = cv2.GaussianBlur(mask, (0, 0), max(0.6, soften))
    found, _ = cv2.findContours((m > 0.5).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in found:
        if cv2.contourArea(c) * scale * scale < min_area or len(c) < 12:
            continue
        p = smooth(c[:, 0].astype(np.float32), 1.2 + soften * 0.9, closed=True)
        if calm > 0 and len(p) > 40:
            broad = smooth(p, min(calm * 7, len(p) / 8), closed=True)
            off = np.linalg.norm(p - broad, axis=1)
            sharp = np.clip((off - calm) / (calm * 1.5), 0, 1)
            if pins is not None:
                sharp = np.maximum(sharp, pins[c[:, 0, 1], c[:, 0, 0]] * 1.0)
            sharp = smooth(np.stack([sharp, sharp], 1), calm * 2.5, closed=True)[:, :1].clip(0, 1)
            p = broad * (1 - sharp) + p * sharp
        out.append((p[::2] + 0.5 - offset) * scale)
    return out


def add_curve(ctx: cairo.Context, p: np.ndarray, closed: bool):
    """Catmull-Rom through the points, as bezier segments."""
    n = len(p)
    if n < 2:
        return
    if closed:
        prev, nxt = np.roll(p, 1, 0), np.roll(p, -1, 0)
    else:
        prev, nxt = np.vstack([p[:1], p[:-1]]), np.vstack([p[1:], p[-1:]])
    t = (nxt - prev) / 6
    end = nxt if closed else p[1:]
    c1 = (p + t)[:len(end)]
    c2 = end - (np.roll(t, -1, 0) if closed else t[1:])
    ctx.move_to(*p[0].tolist())
    for a in np.hstack([c1, c2, end]).tolist():
        ctx.curve_to(*a)
    if closed:
        ctx.close_path()


def resample(p: np.ndarray, n: int) -> np.ndarray:
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    if d[-1] <= 0:
        return np.repeat(p[:1], n, 0)
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, p[:, i]) for i in (0, 1)], 1)


def curve(points, n=28) -> np.ndarray:
    """A smooth curve through a handful of control points."""
    p = np.asarray(points, np.float64)
    if len(p) == 2:
        return resample(p, n)
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(len(p) - 1):
        a, b, c, d = ext[i:i + 4]
        t = np.linspace(0, 1, 10, endpoint=False)[:, None]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return resample(np.vstack(out + [p[-1:]]), n)


def pen(ctx: cairo.Context, pts: np.ndarray, width, start=0.35, end=0.35, taper=0.3):
    """One brush stroke. width is a number or per-point array; ends thin to start/end."""
    n = len(pts)
    if n < 2:
        return
    t = np.linspace(0, 1, n)
    w = np.full(n, float(width)) if np.isscalar(width) else np.asarray(width, float)
    ease = lambda x: np.sin(np.clip(x, 0, 1) * math.pi / 2)
    w = w * (start + (1 - start) * ease(t / taper)) * (end + (1 - end) * ease((1 - t) / taper)) / 2
    d = np.gradient(pts, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([-d[:, 1], d[:, 0]], 1) * w[:, None]
    add_curve(ctx, np.vstack([pts + nrm, (pts - nrm)[::-1]]), True)
    ctx.set_fill_rule(cairo.FILL_RULE_WINDING)
    ctx.fill()
    for i in (0, -1):
        ctx.arc(*pts[i].tolist(), max(w[i], 0.01), 0, 2 * math.pi)
        ctx.fill()


# -- scene -----------------------------------------------------------------

class Scene:
    def __init__(self, analysis: Analysis):
        self.a = analysis
        w, h = analysis.size
        self.size = (w, h)
        self.edits = self.untouched()
        self.lock = threading.RLock()          # held while drawing
        # What the latest drawing contained, so the app can point at it:
        self.drawn: list[np.ndarray] = []      # lines shown
        self.unused: list[np.ndarray] = []     # lines found but not shown
        self.features: dict[str, tuple] = {}   # "0:mouth" -> x0, y0, x1, y1
        self._cache: dict = {}
        gray = cv2.cvtColor(analysis.rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        self._gray = gray
        labels = analysis.probs.argmax(-1)
        self.suggest = {}
        for label in (TOP, BOTTOM):
            px = gray[labels == label]
            self.suggest[label] = "paper" if len(px) > 100 and np.median(px) > 135 else "ink"

        people = labels != BG
        self.has_person = bool(people.mean() > 0.004)
        ys, xs = np.where(people)
        self.bounds = ((*np.percentile(xs, [0.3, 99.7]), *np.percentile(ys, [0.3, 99.7]))
                       if self.has_person else (0, w, 0, h))  # x0, x1, y0, y1
        edge = lambda strip: float(strip.mean()) > 0.02
        self.touches = dict(left=edge(people[:, 2]), right=edge(people[:, -3]),
                            top=edge(people[2]), bottom=edge(people[-3]))

    def untouched(self) -> Edits:
        return Edits(np.full(self.size[::-1], NO_PAINT, np.uint8))

    def use(self, edits: Edits):
        if edits.paint is not self.edits.paint:
            self._cache.clear()
        for which in ("removed", "added"):
            if getattr(edits, which) is not getattr(self.edits, which):
                self._cache.pop((which,), None)
        self.edits = edits

    def _cached(self, key, make):
        if key not in self._cache:
            for old in [k for k in self._cache if k[0] == key[0]]:
                del self._cache[old]
            self._cache[key] = make()
        return self._cache[key]

    # -- derived geometry

    def _half(self):
        """Half-size probabilities with touch-ups, padded past the photo edge."""
        def make():
            w, h = self.size
            p = cv2.resize(self.a.probs, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            own = cv2.resize(self.edits.paint, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
            for i in np.unique(own[own != NO_PAINT]):
                p[own == i] = np.eye(N_LABELS, dtype=np.float32)[i] * 3
            return cv2.copyMakeBorder(p, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
        return self._cached(("half",), make)

    def labels(self, smoothness: float):
        """Half-size map of what each pixel is."""
        def make():
            w, h = self.size
            p = cv2.GaussianBlur(self._half(), (0, 0), 0.8 + smoothness * self.a.unit * 0.008)
            lab = self._tidy(p.argmax(-1).astype(np.uint8))
            # Touch-ups always win, however small.
            own = cv2.resize(self.edits.paint, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
            own = cv2.copyMakeBorder(own, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
            return np.where(own == NO_PAINT, lab, own)
        return self._cached(("labels", smoothness), make)

    def _tidy(self, lab):
        """Fold specks into whatever surrounds them."""
        small = (self.a.unit * 0.5 * 0.1) ** 2
        for label in range(N_LABELS):
            n, comp, stats, _ = cv2.connectedComponentsWithStats((lab == label).astype(np.uint8), connectivity=4)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] < small * (2.5 if label in (TOP, BOTTOM) else 1):
                    x, y, w, h = stats[i, :4]
                    x0, y0 = max(0, x - 2), max(0, y - 2)
                    win = np.s_[y0:y + h + 2, x0:x + w + 2]
                    me = comp[win] == i
                    ring = cv2.dilate(me.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~me
                    if ring.any():
                        lab[win][me] = np.bincount(lab[win][ring], minlength=N_LABELS).argmax()
        # Little islands away from the person (a foot under the duvet, a door knob)...
        big = (self.a.unit * 0.5 * 0.5) ** 2
        n, comp, stats, _ = cv2.connectedComponentsWithStats((lab != BG).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < big and n > 2:
                lab[comp == i] = BG
        # ...and holes in clothing, where something stood in front.
        n, comp, stats, _ = cv2.connectedComponentsWithStats((lab == BG).astype(np.uint8), connectivity=4)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < big:
                me = comp == i
                ring = cv2.dilate(me.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~me
                around = np.bincount(lab[ring], minlength=N_LABELS)
                cloth = around[TOP] + around[BOTTOM]
                if cloth > 0.7 * around.sum() or (cloth > 0.2 * around.sum() and cloth + around[HAIR] > 0.85 * around.sum()):
                    lab[me] = around.argmax()
        return lab

    def region(self, labels: tuple[int, ...], smoothness):
        """Outline of one or more labels taken together."""
        def make():
            m = np.isin(self.labels(smoothness), labels).astype(np.float32)
            return outlines(m, 0.8 + smoothness * 1.2, PAD, 2.0, (self.a.unit * 0.05) ** 2,
                            calm=smoothness * self.a.unit * 0.012, pins=self._junctions(smoothness))
        return self._cached((f"region{labels}", smoothness), make)

    def _junctions(self, smoothness):
        """Where three or more labels meet."""
        def make():
            lab = self.labels(smoothness)
            k = np.ones((3, 3), np.uint8)
            count = sum(cv2.dilate((lab == i).astype(np.uint8), k) for i in range(N_LABELS))
            r = max(3, int(self.a.unit * 0.012)) * 2 + 1
            pins = cv2.dilate((count >= 3).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
            hands = cv2.resize(self.a.hands.astype(np.uint8), (self.size[0] // 2, self.size[1] // 2))
            pins[PAD:-PAD, PAD:-PAD] |= hands  # fingers are not wobbles
            return pins
        return self._cached(("junctions", smoothness), make)

    def _border_distance(self, smoothness):
        """Distance in working pixels to the nearest border between labels."""
        def make():
            lab = self.labels(smoothness)
            k = np.ones((3, 3), np.uint8)
            edge = cv2.dilate(lab, k) != cv2.erode(lab, k)
            d = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 3) * 2
            return d[PAD:-PAD, PAD:-PAD]
        return self._cached(("border", smoothness), make)

    def lines(self, smoothness):
        """Photo contours sorted by region, minus those the region outlines already draw."""
        def make():
            w, h = self.size
            lab = self.labels(smoothness)[PAD:-PAD, PAD:-PAD]
            dist = self._border_distance(smoothness)
            u = self.a.unit
            faces = np.zeros(lab.shape, np.uint8)
            for f in self.a.faces:
                # The inner face is drawn from landmarks, so keep detector lines to its rim.
                oval = f.points[FACE_OVAL]
                c = f.points[[1, 4, 168]].mean(0) * 0.35 + oval.mean(0) * 0.65
                if f.profile:  # landmarks guess here; trust the photo for all but the eyes
                    for eye in EYES:
                        e = f.points[eye["up"] + eye["low"] + eye["crease"]]
                        m = e.mean(0)
                        cv2.fillConvexPoly(faces, cv2.convexHull(((m + (e - m) * 1.5) / 2).astype(np.int32)), 1)
                else:
                    cv2.fillPoly(faces, [((c + (oval - c) * 0.86) / 2).astype(np.int32)], 1)
            hands = cv2.resize(self.a.hands.astype(np.uint8), lab.shape[::-1], interpolation=cv2.INTER_NEAREST)
            faces[hands > 0] = 0
            # Eyes, brows and mouths are drawn already; glasses, scars and dimples are not.
            taken = np.zeros(lab.shape, np.uint8)
            for f in self.a.faces:
                for name, idx in FEATURES.items():
                    if name != "nose":
                        cv2.fillConvexPoly(taken, cv2.convexHull((f.points[idx] / 2).astype(np.int32)), 1)
            r = int(u * 0.015) * 2 + 1
            taken = cv2.dilate(taken, np.ones((r, r), np.uint8))
            out = {i: [] for i in range(N_LABELS)}
            out["inner"] = []
            for s in self.a.lines:
                x = np.clip((s.points[:, 0] / 2).astype(int), 0, lab.shape[1] - 1)
                y = np.clip((s.points[:, 1] / 2).astype(int), 0, lab.shape[0] - 1)
                at = lab[y, x]
                for a, b in _runs((faces[y, x] > 0) & (taken[y, x] == 0)):
                    if b - a > 3 and np.linalg.norm(np.ptp(s.points[a:b], axis=0)) > u * 0.06:
                        out["inner"].append(s.points[a:b])
                keep = (dist[y, x] > u * 0.035) & (faces[y, x] == 0)
                for a, b in _runs(keep):
                    if b - a < 4:
                        continue
                    pts = s.points[a:b]
                    length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
                    if length < u * 0.06 or length > 2.2 * np.linalg.norm(np.ptp(pts, axis=0)):
                        continue
                    label = int(np.bincount(at[a:b], minlength=N_LABELS).argmax())
                    out[label].append((s.strength, length, pts))
            jaws = []
            for f in self.a.faces:  # the jawline, where it crosses skin
                if f.profile:
                    continue
                pts = curve(f.points[JAW], 120)
                x = np.clip((pts[:, 0] / 2).astype(int), 0, lab.shape[1] - 1)
                y = np.clip((pts[:, 1] / 2).astype(int), 0, lab.shape[0] - 1)
                keep = (lab[y, x] == SKIN) & (dist[y, x] > u * 0.012) & (hands[y, x] == 0)
                # On a turned head the far jaw folds back across the face: skip that part.
                rim = cv2.convexHull(f.points)
                inset = np.array([cv2.pointPolygonTest(rim, (float(q[0]), float(q[1])), True) for q in pts])
                keep &= inset < f.width * 0.03
                for a, b in _runs(keep):
                    if b - a > 8 and dist[y[a:b], x[a:b]].max() > u * 0.1:
                        jaws.append(smooth(pts[a:b], 3))
            if jaws:  # and drop detector lines that repeat it
                every = np.vstack(jaws)
                fresh = []
                for strength, length, pts in out[SKIN]:
                    gap = np.linalg.norm(pts[:, None] - every[None], axis=2).min(1)
                    for a, b in _runs(gap > u * 0.07):
                        part = pts[a:b]
                        if len(part) > 4:
                            length = float(np.linalg.norm(np.diff(part, axis=0), axis=1).sum())
                            if length > u * 0.06:
                                fresh.append((strength, length, part))
                out[SKIN] = fresh
            out["jaw"] = jaws
            return out
        return self._cached(("lines", smoothness), make)

    def _listed(self, which: str, pts: np.ndarray) -> bool:
        """Whether a line is in edits.removed or edits.added. Matched by position,
        so it holds when other settings split the lines differently."""
        listed = getattr(self.edits, which)
        if not listed:
            return False

        def make():
            w, h = self.size
            mask = np.zeros((h // 2, w // 2), np.uint8)
            cv2.polylines(mask, [(p / 2).astype(np.int32) for p in listed], False, 1, max(3, int(self.a.unit * 0.012)))
            return mask
        mask = self._cached((which,), make)
        x = np.clip((pts[:, 0] / 2).astype(int), 0, mask.shape[1] - 1)
        y = np.clip((pts[:, 1] / 2).astype(int), 0, mask.shape[0] - 1)
        return mask[y, x].mean() > 0.6

    def brows(self, face, smoothness):
        """Which eyebrows are out in the open rather than under a fringe."""
        dist = self._border_distance(smoothness)
        lab = self.labels(smoothness)[PAD:-PAD, PAD:-PAD]
        out = []
        for eye in EYES:
            q = (face.points[eye["brow"][0] + eye["brow"][1]] / 2).astype(int)
            x, y = np.clip(q[:, 0], 0, lab.shape[1] - 1), np.clip(q[:, 1], 0, lab.shape[0] - 1)
            out.append(((lab[y, x] == SKIN) & (dist[y, x] > self.a.unit * 0.015)).mean() > 0.75)
        return out

    def bearded(self, face, smoothness) -> bool:
        """Whether hair surrounds the mouth, found in the photo or painted on."""
        if face.profile:
            return False
        lab = self.labels(smoothness)[PAD:-PAD, PAD:-PAD]
        p = face.points[LIPS]
        q = ((p.mean(0) + (p - p.mean(0)) * 1.25) / 2).astype(int)
        x, y = np.clip(q[:, 0], 0, lab.shape[1] - 1), np.clip(q[:, 1], 0, lab.shape[0] - 1)
        return (lab[y, x] == HAIR).mean() > 0.4

    def shines(self):
        """The brightest locks of hair, as candidate slivers of light."""
        def make():
            lab = self._half()[PAD:-PAD, PAD:-PAD].argmax(-1)
            hair = (lab == HAIR).astype(np.uint8)
            if hair.sum() < 200:
                return []
            u = self.a.unit / 2
            g = cv2.resize(self._gray, lab.shape[::-1], interpolation=cv2.INTER_AREA)
            inside = cv2.distanceTransform(hair, cv2.DIST_L2, 3)
            ridge = cv2.GaussianBlur(g, (0, 0), u * 0.008) - cv2.GaussianBlur(g, (0, 0), u * 0.035)
            gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
            s = u * 0.04
            xx, yy, xy = (cv2.GaussianBlur(v, (0, 0), s) for v in (gx * gx, gy * gy, gx * gy))
            theta = 0.5 * np.arctan2(2 * xy, xx - yy) + math.pi / 2  # along the strand
            # Only light on hair: not a hair clip, or a chair in front of it.
            lab8 = cv2.cvtColor(cv2.resize(self.a.rgb, lab.shape[::-1], interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)
            tint = cv2.GaussianBlur(lab8, (0, 0), 2)[..., 1:].astype(np.float32)
            own = np.linalg.norm(tint - np.median(tint[hair > 0], axis=0), axis=-1) < 13
            score = np.where((inside > u * 0.05) & own, ridge, 0)
            h, w = lab.shape
            out, blocked = [], np.zeros_like(hair)
            for _ in range(40):
                i = int(np.where(blocked > 0, 0, score).argmax())
                y, x = divmod(i, w)
                if score[y, x] <= 0.5 or blocked[y, x]:
                    break
                arms = []
                for sign in (1, -1):
                    px, py, d, arm = float(x), float(y), None, []
                    for _ in range(int(u * 0.17 / 2)):
                        ix, iy = int(px), int(py)
                        if not (0 <= ix < w and 0 <= iy < h) or inside[iy, ix] < u * 0.03 or ridge[iy, ix] < 0:
                            break
                        v = np.array([math.cos(theta[iy, ix]), math.sin(theta[iy, ix])])
                        v = v * sign if d is None else (v if v @ d > 0 else -v)
                        d = v
                        arm.append((px, py))
                        px, py = px + v[0] * 2, py + v[1] * 2
                    arms.append(arm)
                pts = np.array(arms[1][::-1] + arms[0][1:], np.float32)
                cv2.circle(blocked, (x, y), int(u * 0.07), 1, -1)
                if len(pts) * 2 > u * 0.1:
                    cv2.polylines(blocked, [pts.astype(np.int32)], False, 1, int(u * 0.11))
                    out.append(resample(smooth(pts, 3), 16) * 2)
            return out
        return self._cached(("shines",), make)

    def pattern(self, label, smoothness, detail):
        """Light parts of patterned fabric."""
        def make():
            w, h = self.size
            lab = self.labels(smoothness)[PAD:-PAD, PAD:-PAD]
            inside = cv2.resize((lab == label).astype(np.float32), (w, h))
            g = cv2.GaussianBlur(self._gray, (0, 0), 1.2)
            r = self.a.unit * 0.10
            weight = cv2.GaussianBlur(inside, (0, 0), r) + 1e-3
            mean = cv2.GaussianBlur(g * inside, (0, 0), r) / weight
            m = np.clip((g - mean - 6) / 14 + 0.5, 0, 1) * (inside > 0.5)
            return outlines(m.astype(np.float32), 1.6 - detail, 0, 1.0, (self.a.unit * 0.018) ** 2)
        return self._cached((f"pattern{label}", smoothness, detail), make)

    def tones(self):
        """Two layers of shade for the scenery: (mid, dark)."""
        def make():
            w, h = self.size
            g = cv2.resize(self._gray, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            rgb8 = cv2.resize(self.a.rgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            flat = cv2.cvtColor(cv2.bilateralFilter(cv2.medianBlur(rgb8, 9), 15, 50, 12), cv2.COLOR_RGB2GRAY)
            bg = cv2.resize(self.a.probs[..., BG], (w // 2, h // 2)) > 0.5
            vals = flat[bg] if bg.sum() > 100 else flat.ravel()
            lo, hi = np.percentile(vals, [33, 68])
            f = flat.astype(np.float32)
            area = (self.a.unit * 0.12) ** 2
            p = lambda m: cv2.copyMakeBorder(m.astype(np.float32), PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
            return outlines(p(f < hi), 3.0, PAD, 2.0, area), outlines(p(f < lo), 3.0, PAD, 2.0, area)
        return self._cached(("tones",), make)


def _runs(keep):
    d = np.diff(np.concatenate([[0], keep.astype(np.int8), [0]]))
    return zip(np.where(d == 1)[0], np.where(d == -1)[0])


# -- face ------------------------------------------------------------------

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
JAW = [93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323]
EYES = (  # outer corner first: upper lid, lower lid, crease, iris center + rim, brow (top, bottom)
    dict(up=[33, 246, 161, 160, 159, 158, 157, 173, 133], low=[33, 7, 163, 144, 145, 153, 154, 155, 133],
         crease=[247, 30, 29, 27, 28, 56, 190], iris=[468, 469, 470, 471, 472],
         brow=([70, 63, 105, 66, 107], [46, 53, 52, 65, 55])),
    dict(up=[263, 466, 388, 387, 386, 385, 384, 398, 362], low=[263, 249, 390, 373, 374, 380, 381, 382, 362],
         crease=[467, 260, 259, 257, 258, 286, 414], iris=[473, 474, 475, 476, 477],
         brow=([300, 293, 334, 296, 336], [276, 283, 282, 295, 285])),
)
LIP_IN_TOP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
LIP_IN_LOW = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]


NOSE = [193, 122, 196, 417, 351, 419, 98, 97, 327, 326, 358, 279, 129, 49]
MOUTH = sorted({*LIP_IN_TOP, *LIP_IN_LOW, 61, 291, 181, 84, 17, 314, 405, 37, 0, 267})
FEATURES = {f"eye{i}": e["up"] + e["low"] + e["crease"] + e["iris"] for i, e in enumerate(EYES)}
FEATURES |= {f"brow{i}": e["brow"][0] + e["brow"][1] for i, e in enumerate(EYES)}
FEATURES |= {"nose": NOSE, "mouth": MOUTH}


def adjust(face, tweaks: dict[str, Tweak]) -> np.ndarray:
    """Landmarks after the user's changes, with the smile the photo really has."""
    p = face.points.astype(np.float64)
    fw = face.width
    for name, idx in FEATURES.items():
        idx = np.unique(idx)
        t = tweaks.get(name, Tweak())
        q, c = p[idx], p[idx].mean(0)
        if name == "mouth":
            axis = p[291] - p[61]
            half = np.linalg.norm(axis) / 2 + 1e-6
            axis = axis / (2 * half)
            up = np.array([axis[1], -axis[0]])  # at right angles to the mouth
            along = (q - (p[61] + p[291]) / 2) @ axis / half
            opening = np.linalg.norm(p[13] - p[14]) / fw  # laughing mouths need no help
            smile = face.smile * 0.55 * float(np.clip(1 - opening / 0.06, 0, 1)) + t.smile
            q = q + (along ** 2 - 0.3)[:, None] * up * smile * fw * 0.055 + along[:, None] * axis * smile * fw * 0.018
        p[idx] = c + (q - c) * t.size + np.array([t.dx, t.dy]) * fw
    return p


def draw_face(ctx, face, look: Look, brows=(True, True), tweaks=None, skin=()) -> dict[str, tuple]:
    """Draw one face; returns the box each feature occupies."""
    tweaks = tweaks or {}
    p = adjust(face, tweaks)
    fw = face.width
    boxes = {}

    def show(name) -> bool:
        q = p[FEATURES[name]]
        pad = fw * 0.025
        boxes[name] = (*(q.min(0) - pad).tolist(), *(q.max(0) + pad).tolist())
        return not tweaks.get(name, Tweak()).hidden

    lw = fw * 0.026 * look.line
    ink, paper = rgb(look.ink), rgb(look.paper)
    turn = face.turn
    up = p[10] - p[152]
    up /= np.linalg.norm(up)
    ctx.set_source_rgb(*ink)

    for i, (eye, brow) in enumerate(zip(EYES, brows)):
        if brow and show(f"brow{i}"):
            over, under = curve(p[eye["brow"][0]], 24), curve(p[eye["brow"][1]], 24)
            thick = np.linalg.norm(over - under, axis=1).mean()
            pen(ctx, (over + under) / 2, np.clip(thick * 0.62, lw, lw * 2.4), 0.15, 0.6, 0.5)
        top, low = curve(p[eye["up"]], 32), curve(p[eye["low"]], 32)
        size = np.linalg.norm(top[0] - top[-1])
        if size < fw * 0.07:  # hidden on the far side of the face
            continue
        if not show(f"eye{i}"):
            continue
        opening = np.vstack([top, low[::-1]])
        ctx.set_source_rgb(*paper)
        add_curve(ctx, opening, True)
        ctx.fill()
        ctx.set_source_rgb(*ink)
        # iris, tucked under the lid
        c = p[eye["iris"][0]]
        r = np.linalg.norm(p[eye["iris"][1:]] - c, axis=1).mean() * 1.12
        ctx.save()
        add_curve(ctx, opening, True)
        ctx.clip()
        ctx.arc(*c, r, 0, 2 * math.pi)
        ctx.fill()
        ctx.restore()
        gap = np.linalg.norm(top[16] - low[16])
        if gap > r * 0.7:
            ctx.set_source_rgb(*paper)
            ctx.arc(*(c + up * r * 0.28 + np.array([r * 0.3, 0])), r * 0.2, 0, 2 * math.pi)
            ctx.fill()
            ctx.set_source_rgb(*ink)
        # upper lash line: heavy at the outer corner, flicking outward
        out = top[0] - top[-1]
        out /= np.linalg.norm(out)
        flick = top[0] + out * size * 0.10 + up * size * 0.02
        t = np.linspace(0, 1, 34)
        weight = lw * (1.9 - 0.9 * t) * np.clip(size / (fw * 0.2), 0.6, 1.1)
        pen(ctx, curve(np.vstack([flick, top[::4], top[-1]]) + up * lw * 0.35, 34), weight, 0.25, 0.4, 0.18)
        # lid crease, only where the lid is actually visible
        crease = p[eye["crease"]]
        if np.linalg.norm(crease[3] - top[16]) > lw * 1.6:
            pen(ctx, curve(crease[1:6]), lw * 0.6, 0.2, 0.2, 0.4)
        if look.lashes:
            for f in (0.24, 0.36, 0.48):
                q = low[int(f * 31)] - up * lw * 1.15
                pen(ctx, curve([q, q - up * lw * 0.7 + out * lw * 0.25], 6), lw * 0.62, 0.8, 0.6)

    if face.profile:  # the photo's own lines draw the rest
        return boxes
    ctx.save()  # near the far cheek, features stop where the face does
    if abs(turn) > 0.2 and skin:
        for c in skin:
            add_curve(ctx, c, True)
        ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        ctx.clip()
    if show("nose"):
        _nose(ctx, p, turn, lw, up)
    if show("mouth"):
        _mouth(ctx, p, fw, lw, up, ink, paper)
    ctx.restore()
    return boxes


def _lips(ctx, p, fw, lw, up, ink, paper):
    """A mouth in a beard: light lips with a parting line."""
    ring = curve(np.vstack([p[LIPS], p[LIPS[:1]]]), 60)
    ctx.set_source_rgb(*paper)
    add_curve(ctx, ring[:-1], True)
    ctx.fill()
    ctx.set_source_rgb(*ink)
    top, low = curve(p[LIP_IN_TOP], 36), curve(p[LIP_IN_LOW], 36)
    if np.linalg.norm(top[18] - low[18]) > fw * 0.022:
        pen(ctx, top, lw * 0.8, 0.4, 0.4, 0.15)
        pen(ctx, low, lw * 0.6, 0.3, 0.3)
    else:
        pen(ctx, (top + low) / 2, lw * 0.9, 0.4, 0.4, 0.15)


def _nose(ctx, p, turn, lw, up):
    """One tick on the bridge and the nostrils."""
    far_left = turn <= 0
    bridge = [193, 122, 196] if far_left else [417, 351, 419]
    pen(ctx, curve(p[bridge]), lw * 0.62, 0.2, 0.3, 0.5)
    for ala, inner, show in ((98, 97, turn > -0.28), (327, 326, turn < 0.28)):
        if show:
            a, b = p[ala], p[inner]
            pen(ctx, curve([a * 0.62 + b * 0.38 + up * lw * 0.15, a * 0.3 + b * 0.7 + up * lw * 0.45, b], 12),
                lw * 0.85, 0.4, 0.4)
    if abs(turn) > 0.2:  # turned heads show the wing of the near nostril
        wing = [327, 358, 279] if far_left else [98, 129, 49]
        pen(ctx, curve(p[wing]), lw * 0.6, 0.3, 0.15, 0.5)


def _mouth(ctx, p, fw, lw, up, ink, paper):
    """The parting line, then a short shadow below the lower lip."""
    top = curve(p[[61] + LIP_IN_TOP[1:-1] + [291]], 36)
    low = curve(p[[61] + LIP_IN_LOW[1:-1] + [291]], 36)
    is_open = np.linalg.norm(top[18] - low[18]) > fw * 0.022
    if is_open:
        ctx.set_source_rgb(*paper)
        add_curve(ctx, np.vstack([top, low[::-1]]), True)
        ctx.fill()
        ctx.set_source_rgb(*ink)
        pen(ctx, low, lw * 0.7, 0.3, 0.3)
        pen(ctx, top, lw, 0.6, 0.6, 0.15)
    else:
        pen(ctx, (top + low) / 2, lw, 0.55, 0.55, 0.15)
    if is_open:  # a hint, or it reads as a second, huge lip
        pen(ctx, curve(p[[84, 17, 314]] - up * lw * 0.2, 14), lw * 0.65, 0.15, 0.15, 0.5)
    else:
        pen(ctx, curve(p[[181, 84, 17, 314, 405]] - up * lw * 0.2), lw * 0.85, 0.25, 0.25, 0.4)
    pen(ctx, curve(p[[37, 0, 267]] + up * lw * 0.3, 14), lw * 0.6, 0.2, 0.2, 0.5)


# -- picture ---------------------------------------------------------------

def draw(ctx: cairo.Context, scene: Scene, look: Look):
    """Paint the picture in working-pixel coordinates (background already filled)."""
    a, s = scene.a, look.smoothness
    w, h = scene.size
    u = a.unit
    lw = u * 0.026 * look.line
    ink, paper, accent = rgb(look.ink), rgb(look.paper), rgb(look.accent)
    ctx.save()
    ctx.rectangle(0, 0, w, h)
    ctx.clip()
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)

    def shape(curves, fill, stroke=ink, width=lw):
        for c in curves:
            add_curve(ctx, c, True)
        ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        if fill is not None:
            ctx.set_source_rgb(*fill)
            ctx.fill_preserve()
        if stroke is not None:
            ctx.set_source_rgb(*stroke)
            ctx.set_line_width(width)
            ctx.stroke()
        ctx.new_path()

    edits = scene.edits
    scene.drawn, scene.features = [], {}

    def line(pts, *how):
        if not scene._listed("removed", pts):
            scene.drawn.append(pts)
            pen(ctx, pts, *how)

    lines = scene.lines(s)
    # detail 0 -> only the surest, longest lines; 1 -> everything found
    def wanted(entry, bias=0.0):
        strength, length, _ = entry
        return strength * 0.75 + min(length / (u * 0.9), 1) * 0.45 > 0.95 - look.detail * 0.75 + bias

    if look.scene == "tones":
        mid, dark = scene.tones()
        shape([np.float32([[-9, -9], [w + 9, -9], [w + 9, h + 9], [-9, h + 9]])], rgb(mix(look.background, look.paper, 0.72)), None)
        shape(mid, rgb(look.background), None)
        shape(dark, rgb(mix(look.background, look.ink, 0.55)), None)
    if look.scene != "flat":
        ctx.set_source_rgb(*ink)
        for e in lines[BG]:
            if wanted(e, 0.06):
                line(e[2], lw * 0.62, 0.25, 0.25, 0.2)

    # Everything that ends up ink is one shape, so no slivers show between parts.
    styles = {BOTTOM: look.bottom, TOP: look.top}
    solid = [label for label, style in styles.items() if style in ("ink", "pattern")]
    if look.hair == "solid":
        solid.append(HAIR)
    shape(scene.region((SKIN, HAIR, TOP, BOTTOM), s), paper, ink, lw * 1.15)
    shape(scene.region((SKIN,), s), paper)
    for label, style in styles.items():
        if label not in solid:
            shape(scene.region((label,), s), accent if style == "accent" else paper)
            ctx.set_source_rgb(*ink)
            for e in lines[label]:
                if wanted(e):
                    line(e[2], lw * 0.7, 0.25, 0.25, 0.25)

    ctx.set_source_rgb(*ink)
    for e in lines[SKIN]:
        if wanted(e, -0.15):
            line(e[2], lw * 0.8, 0.3, 0.3, 0.2)
    for pts in lines["jaw"]:
        line(pts, lw, 0.2, 0.2, 0.2)

    for i, face in enumerate(a.faces):
        ctx.save()
        if a.hands.any():  # a hand in front of the face hides what is behind it
            def make():
                return outlines(a.hands.astype(np.float32), 1.5, 0, 1.0, 100)
            ctx.rectangle(0, 0, w, h)
            for c in scene._cached(("hands",), make):
                add_curve(ctx, c, True)
            ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
            ctx.clip()
        tweaks = {k.split(":")[1]: t for k, t in edits.face.items() if k.startswith(f"{i}:")}
        for name, box in draw_face(ctx, face, look, scene.brows(face, s), tweaks,
                                   scene.region((SKIN,), s)).items():
            scene.features[f"{i}:{name}"] = box
        ctx.restore()

    if look.hair == "strands":
        shape(scene.region((HAIR,), s), paper)
        ctx.set_source_rgb(*ink)
        strands = sorted(a.strands, key=lambda t: -t.length * t.strength)
        for t in strands[:int(len(strands) * (0.15 + 0.85 * look.shine))]:
            line(t.points, lw * 0.6, 0.15, 0.15, 0.45)
    if solid:
        shape(scene.region(tuple(solid), s), ink)
    for i, face in enumerate(a.faces):
        tweaks = {k.split(":")[1]: t for k, t in edits.face.items() if k.startswith(f"{i}:")}
        if scene.bearded(face, s) and not tweaks.get("mouth", Tweak()).hidden:
            up = face.points[10] - face.points[152]
            fw = face.width
            _lips(ctx, adjust(face, tweaks), fw, fw * 0.026 * look.line, up / np.linalg.norm(up), ink, paper)
    for label, style in styles.items():
        if style == "pattern":
            shape(scene.pattern(label, s, look.detail), paper, None)
    if look.hair == "solid":
        ctx.set_source_rgb(*paper)
        for pts in scene.shines()[:round(look.shine * 24)]:
            line(pts, lw * 0.75, 0.1, 0.1, 0.5)

    # Lines brought back by hand, in whichever color shows up underneath.
    lab = scene.labels(s)[PAD:-PAD, PAD:-PAD]
    for pts in edits.added:
        q = (pts / 2).astype(int)
        under = lab[np.clip(q[:, 1], 0, lab.shape[0] - 1), np.clip(q[:, 0], 0, lab.shape[1] - 1)]
        ctx.set_source_rgb(*(paper if np.isin(under, solid).mean() > 0.5 else ink))
        line(pts, lw * 0.75, 0.2, 0.2, 0.25)
    shown = {id(pts) for pts in scene.drawn}
    found = [e[2] for label in range(N_LABELS) for e in lines[label] if e[1] > u * 0.1]
    found += lines["jaw"] + lines["inner"]
    scene.unused = [pts for pts in found if id(pts) not in shown and not scene._listed("added", pts)]
    ctx.restore()

    for color, width, pts in edits.marks:
        ctx.set_source_rgb(*(ink if color == "ink" else paper))
        pen(ctx, pts, width, 0.5, 0.5, 0.15)


def render(scene: Scene, look: Look, width: int, height: int, view=None, edits=None) -> cairo.ImageSurface:
    """view = (scale, dx, dy) from working pixels to output pixels; default fits the photo."""
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, width, height)
    ctx = cairo.Context(surface)
    paint(ctx, scene, look, width, height, view, edits)
    surface.flush()
    return surface


def paint(ctx, scene, look, width, height, view=None, edits: Edits | None = None):
    ctx.set_source_rgb(*rgb(look.background))
    ctx.rectangle(0, 0, width, height)
    ctx.fill()
    scale, dx, dy = view or (width / scene.size[0], 0, 0)
    ctx.translate(dx, dy)
    ctx.scale(scale, scale)
    with scene.lock:
        if edits is not None:
            scene.use(edits)
        draw(ctx, scene, look)
