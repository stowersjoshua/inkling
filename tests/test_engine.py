"""Checks for the drawing engine. They need no models and no display."""

import dataclasses

import cv2
import numpy as np
import pytest
from PIL import Image

from inkling import brushes, project
from inkling.art import NO_PAINT, Look, Scene, Tweak, render
from inkling.export import export
from inkling.framing import View, clamp, suggest
from inkling.strokes import Stroke
from inkling.vision import BG, HAIR, N_LABELS, SKIN, TOP, Analysis, load_photo

W, H = 400, 500


@pytest.fixture
def scene():
    """A simple figure: hair, a face-colored oval and a shirt."""
    labels = np.full((H, W), BG, np.uint8)
    cv2.ellipse(labels, (200, 180), (90, 110), 0, 0, 360, HAIR, -1)
    cv2.ellipse(labels, (200, 200), (60, 75), 0, 0, 360, SKIN, -1)
    cv2.rectangle(labels, (110, 290), (290, H), TOP, -1)
    rgb = np.array([[90, 160, 200], [230, 190, 160], [40, 30, 30], [200, 40, 50], [0, 0, 0]], np.uint8)[labels]
    line = Stroke(np.stack([np.linspace(20, 90, 40), np.full(40, 60.0)], 1).astype(np.float32), 1.0, 70.0)
    return Scene(Analysis(rgb, np.eye(N_LABELS, dtype=np.float32)[labels], [], [line], [], np.zeros((H, W), bool)))


def pixels(scene, look=Look(), edits=None):
    s = render(scene, look, W, H, edits=edits)
    return np.frombuffer(bytes(s.get_data()), np.uint8).reshape(H, W, 4)[..., 2::-1].astype(int)


def test_draws_flat_shapes(scene):
    px = pixels(scene, Look(background="#00a3e4", ink="#101010", paper="#ffffff", shine=0))
    assert tuple(px[480, 20]) == (0, 163, 228)
    assert tuple(px[200, 200]) == (255, 255, 255)
    assert tuple(px[90, 200]) == (16, 16, 16)


def test_area_brush_and_restore(scene):
    mask = brushes.trail((H, W), np.array([[350.0, 400.0], [360.0, 410.0]]), 40)
    blank = scene.edits
    painted = brushes.paint(blank, mask, HAIR)
    assert pixels(scene, edits=painted)[405, 355].sum() < 150
    assert (brushes.restore(painted, mask, {}).paint == NO_PAINT).all()
    assert brushes.restore(blank, mask, {}) is blank


def test_restore_cuts_pen_strokes(scene):
    pts = np.stack([np.linspace(50, 350, 60), np.full(60, 450.0)], 1)
    edits = dataclasses.replace(scene.edits, marks=(("ink", 5.0, pts),))
    mask = brushes.trail((H, W), np.array([[200.0, 450.0], [201.0, 450.0]]), 40)
    assert len(brushes.restore(edits, mask, {}).marks) == 2


def test_snapped_stroke_stays_inside_the_stroke(scene):
    pts = np.array([[100.0, 150.0], [130.0, 220.0]])
    snapped, plain = brushes.snap(scene.a.rgb, pts, 60), brushes.trail((H, W), pts, 60)
    assert snapped.any() and not (snapped & ~plain & 1).any()


def test_lines_can_be_removed_and_brought_back(scene):
    look = Look(scene="lines", detail=1.0)
    pixels(scene, look)
    (line,) = scene.drawn
    gone = brushes.remove_lines(scene.edits, [line], 5)
    pixels(scene, look, gone)
    assert not scene.drawn and len(scene.unused) == 1
    back = brushes.add_lines(gone, scene.unused, 5)
    pixels(scene, look, back)
    assert scene.drawn and not scene.unused and not back.removed


def test_project_round_trip(scene, tmp_path):
    mask = brushes.trail((H, W), np.array([[350.0, 400.0], [360.0, 410.0]]), 40)
    edits = dataclasses.replace(brushes.paint(scene.edits, mask, TOP), face={"0:mouth": Tweak(smile=0.5)},
                                marks=(("paper", 4.0, np.array([[10.0, 10], [60, 60], [90, 20], [99, 9]])),))
    look = Look(background="#123456")
    project.save(tmp_path / "a.inkling", scene, edits, look, dict(page="Square"))
    scene2, edits2, look2, info = project.load(tmp_path / "a.inkling")
    assert look2 == look and edits2.face == edits.face and info["page"] == "Square"
    assert (np.abs(pixels(scene, look, edits) - pixels(scene2, look2, edits2)) > 40).mean() < 0.001


@pytest.mark.parametrize("kind", ["png", "jpg", "svg", "pdf"])
def test_export(scene, tmp_path, kind):
    path = tmp_path / f"out.{kind}"
    export(path, scene, scene.edits, Look(), View(200, 250, 400), (800, 1000))
    assert path.stat().st_size > 1000
    if kind in ("png", "jpg"):
        assert Image.open(path).size == (800, 1000)


def test_framing_never_shows_a_cut_off_body(scene):
    view = suggest(scene, 1.0, True)
    assert view.cy + view.span / 2 <= H + 0.5  # the shirt runs off the bottom
    assert clamp(View(0, 0, 9999), scene, 1.0, False).span <= W


def test_photos_load_at_even_sizes():
    assert all(n % 2 == 0 for n in load_photo(Image.new("RGB", (1333, 999))).shape[:2])
