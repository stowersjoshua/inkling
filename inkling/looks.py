"""Ready-made looks."""

from .art import Look

_BOLD = dict(hair="solid", top="ink", bottom="ink", scene="flat")

LOOKS: list[tuple[str, dict]] = [
    ("Sky", dict(_BOLD, ink="#1b1a1c", paper="#ffffff", background="#00a3e4")),
    ("Olive", dict(_BOLD, ink="#231815", paper="#ffffff", background="#9c9a00")),
    ("Sand", dict(_BOLD, ink="#1f1b1f", paper="#ffffff", background="#cdb59b")),
    ("Coral", dict(_BOLD, ink="#1b1a1c", paper="#ffffff", background="#f2938c")),
    ("Teal", dict(_BOLD, ink="#1b1a1c", paper="#ffffff", background="#1fa99c")),
    ("Dusk", dict(_BOLD, ink="#7f6b69", paper="#d3ccb4", background="#17161b")),
    ("Line", dict(ink="#14233f", paper="#f5f5f2", background="#2a4a78", hair="strands",
                  top="paper", bottom="paper", scene="flat")),
    ("City", dict(ink="#0f1f5c", paper="#ffffff", background="#7f9fd0", hair="solid",
                  top="auto", bottom="auto", scene="tones")),
    ("Paper", dict(ink="#1b1a1c", paper="#ffffff", background="#f4efe6", hair="solid",
                   top="auto", bottom="auto", scene="lines")),
]

BACKGROUNDS = [("Sky", "#00a3e4"), ("Teal", "#1fa99c"), ("Olive", "#9c9a00"), ("Yellow", "#f5c518"), ("Coral", "#f2938c"),
               ("Lilac", "#b79bd8"), ("Sand", "#cdb59b"), ("Navy", "#2a4a78"), ("Paper", "#f4efe6")]


def apply(look: Look, values: dict, suggested_top: str, suggested_bottom: str) -> Look:
    v = dict(values)
    if v.get("top") == "auto": v["top"] = suggested_top
    if v.get("bottom") == "auto": v["bottom"] = suggested_bottom
    return look.with_(**v)
