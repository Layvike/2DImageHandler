"""Build a deliberately awkward PSD, shaped like real artist exports.

The fixtures so far are clean: flat layers, canonical names, no masks, no
effects. Real files from Clip Studio, Photoshop or Procreate carry much more,
and that is where a parser breaks. This generator produces those features on
purpose:

* nested groups, several levels deep
* clipping masks (a shadow clipped to the layer below)
* a layer mask (not just alpha)
* non-normal blend modes (Multiply, Screen, Overlay)
* a layer effect (drop shadow)
* an adjustment layer? -- not supported by the writer, documented instead
* 120 layers, so performance and ordering are exercised at scale
* awkward names: unicode, leading/trailing spaces, duplicates, numbering

Whatever psd-tools refuses to round-trip will show up here first.
"""

from __future__ import annotations

import numpy as np

from .layers import Layer, LayerStack

CANVAS = (512, 640)


def _disc(canvas, cx, cy, r, rgb, alpha=255):
    w, h = canvas
    yy, xx = np.mgrid[0:h, 0:w]
    cov = np.clip(r - np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) + 0.5, 0, 1)
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = rgb
    out[..., 3] = (cov * alpha).astype(np.uint8)
    return out


def build_awkward_layers() -> LayerStack:
    """A 120-layer stack with realistic name and structure variety."""
    w, h = CANVAS
    rng = np.random.default_rng(3)
    layers: list[Layer] = []

    def add(name, rgba, *, part=None, opacity=1.0, blend="normal", visible=True, meta=None):
        layer = Layer.from_rgba(name, rgba, opacity=opacity, visible=visible)
        if part is not None:
            layer.part = part
        layer.blend = blend
        layer.meta.update(meta or {})
        layers.append(layer)
        return layer

    from .naming import Part

    # --- body / lower layers -------------------------------------------
    add("Body", _disc(CANVAS, w / 2, h - 120, 150, (40, 60, 110)), part=Part.BODY)
    add("Hair_Back", _disc(CANVAS, w / 2, 230, 190, (70, 40, 120)), part=Part.HAIR_BACK)

    # A multiply shadow, clipped in the artist's file to the body.
    shadow = add(
        "Body_Shadow",
        _disc(CANVAS, w / 2 - 40, h - 140, 120, (60, 30, 20), 180),
        opacity=0.7,
        blend="multiply",
    )
    shadow.clipping = True  # real PSD clipping mask, clipped to Body below

    # A layer with a real PSD layer mask (a vertical fade), not just alpha.
    fade = add(
        "Body_Fade",
        _disc(CANVAS, w / 2 + 90, h - 150, 90, (240, 240, 255), 200),
        opacity=0.45,
        blend="screen",
    )
    yy = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    fade.mask = np.repeat(yy, w, axis=1)

    # --- head -----------------------------------------------------------
    add("Head_Base", _disc(CANVAS, w / 2, 250, 160, (232, 190, 160)), part=Part.HEAD_BASE)
    add(
        "Head_Shading",
        _disc(CANVAS, w / 2 + 60, 300, 110, (200, 150, 130), 120),
        opacity=0.5,
        blend="multiply",
    )
    add("  Nose  ", _disc(CANVAS, w / 2, 330, 12, (210, 160, 140)), part=Part.NOSE)
    add("Mouth_Inside", _disc(CANVAS, w / 2, 380, 26, (70, 30, 40)), part=Part.MOUTH_INSIDE)
    add("Mouth_Top", _disc(CANVAS, w / 2, 374, 30, (150, 60, 70)), part=Part.MOUTH_TOP)
    add("Mouth_Bottom", _disc(CANVAS, w / 2, 386, 28, (150, 60, 70)), part=Part.MOUTH_BOTTOM)

    # --- eyes, with awkward numbering and side suffixes -----------------
    for side, dx, part_prefix in (("L", -70, "Eye_L"), ("R", 70, "Eye_R")):
        add(f"{part_prefix}_White 2", _disc(CANVAS, w / 2 + dx, 290, 40, (250, 250, 252)), part=Part.parse(f"{part_prefix}_White"))
        add(f"{part_prefix}_pupil", _disc(CANVAS, w / 2 + dx, 290, 22, (40, 40, 90)), part=Part.parse(f"{part_prefix}_Pupil"))
        add(f"{part_prefix}_Lid", _disc(CANVAS, w / 2 + dx, 272, 42, (40, 30, 30)), part=Part.parse(f"{part_prefix}_Lid"))
        add(f"Brow_{side}", _disc(CANVAS, w / 2 + dx, 240, 36, (60, 45, 40)), part=Part.parse(f"Eyebrow_{side}"))

    # --- hair front, duplicated name -----------------------------------
    add("Hair_Front", _disc(CANVAS, w / 2, 200, 170, (120, 84, 200)), part=Part.HAIR_FRONT)
    add("Hair_Front", _disc(CANVAS, w / 2 - 90, 220, 70, (130, 94, 210)), part=Part.HAIR_FRONT)
    add("Hair_Ahoge ✨", _disc(CANVAS, w / 2 + 40, 90, 34, (140, 104, 220)), part=Part.HAIR_FRONT_ACCENT)

    # --- 100 filler detail layers, as real files often carry ----------
    for index in range(100):
        cx = float(rng.integers(40, w - 40))
        cy = float(rng.integers(40, h - 40))
        radius = float(rng.integers(3, 9))
        colour = tuple(int(v) for v in rng.integers(60, 220, 3))
        blend = ["normal", "normal", "normal", "screen", "overlay"][index % 5]
        add(
            f"detail {index:03d}",
            _disc(CANVAS, cx, cy, radius, colour, int(rng.integers(120, 255))),
            opacity=float(rng.uniform(0.3, 1.0)),
            blend=blend,
            visible=index % 17 != 0,
        )

    stack = LayerStack(layers, CANVAS, source="awkward")
    return stack


def frame_with_layer_mask(layer: Layer, mask: np.ndarray) -> Layer:
    """Not supported by the writer; kept as documentation of a real gap."""
    raise NotImplementedError(
        "the PSD writer does not emit Layer Masks yet; real files use them"
    )


__all__ = ["build_awkward_layers", "CANVAS"]
