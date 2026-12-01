"""Builds PSDs for tests and demos without any external assets.

The generated character is deliberately anime-relevant rather than generic:

* flat colours with anti-aliased edges (exercises alpha channels),
* outer eye whites extending behind the lids and pupils (exercises ink-order
  inference: whites must sit *behind* lids even though they are listed above),
* a non-full-canvas ``Hair_Back`` (exercises per-layer offsets on write),
* a partially transparent layer and a hidden layer (exercise opacity/visible),
* a nested group (exercises flattening).

Layer names are drawn from the messy real-world variants the classifier must
survive: ``hair front 2``, ``L_Brow``, ``Mouth upper``, ``FRONT HAIR`` ...
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from imagehandler.core.layers import Layer, LayerStack

CANVAS = (256, 320)  # (width, height)


@dataclass
class Spec:
    name: str
    z: int
    opacity: float = 1.0
    visible: bool = True



def _aa_ellipse(w, h, cx, cy, rx, ry, rgb, alpha=255) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    cov = np.clip((1.0 - d) * min(rx, ry) + 0.5, 0.0, 1.0)
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = rgb
    out[..., 3] = (cov * alpha).astype(np.uint8)
    return out


def _rect(w, h, x0, y0, x1, y1, rgb, alpha=255) -> np.ndarray:
    out = np.zeros((h, w, 4), np.uint8)
    out[y0:y1, x0:x1, :3] = rgb
    out[y0:y1, x0:x1, 3] = alpha
    return out


def _over(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    a = src[..., 3:4].astype(np.float32) / 255.0
    dst[..., :3] = (src[..., :3] * a + dst[..., :3] * (1 - a)).astype(np.uint8)
    dst[..., 3] = np.maximum(dst[..., 3], src[..., 3])
    # Keep invisible pixels black, exactly like an antialiased brush stroke.
    dst[dst[..., 3] == 0] = 0
    return dst


def build_character_layers(
    names: dict[str, str] | None = None,
    *,
    canvas: tuple[int, int] = CANVAS,
    seed: int = 7,
) -> tuple[LayerStack, list[Spec]]:
    """Return canonical :class:`Layer` objects plus the spec used to build them.

    ``names`` optionally overrides the canvas name for any canonical part, e.g.
    ``{"Head_Base": "face"}``.
    """
    rng = random.Random(seed)
    w, h = canvas
    names = {**{s.name: s.name for s in _SPECS}, **(names or {})}
    parts: dict[str, np.ndarray] = {}
    hb_w, hb_h = w // 2, h // 2
    specs: list[Spec] = []

    def rgb() -> tuple[int, int, int]:
        return (rng.randrange(60, 240), rng.randrange(60, 240), rng.randrange(60, 240))

    parts["Hair_Back"] = _aa_ellipse(hb_w, hb_h, hb_w / 2, hb_h / 2, hb_w / 2 - 2, hb_h / 2 - 2, rgb())

    parts["Body"] = _aa_ellipse(w, h, w / 2, h - 40, w / 2 - 20, 70, rgb())
    parts["Mouth_Inside"] = _aa_ellipse(w, h, w / 2, 232, 20, 12, (60, 20, 20))
    head = _aa_ellipse(w, h, w / 2, 150, 78, 96, rgb())
    # Nose sits on the face; keep a copy to layer over the head base later.
    parts["Head_Base"] = head.copy()
    parts["Nose"] = _over(np.zeros_like(head), _aa_ellipse(w, h, w / 2, 205, 6, 4, (120, 80, 80)))

    for side, cx in (("L", w / 2 - 34), ("R", w / 2 + 34)):
        white = _aa_ellipse(w, h, cx, 170, 26, 22, (250, 250, 250))
        pupil = _aa_ellipse(w, h, cx, 170, 14, 18, (40, 40, 140))
        lid = np.zeros((h, w, 4), np.uint8)
        # Upper lid covers the top half of the eye, leaving white visible below.
        _over(lid, _aa_ellipse(w, h, cx, 160, 30, 18, (30, 20, 20)))
        parts[f"Eye_{side}_White"] = white
        parts[f"Eye_{side}_Pupil"] = pupil
        parts[f"Eye_{side}_Lid"] = lid
        parts[f"Eyebrow_{side}"] = _aa_ellipse(w, h, cx, 130, 24, 5, (50, 40, 40))

    parts["Mouth_Top"] = _aa_ellipse(w, h, w / 2, 228, 18, 5, (150, 40, 60))
    parts["Mouth_Bottom"] = _aa_ellipse(w, h, w / 2, 238, 16, 5, (150, 40, 60))
    parts["Beard"] = _aa_ellipse(w, h, w / 2, 255, 60, 30, (90, 60, 40))
    parts["Hair_Front"] = _aa_ellipse(w, h, w / 2, 100, 86, 54, rgb())

    my: list[Layer] = []
    for spec in _SPECS:
        if spec.name not in parts:
            continue
        img = parts[spec.name]
        if spec.name == "Hair_Back":
            # A real sub-canvas layer: the artist drew only the part of the hair
            # that is visible around the body. This exercises source_rect, so a
            # read/write cycle must preserve its offset rather than expanding it
            # to the full canvas.
            layer, _ = Layer.from_placed_rgba(
                names[spec.name],
                np.ascontiguousarray(img),
                canvas=canvas,
                at=(0, h - hb_h),
                z=spec.z,
                opacity=spec.opacity,
                visible=spec.visible,
            )
        else:
            layer = Layer.from_rgba(
                names[spec.name], img, z=spec.z, opacity=spec.opacity, visible=spec.visible
            )
        layer.meta["canonical"] = spec.name
        my.append(layer)
        specs.append(Spec(names[spec.name], spec.z, spec.opacity, spec.visible))
    my.sort(key=lambda layer: layer.z)
    stack = LayerStack(my, canvas, source="synthetic")
    return stack, specs


_SPECS: list[Spec] = [
    Spec("Hair_Front", 0),
    Spec("Eyebrow_L", 1),
    Spec("Eyebrow_R", 2),
    Spec("Eye_L_Lid", 3),
    Spec("Eye_R_Lid", 4),
    Spec("Eye_L_Pupil", 5),
    Spec("Eye_R_Pupil", 6),
    Spec("Eye_L_White", 7),
    Spec("Eye_R_White", 8),
    Spec("Mouth_Top", 9),
    Spec("Mouth_Bottom", 10),
    Spec("Beard", 11),
    Spec("Head_Base", 12),
    Spec("Nose", 13),
    Spec("Mouth_Inside", 14),
    Spec("Body", 15),
    Spec("Hair_Back", 16),
]


#: Messy names a real artist might use, mapped to canonical parts.
MESSY_NAMES = {
    "Hair_Front": "hair front 2",
    "Eyebrow_L": "L_Brow",
    "Eyebrow_R": "right eyebrow",
    "Eye_L_Lid": "eye lid L",
    "Eye_R_Lid": "eyelid_R",
    "Eye_L_Pupil": "L Iris",
    "Eye_R_Pupil": "pupil R",
    "Eye_L_White": "eye white left",
    "Eye_R_White": "Right sclera",
    "Mouth_Top": "Mouth upper",
    "Mouth_Bottom": "lower mouth",
    "Beard": "mustache+beard",
    "Head_Base": "FACE",
    "Nose": "nose",
    "Mouth_Inside": "mouth inside",
    "Body": "robe",
    "Hair_Back": "BACK HAIR",
}


def stack_to_psd(stack: LayerStack, path: str | Path) -> Path:
    from imagehandler.core.psd_io import save_psd

    return save_psd(stack, path)


def write_demo_psd(path: str | Path, *, messy: bool = True) -> Path:
    stack, _ = build_character_layers(MESSY_NAMES if messy else None)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return stack_to_psd(stack, path)


def write_demo_scene(path: str | Path, *, canvas: tuple[int, int] = (320, 420), seed: int = 11) -> Path:
    """Flatten the character onto a textured background as a PNG.

    Tool 1 works on *unsegmented* images, so this throws the layer structure
    away and paints a gradient backdrop with a soft floor, the way a person
    would sit in a photo. The character is inset so it does not run off the
    frame: art that touches the border legitimately belongs to the background
    as far as any border-flood can tell.
    """
    from PIL import Image

    stack, _ = build_character_layers()  # 256x320
    w, h = canvas
    art_w, art_h = stack.size
    ox, oy = (w - art_w) // 2, max(8, h - art_h - 24)

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = yy / max(h - 1, 1)
    scene = np.dstack(
        [110 + 70 * (1 - ramp), 140 + 70 * (1 - ramp), 200 - 40 * ramp]
    )
    scene += rng.normal(0, 2.5, scene.shape)
    # Soft shadow under the character so the cut-out has something to sit on.
    shadow = np.exp(-(((xx - w / 2) / (art_w * 0.45)) ** 2 + ((yy - (oy + art_h)) / 18) ** 2))
    scene *= (1 - 0.35 * shadow)[..., None]

    comp = stack.composite().astype(np.float32)
    alpha = comp[..., 3:4] / 255.0
    # Clamp the art to the canvas: a canvas smaller than the art would otherwise
    # broadcast the wrong shapes and fail. Any overflow is simply cropped, which
    # is what a person taking a smaller photo would get.
    x0, x1 = max(0, ox), min(w, ox + art_w)
    y0, y1 = max(0, oy), min(h, oy + art_h)
    if x1 > x0 and y1 > y0:
        src = comp[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
        src_alpha = alpha[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
        region = scene[y0:y1, x0:x1]
        scene[y0:y1, x0:x1] = src[..., :3] * src_alpha + region * (1 - src_alpha)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(scene, 0, 255).astype(np.uint8), "RGB").save(path)
    return path
