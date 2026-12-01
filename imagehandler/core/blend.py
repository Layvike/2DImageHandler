"""Separable and non-separable blend modes.

Photoshop's blend modes follow the W3C Compositing and Blending spec, and so do
these: ``B(Cb, Cs)`` is the blend function, and the layer is then composited with
``co = as * (1 - ab) * Cs + as * ab * B(Cb, Cs) + (1 - as) * ab * Cb``.

Colours are float32 RGB in ``0..255`` (not normalised, so results can be clipped
like Photoshop does), and ``Cb``/``Cs`` mean backdrop/source.

Only the modes that appear in real PSD exports are implemented; anything unknown
falls back to normal rather than guessing.
"""

from __future__ import annotations

import numpy as np

#: Modes that are just the blend function applied per channel.
SEPARABLE = (
    "normal",
    "multiply",
    "screen",
    "overlay",
    "darken",
    "lighten",
    "color_dodge",
    "color_burn",
    "hard_light",
    "soft_light",
    "difference",
    "exclusion",
    "linear_burn",
    "linear_dodge",
    "vivid_light",
    "linear_light",
    "pin_light",
    "hard_mix",
    "subtract",
    "divide",
)

#: Modes that work on luminance / chrominance and need HSL round-tripping.
NON_SEPARABLE = ("hue", "saturation", "color", "luminosity")

ALL_MODES = SEPARABLE + NON_SEPARABLE

#: PSD writes mode names with spaces or underscores; normalise both.
_ALIASES = {
    "mul": "multiply",
    "scrn": "screen",
    "over": "overlay",
    "hue": "hue",
    "sat": "saturation",
    "colr": "color",
    "lum": "luminosity",
}


def normalise_mode(mode: str) -> str:
    key = (mode or "normal").strip().lower().replace(" ", "_")
    key = _ALIASES.get(key, key)
    return key if key in ALL_MODES else "normal"


def blend(backdrop: np.ndarray, source: np.ndarray, mode: str) -> np.ndarray:
    """The blend function ``B(Cb, Cs)`` for ``mode``; shapes ``(h, w, 3)``."""
    mode = normalise_mode(mode)
    if mode == "normal":
        return source
    if mode == "multiply":
        return backdrop * source / 255.0
    if mode == "screen":
        return 255.0 - (255.0 - backdrop) * (255.0 - source) / 255.0
    if mode == "overlay":
        return _hard_light(source, backdrop)  # overlay is hard-light with args swapped
    if mode == "darken":
        return np.minimum(backdrop, source)
    if mode == "lighten":
        return np.maximum(backdrop, source)
    if mode == "color_dodge":
        return np.clip(_dodge(backdrop, source), 0, 255)
    if mode == "color_burn":
        return np.clip(_burn(backdrop, source), 0, 255)
    if mode == "hard_light":
        return _hard_light(backdrop, source)
    if mode == "soft_light":
        return _soft_light(backdrop, source)
    if mode == "difference":
        return np.abs(backdrop - source)
    if mode == "exclusion":
        return backdrop + source - 2.0 * backdrop * source / 255.0
    if mode == "linear_burn":
        return np.clip(backdrop + source - 255.0, 0, 255)
    if mode == "linear_dodge":
        return np.clip(backdrop + source, 0, 255)
    if mode == "vivid_light":
        return _vivid_light(backdrop, source)
    if mode == "linear_light":
        return np.clip(backdrop + 2.0 * source - 255.0, 0, 255)
    if mode == "pin_light":
        return np.where(source <= 127.5, np.minimum(backdrop, 2.0 * source), np.maximum(backdrop, 2.0 * source - 255.0))
    if mode == "hard_mix":
        return np.where(backdrop + source >= 255.0, 255.0, 0.0)
    if mode == "subtract":
        return np.clip(backdrop - source, 0, 255)
    if mode == "divide":
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(source > 0, backdrop / np.maximum(source, 1e-6) * 255.0, 255.0)
        return np.clip(result, 0, 255)
    if mode in NON_SEPARABLE:
        return _non_separable(backdrop, source, mode)
    return source


def _dodge(backdrop: np.ndarray, source: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(source >= 255.0, 255.0, backdrop / np.maximum(255.0 - source, 1e-6) * 255.0)
    return result


def _burn(backdrop: np.ndarray, source: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(source <= 0.0, 0.0, 255.0 - (255.0 - backdrop) / np.maximum(source, 1e-6) * 255.0)
    return result


def _hard_light(backdrop: np.ndarray, source: np.ndarray) -> np.ndarray:
    return np.where(source <= 127.5, backdrop * source / 127.5, 255.0 - (255.0 - backdrop) * (255.0 - source) / 127.5)


def _soft_light(backdrop: np.ndarray, source: np.ndarray) -> np.ndarray:
    cb = backdrop / 255.0
    cs = source / 255.0
    result = np.where(
        cs <= 0.5,
        cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb),
        cb + (2.0 * cs - 1.0) * (_soft_light_curve(cb) - cb),
    )
    return result * 255.0


def _soft_light_curve(cb: np.ndarray) -> np.ndarray:
    return np.where(cb <= 0.25, ((16.0 * cb - 12.0) * cb + 4.0) * cb, np.sqrt(np.maximum(cb, 0.0)))


def _vivid_light(backdrop: np.ndarray, source: np.ndarray) -> np.ndarray:
    return np.where(
        source <= 127.5,
        np.clip(_burn(backdrop, np.clip(2.0 * source, 0, 255)), 0, 255),
        np.clip(_dodge(backdrop, np.clip(2.0 * (source - 127.5), 0, 255)), 0, 255),
    )


# --- non-separable modes ----------------------------------------------------


def _non_separable(backdrop: np.ndarray, source: np.ndarray, mode: str) -> np.ndarray:
    """Hue/saturation/color/luminosity via HSL, per the W3C formulas."""
    cb = backdrop / 255.0
    cs = source / 255.0
    if mode == "hue":
        result = _set_lum(_set_sat(cs, _sat(cb)), _lum(cb))
    elif mode == "saturation":
        result = _set_lum(_set_sat(cb, _sat(cs)), _lum(cb))
    elif mode == "color":
        result = _set_lum(cs, _lum(cb))
    else:  # luminosity
        result = _set_lum(cb, _lum(cs))
    return np.clip(result * 255.0, 0, 255)


def _lum(rgb: np.ndarray) -> np.ndarray:
    return 0.3 * rgb[..., 0:1] + 0.59 * rgb[..., 1:2] + 0.11 * rgb[..., 2:3]


def _sat(rgb: np.ndarray) -> np.ndarray:
    return rgb.max(axis=-1, keepdims=True) - rgb.min(axis=-1, keepdims=True)


def _clip_colour(rgb: np.ndarray) -> np.ndarray:
    lum = _lum(rgb)
    minimum = rgb.min(axis=-1, keepdims=True)
    maximum = rgb.max(axis=-1, keepdims=True)
    safe_min = np.where(minimum > 1.0, minimum, 1.0)
    safe_max = np.where(maximum > 0.0, maximum, 1.0)
    return np.where(minimum < 0.0, lum + (rgb - lum) * lum / safe_min, np.where(maximum > 1.0, lum + (rgb - lum) * (1.0 - lum) / (safe_max - lum), rgb))


def _set_lum(rgb: np.ndarray, lum: np.ndarray) -> np.ndarray:
    delta = lum - _lum(rgb)
    return _clip_colour(rgb + delta)


def _set_sat(rgb: np.ndarray, sat: np.ndarray) -> np.ndarray:
    out = np.array(rgb, copy=True)
    minimum = rgb.min(axis=-1, keepdims=True)
    maximum = rgb.max(axis=-1, keepdims=True)
    range_ = maximum - minimum
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(range_ > 0, sat / np.maximum(range_, 1e-6), 0.0)
    # Sort-independent form: pixels at the minimum move to 0, at the maximum to
    # `sat`, everything between is scaled linearly.
    return (rgb - minimum) * scale
