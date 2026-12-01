"""Blend modes: the maths, and that they reach the composite.

Photoshop and Cubism honour blend modes, so a preview that ignores them shows
different art from the file being edited. These tests pin the W3C formulas
against values that can be checked by hand.
"""

from __future__ import annotations

import numpy as np
import pytest

from imagehandler.core.blend import ALL_MODES, blend, normalise_mode
from imagehandler.core.layers import Layer, LayerStack


def px(r, g, b):
    return np.array([[[r, g, b]]], np.float32)


def out(mode, backdrop, source):
    return blend(px(*backdrop), px(*source), mode).ravel()


# --- the formulas -----------------------------------------------------------


def test_normal_returns_the_source():
    assert list(out("normal", (200, 50, 10), (1, 2, 3))) == [1, 2, 3]


def test_multiply_darkens_towards_black():
    # White is neutral for multiply; black swallows everything.
    assert out("multiply", (255, 128, 0), (128, 255, 128)).tolist() == pytest.approx([128, 128, 0])
    assert out("multiply", (255, 255, 255), (77, 77, 77)).tolist() == pytest.approx([77, 77, 77])
    assert out("multiply", (0, 0, 0), (255, 255, 255)).tolist() == pytest.approx([0, 0, 0])


def test_screen_lightens_towards_white():
    # Black is neutral for screen; white saturates.
    assert out("screen", (0, 0, 0), (255, 128, 64)).tolist() == pytest.approx([255, 128, 64])
    assert out("screen", (255, 255, 255), (0, 0, 0)).tolist() == pytest.approx([255, 255, 255])


def test_darken_and_lighten_are_per_channel():
    assert out("darken", (200, 50, 10), (100, 100, 100)).tolist() == [100, 50, 10]
    assert out("lighten", (200, 50, 10), (100, 100, 100)).tolist() == [200, 100, 100]


def test_difference_is_absolute():
    assert out("difference", (200, 50, 10), (100, 100, 100)).tolist() == [100, 50, 90]


def test_overlay_is_hard_light_with_arguments_swapped():
    backdrop, source = (90, 200, 30), (180, 60, 240)
    assert out("overlay", backdrop, source).tolist() == pytest.approx(
        out("hard_light", source, backdrop).tolist(), abs=1e-4
    )


def test_hard_light_picks_darken_or_lighten_around_midpoint():
    # Source below 50% darkens the backdrop, above 50% lightens it.
    dark = out("hard_light", (200, 200, 200), (0, 0, 0))
    light = out("hard_light", (55, 55, 55), (255, 255, 255))
    assert dark.tolist() == pytest.approx([0, 0, 0])
    assert light.tolist() == pytest.approx([255, 255, 255])


def test_colour_dodge_and_burn_extremes():
    assert out("color_dodge", (100, 100, 100), (0, 0, 0)).tolist() == pytest.approx([100, 100, 100])
    assert out("color_dodge", (100, 100, 100), (255, 255, 255)).tolist() == pytest.approx([255, 255, 255])
    assert out("color_burn", (100, 100, 100), (255, 255, 255)).tolist() == pytest.approx([100, 100, 100])
    assert out("color_burn", (100, 100, 100), (0, 0, 0)).tolist() == pytest.approx([0, 0, 0])


def test_every_mode_returns_finite_values_in_range():
    rng = np.random.default_rng(0)
    backdrop = rng.uniform(0, 255, (8, 8, 3)).astype(np.float32)
    source = rng.uniform(0, 255, (8, 8, 3)).astype(np.float32)
    for mode in ALL_MODES:
        result = blend(backdrop, source, mode)
        assert result.shape == backdrop.shape, mode
        assert np.isfinite(result).all(), mode
        if mode not in ("color", "hue", "saturation", "luminosity"):
            # Separable modes stay in gamut by construction.
            assert result.min() >= -0.01 and result.max() <= 255.01, mode


def test_mode_names_are_normalised():
    assert normalise_mode("MULTIPLY") == "multiply"
    assert normalise_mode("hard light") == "hard_light"
    assert normalise_mode("colr") == "color"
    assert normalise_mode("dissolve") == "normal"  # unknown falls back
    assert normalise_mode("") == "normal"


def test_luminosity_keeps_the_backdrop_colour_and_source_brightness():
    # Fully saturated backdrop, grey source: the result keeps the hue and takes
    # the source's luminance, so it must end up a tinted grey, not grey.
    result = out("luminosity", (255, 0, 0), (128, 128, 128))
    assert result.max() - result.min() > 20  # still coloured
    luminance = 0.3 * result[0] + 0.59 * result[1] + 0.11 * result[2]
    assert luminance == pytest.approx(128, abs=4)


# --- integration with the composite ----------------------------------------


def _solid(name, rgb, alpha=255, blend="normal"):
    rgba = np.zeros((8, 8, 4), np.uint8)
    rgba[:] = (*rgb, alpha)
    return Layer.from_rgba(name, rgba, blend=blend)


def test_composite_applies_multiply():
    bottom = _solid("bottom", (200, 100, 50))
    top = _solid("top", (128, 255, 128), blend="multiply")
    result = LayerStack([bottom, top], (8, 8)).composite()
    # 200*128/255, 100*255/255, 50*128/255
    assert result[4, 4, :3].tolist() == pytest.approx([100, 100, 25], abs=1)


def test_composite_applies_screen():
    bottom = _solid("bottom", (100, 100, 100))
    top = _solid("top", (100, 100, 100), blend="screen")
    result = LayerStack([bottom, top], (8, 8)).composite()
    # 255 - (255-100)^2/255 = 160.8
    assert result[4, 4, :3].tolist() == pytest.approx([161, 161, 161], abs=1)


def test_a_multiply_layer_over_nothing_behaves_like_normal():
    """With an empty backdrop the blend has nothing to darken, so it shows as-is."""
    top = _solid("top", (90, 120, 200), blend="multiply")
    result = LayerStack([top], (8, 8)).composite()
    assert result[4, 4, :3].tolist() == pytest.approx([90, 120, 200], abs=1)


def test_opacity_scales_a_blended_layer():
    bottom = _solid("bottom", (200, 100, 50))
    half = _solid("top", (128, 255, 128), blend="multiply")
    half.opacity = 0.5
    result = LayerStack([bottom, half], (8, 8)).composite()
    # Halfway between the backdrop and the fully multiplied result.
    assert result[4, 4, 0] == pytest.approx(150, abs=3)


def test_composite_is_unchanged_for_normal_layers():
    """The blend rework must not disturb the ordinary path."""
    bottom = _solid("bottom", (10, 20, 30))
    top = Layer.from_rgba("top", np.zeros((8, 8, 4), np.uint8))
    # Note: ``img`` is BGRA, so this paints RGB (60, 50, 40).
    top.img[2:6, 2:6] = (40, 50, 60, 255)
    top.refresh_bbox()
    result = LayerStack([bottom, top], (8, 8)).composite()
    assert result[0, 0, :3].tolist() == [10, 20, 30]
    assert result[4, 4, :3].tolist() == [60, 50, 40]
