"""Layer masks and clipping masks: written, read, and not applied twice.

Both are features real artist PSDs use constantly for shadows and highlights.
Two failure modes matter:

* losing them on export (silently changes the art in Photoshop and Cubism);
* applying them more than once (a mask folded into alpha and then written back
  darkens the layer on every save).
"""

from __future__ import annotations

import numpy as np
import pytest
from psd_tools import PSDImage

from imagehandler.core.layers import Layer, LayerStack
from imagehandler.core.mesh import grid_mesh
from imagehandler.core.psd_io import load_psd, save_psd
from imagehandler.core.software_render import LayerTexture, Renderer


def _square(name="Base", rect=(20, 20, 60, 60), alpha=255):
    x, y, w, h = rect
    rgba = np.zeros((100, 100, 4), np.uint8)
    rgba[y : y + h, x : x + w] = (200, 60, 60, alpha)
    return Layer.from_rgba(name, rgba)


def _gradient():
    return np.tile(np.linspace(0, 255, 100, dtype=np.uint8), (100, 1))


# --- clipping ---------------------------------------------------------------


def test_clipping_flag_round_trips(tmp_path):
    base = _square("Base")
    shadow = _square("Shadow", alpha=120)
    shadow.clipping = True
    shadow.blend = "multiply"
    path = save_psd(LayerStack([base, shadow], (100, 100)), tmp_path / "clip.psd")

    psd = PSDImage.open(path)
    flags = {layer.name: bool(layer.clipping) for layer in psd.descendants()}
    assert flags == {"Base": False, "Shadow": True}

    reloaded = load_psd(path)
    assert reloaded.find("Shadow").clipping is True
    assert reloaded.find("Base").clipping is False


def test_a_clipping_layer_is_limited_to_the_layer_below():
    base = _square("Base", rect=(20, 20, 20, 20))
    wide = _square("Shadow", rect=(0, 0, 100, 100))  # much larger than Base
    wide.clipping = True
    stack = LayerStack([base, wide], (100, 100))
    composite = stack.composite()
    # Inside the base square the clipping layer may paint...
    assert composite[25, 25, 3] > 0
    # ...outside it, it must not.
    assert composite[80, 80, 3] == 0


def test_a_non_clipping_layer_is_not_limited():
    base = _square("Base", rect=(20, 20, 20, 20))
    wide = _square("Overlay", rect=(0, 0, 100, 100))
    composite = LayerStack([base, wide], (100, 100)).composite()
    assert composite[80, 80, 3] > 0


# --- layer masks ------------------------------------------------------------


def test_layer_mask_round_trips(tmp_path):
    layer = _square("Fade")
    layer.mask = _gradient()
    path = save_psd(LayerStack([layer], (100, 100)), tmp_path / "mask.psd")

    psd = PSDImage.open(path)
    assert psd[0].has_mask()

    reloaded = load_psd(path)
    assert reloaded[0].mask is not None
    # Only the region the mask covers is meaningful: PSD stores the mask over
    # the layer's bounds, and outside them a mask has no effect anyway.
    x, y, w, h = layer.trimmed_rect
    expected = _gradient()[y : y + h, x : x + w]
    actual = reloaded[0].mask[y : y + h, x : x + w]
    np.testing.assert_array_equal(actual, expected)


def test_mask_is_not_applied_twice_across_saves(tmp_path):
    """Regression: alpha went 40 -> 6 -> ... on each round trip."""
    layer = _square("Fade", rect=(20, 20, 60, 60))
    stepped = np.zeros((100, 100), np.uint8)
    stepped[20:80, 20:80] = 160
    layer.mask = stepped

    current = LayerStack([layer], (100, 100))
    alphas = []
    for index in range(3):
        path = tmp_path / f"pass{index}.psd"
        save_psd(current, path)
        current = load_psd(path)
        alphas.append(int(current[0].img[50, 50, 3]))

    assert alphas == [255, 255, 255], f"mask compounded across saves: {alphas}"
    # The mask itself is still there and unchanged.
    assert int(current[0].mask[50, 50]) == 160


def test_composite_honours_the_mask():
    layer = _square("Fade")
    layer.mask = _gradient()
    composite = LayerStack([layer], (100, 100)).composite()
    row = [int(composite[50, x, 3]) for x in (20, 50, 79)]
    assert row[0] < row[1] < row[2], row
    assert row[0] < 120 and row[2] > 140


def test_inverted_mask_reverses_the_effect():
    layer = _square("Fade")
    layer.mask = _gradient()
    normal = LayerStack([layer], (100, 100)).composite()
    layer.mask_invert = True
    inverted = LayerStack([layer], (100, 100)).composite()
    assert int(normal[50, 20, 3]) < int(inverted[50, 20, 3])
    assert int(normal[50, 79, 3]) > int(inverted[50, 79, 3])


def test_disabled_mask_is_ignored():
    layer = _square("Fade")
    layer.mask = _gradient()
    layer.mask_disabled = True
    composite = LayerStack([layer], (100, 100)).composite()
    assert int(composite[50, 20, 3]) == 255


def test_renderer_folds_the_mask_into_the_texture():
    """The renderer samples texels, so it must apply the mask itself."""
    layer = _square("Fade")
    layer.mask = _gradient()
    mesh = grid_mesh(layer, cols=4, rows=4)
    texture = LayerTexture.from_layer("Fade", layer, mesh.rect)
    # The texture is cropped to the square (x 20..80), so its own u axis is the
    # mask's left-to-right ramp.
    left = int(texture.rgba[20, 0, 3])
    right = int(texture.rgba[20, texture.width - 1, 3])
    assert left < right

    renderer = Renderer()
    renderer.set_canvas((100, 100))
    renderer.load([mesh], {"Fade": texture})
    renderer.draw()
    pixels = renderer.read_pixels()
    composite = LayerStack([layer], (100, 100)).composite()
    # Renderer and composite must agree, which is the property that broke.
    np.testing.assert_allclose(
        pixels[50, 20:80, 3].astype(int), composite[50, 20:80, 3].astype(int), atol=2
    )


def test_masked_layers_survive_a_rig_round_trip(tmp_path):
    from imagehandler.core.live import LiveModel
    from imagehandler.core.project import load_model, save_model

    layer = _square("Fade")
    layer.mask = _gradient()
    model = LiveModel.from_stack(LayerStack([layer], (100, 100)), density=0.3)
    path = save_model(model.to_bundle(), tmp_path / "masked.vtmodel")
    reopened = load_model(path)
    # The .vtmodel stores textures, so the mask is baked into the texture there.
    assert reopened.meshes
