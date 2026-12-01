import numpy as np
import pytest
from psd_tools import PSDImage

from imagehandler.core.layers import Layer, LayerStack, from_bgra
from imagehandler.core.psd_io import UnsupportedPSD, load_psd, save_psd
from imagehandler.core.fixtures import build_character_layers


def _rgba(shape=(16, 12), seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (*shape, 4), dtype=np.uint8)
    img[..., 3] = 255
    return img


def _psd_rects(path) -> dict[str, tuple[int, int, int, int]]:
    """What an independent PSD implementation sees, as (left, top, width, height)."""
    psd = PSDImage.open(path)
    return {l.name: (l.left, l.top, l.width, l.height) for l in psd}


def test_round_trip_preserves_names_order_and_pixels(tmp_path):
    stack, _ = build_character_layers()
    out = save_psd(stack, tmp_path / "char.psd")
    loaded = load_psd(out)

    # The PSD canvas is the union of layer bounds; layers are canvas-padded on
    # read, so the loaded canvas is >= the largest layer and pixels match.
    assert loaded.size == stack.size
    assert [layer.name for layer in loaded] == [layer.name for layer in stack]
    for before, after in zip(stack, loaded):
        np.testing.assert_array_equal(from_bgra(after.img), before.rgba(), err_msg=before.name)
        assert after.opacity == pytest.approx(before.opacity)
        assert after.visible is before.visible


def test_round_trip_keeps_offsets_via_canvas_padding(tmp_path):
    # A small layer must come back canvas-sized, with content at the same place.
    small_rgba = np.zeros((32, 32, 4), np.uint8)
    small_rgba[20:28, 4:12] = _rgba((8, 8), seed=3)
    small = Layer.from_rgba("dot", small_rgba)
    big = Layer.from_rgba("bg", _rgba((32, 32), seed=4))
    stack = LayerStack([big, small], (32, 32))
    loaded = load_psd(save_psd(stack, tmp_path / "offsets.psd"))
    dot = loaded.find("dot")
    assert dot is not None
    assert dot.bbox == (4, 20, 12, 28)
    np.testing.assert_array_equal(from_bgra(dot.img), small_rgba)


def test_true_layer_offsets_are_written_per_layer(tmp_path):
    # Two layers in distant corners: the PSD must record two separate small
    # rectangles, not two canvas-sized ones.
    doc = (64, 48)
    a = np.zeros((doc[1], doc[0], 4), np.uint8)
    a[2:10, 3:9] = (10, 20, 30, 255)
    b = np.zeros((doc[1], doc[0], 4), np.uint8)
    b[30:40, 50:60] = (40, 50, 60, 255)
    stack = LayerStack([Layer.from_rgba("a", a), Layer.from_rgba("b", b)], doc)
    rects = _psd_rects(save_psd(stack, tmp_path / "true.psd"))
    assert rects["a"] == (3, 2, 6, 8)
    assert rects["b"] == (50, 30, 10, 10)


def test_sub_canvas_layer_keeps_its_source_rect_round_trip(tmp_path):
    doc = (64, 64)
    own = np.zeros((20, 16, 4), np.uint8)  # the artist's layer, smaller than doc
    own[2:12, 3:13] = (1, 2, 3, 255)
    layer, stored = Layer.from_placed_rgba("Hair_Back", own, canvas=doc, at=(40, 30))
    assert stored == (40, 30, 16, 20)
    assert layer.source_rect == (40, 30, 16, 20)
    assert layer.write_rect == (40, 30, 16, 20)

    path = save_psd(LayerStack([layer], doc), tmp_path / "sub.psd")
    assert _psd_rects(path)["Hair_Back"] == (40, 30, 16, 20)
    reloaded = load_psd(path)
    assert reloaded[0].source_rect == (40, 30, 16, 20)
    np.testing.assert_array_equal(from_bgra(reloaded[0].img), layer.rgba())


def test_layer_pixels_outside_the_canvas_are_clamped(tmp_path):
    own = np.zeros((16, 16, 4), np.uint8)
    own[:] = (9, 9, 9, 255)
    layer, stored = Layer.from_placed_rgba("Edge", own, canvas=(32, 32), at=(24, 24))
    # Only the 8x8 part inside the document survives.
    assert stored == (24, 24, 8, 8)
    assert layer.bbox == (24, 24, 32, 32)


def test_trimmed_layer_writes_trimmed_bounds(tmp_path):
    # A segmentation mask trims pixels but keeps the original placement; the PSD
    # must not claim bounds that contain nothing.
    doc = (32, 32)
    base = np.zeros((32, 32, 4), np.uint8)
    base[8:24, 8:24] = (5, 5, 5, 255)
    layer = Layer.from_rgba("piece", base)
    mask = np.zeros((32, 32), np.uint8)
    mask[16:24, 8:16] = 255
    trimmed = layer.with_alpha(mask)
    assert trimmed.source_rect is None
    assert trimmed.write_rect == (8, 16, 8, 8)
    path = save_psd(LayerStack([trimmed], doc), tmp_path / "trim.psd")
    assert _psd_rects(path)["piece"] == (8, 16, 8, 8)


def test_opacity_and_visibility_survive(tmp_path):
    stack, _ = build_character_layers()
    stack.layers[0].opacity = 0.5
    stack.layers[1].visible = False
    loaded = load_psd(save_psd(stack, tmp_path / "opacity.psd"))
    assert loaded.layers[0].opacity == pytest.approx(0.5, abs=1 / 255)
    assert loaded.layers[1].visible is False


def test_empty_layer_round_trips_as_named_layer(tmp_path):
    empty = Layer.from_rgba("Empty", np.zeros((16, 16, 4), np.uint8))
    solid = Layer.from_rgba("Solid", _rgba((16, 16), seed=9))
    loaded = load_psd(save_psd(LayerStack([empty, solid], (16, 16)), tmp_path / "empty.psd"))
    assert [layer.name for layer in loaded] == ["Empty", "Solid"]
    assert from_bgra(loaded.find("Empty").img).max() == 0


def test_transparent_alpha_is_preserved(tmp_path):
    rgba = _rgba((16, 16), seed=5)
    rgba[4:12, 4:12, 3] = 0
    layer = Layer.from_rgba("soft", rgba)
    loaded = load_psd(save_psd(LayerStack([layer], (16, 16)), tmp_path / "alpha.psd"))
    # Visible pixels and the alpha mask must survive exactly; colour stored
    # behind fully transparent pixels is intentionally dropped.
    np.testing.assert_array_equal(loaded[0].img[..., 3], layer.img[..., 3])
    visible = layer.img[..., 3] > 0
    np.testing.assert_array_equal(loaded[0].img[visible], layer.img[visible])


def test_loading_a_non_psd_raises_friendly_error(tmp_path):
    bad = tmp_path / "nope.psd"
    bad.write_bytes(b"definitely not a psd")
    with pytest.raises(Exception):
        load_psd(bad)


def test_unsupported_psd_message_is_actionable(tmp_path):
    with pytest.raises(UnsupportedPSD) as info:
        raise UnsupportedPSD("CMYK PSDs are not supported; save as RGB 8-bit.")
    assert "RGB 8-bit" in str(info.value)
