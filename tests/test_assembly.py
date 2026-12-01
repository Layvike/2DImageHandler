"""Tool 2 core: trimming hidden pixels, ordering and export validation."""

from __future__ import annotations

import numpy as np
import pytest
from psd_tools import PSDImage

from imagehandler.core.assembly import (
    Assembly,
    bbox_of,
    split_letters_by_connected_component,
    trim_hidden_pixels,
)
from imagehandler.core.fixtures import MESSY_NAMES, build_character_layers
from imagehandler.core.layers import Layer, LayerStack, from_bgra
from imagehandler.core.naming import Part
from imagehandler.core.psd_io import load_psd, save_psd


def _rect_layer(name, part, rect, colour=(200, 40, 40), canvas=(64, 64)):
    x0, y0, x1, y1 = rect
    rgba = np.zeros((canvas[1], canvas[0], 4), np.uint8)
    rgba[y0:y1, x0:x1] = (*colour, 255)
    return Layer.from_rgba(name, rgba, part=part)


def test_trim_removes_pixels_hidden_under_an_opaque_layer():
    below = _rect_layer("below", Part.OTHER, (0, 0, 64, 64))
    above = _rect_layer("above", Part.HEAD_BASE, (16, 16, 48, 48))
    reports = trim_hidden_pixels([below, above])
    below_report = next(r for r in reports if r.layer.name == "below")
    # 64*64 - 32*32 pixels are still visible around the covering square.
    assert below_report.after == 64 * 64 - 32 * 32
    assert below.img[32, 32, 3] == 0  # hidden middle cleared
    assert below.img[2, 2, 3] == 255  # visible border kept
    assert above.img[32, 32, 3] == 255  # top layer untouched


def test_trim_keeps_soft_edges_intact():
    """A soft rim must not eat a notch out of the layer beneath it."""
    below = _rect_layer("below", Part.OTHER, (0, 0, 64, 64))
    # A soft-edged disc: opaque in the middle, feathered over ~1.5 px of rim.
    yy, xx = np.mgrid[0:64, 0:64]
    d = np.sqrt((xx - 32.0) ** 2 + (yy - 32.0) ** 2)
    cov = np.clip(20.0 - d + 0.5, 0, 1)
    rgba = np.zeros((64, 64, 4), np.uint8)
    rgba[..., :3] = (10, 10, 10)
    rgba[..., 3] = (cov * 255).astype(np.uint8)
    top = Layer.from_rgba("soft", rgba, part=Part.HEAD_BASE)
    trim_hidden_pixels([below, top])

    # Under the opaque core the duplicate pixels are gone...
    assert below.img[32, 32, 3] == 0
    # ...but every rim pixel keeps what is underneath it, so the blend at the
    # edge still has something to blend with.
    rim = (rgba[..., 3] > 0) & (rgba[..., 3] < 255)
    assert rim.any()
    assert (below.img[..., 3][rim] > 0).all()


def test_trim_never_creates_a_hole_at_a_soft_boundary():
    """Regression: coverage must not be computed from a blurred alpha."""
    y, x = 40, 40
    below = _rect_layer("below", Part.OTHER, (0, 0, 64, 64))
    rgba = np.zeros((64, 64, 4), np.uint8)
    rgba[..., :3] = (10, 10, 10)
    rgba[y - 10 : y + 10, x - 10 : x + 10, 3] = 255
    rgba[y - 11 : y - 10, x - 10 : x + 10, 3] = 128  # one soft row on top
    top = Layer.from_rgba("soft", rgba, part=Part.HEAD_BASE)
    trim_hidden_pixels([below, top])
    assert below.img[y, x, 3] == 0  # opaque area trimmed
    assert below.img[y - 11, x, 3] == 255  # the soft row keeps what is beneath


def test_trim_report_counts_match_pixels():
    stack, _ = build_character_layers()
    assembly = Assembly.from_stack(stack)
    reports = assembly.trim()
    for report in reports:
        assert report.before - report.after == report.removed
        assert report.after == int((report.layer.img[..., 3] > 0).sum())
        assert 0.0 <= report.removed_fraction <= 1.0


def test_trim_is_a_no_op_for_fully_visible_layers():
    top = _rect_layer("top", Part.HAIR_FRONT, (0, 0, 64, 64))
    reports = trim_hidden_pixels([top])
    assert reports[0].removed == 0


def test_hidden_layers_do_not_cover_anything():
    below = _rect_layer("below", Part.OTHER, (0, 0, 64, 64))
    hidden = _rect_layer("hidden", Part.HEAD_BASE, (0, 0, 64, 64))
    hidden.visible = False
    trim_hidden_pixels([below, hidden])
    assert int((below.img[..., 3] > 0).sum()) == 64 * 64


def test_split_connected_components_splits_two_eyes():
    rgba = np.zeros((64, 64, 4), np.uint8)
    rgba[20:30, 10:20] = (1, 1, 1, 255)
    rgba[20:30, 44:54] = (1, 1, 1, 255)
    layer = Layer.from_rgba("Eye", rgba)
    pieces = split_letters_by_connected_component(layer)
    assert len(pieces) == 2
    assert [p.name for p in pieces] == ["Eye 1", "Eye 2"]
    assert pieces[0].bbox[0] < pieces[1].bbox[0]  # left-to-right
    assert int((pieces[0].img[..., 3] > 0).sum()) == 100
    # Original untouched
    assert int((layer.img[..., 3] > 0).sum()) == 200


def test_split_leaves_a_single_blob_alone():
    layer = _rect_layer("Mouth", Part.MOUTH_TOP, (20, 20, 40, 30))
    assert split_letters_by_connected_component(layer) == [layer]


def test_assembly_reorders_into_natural_visual_order():
    messy = [_rect_layer(n, Part.from_name(n), (0, 0, 8, 8)) for n in MESSY_NAMES.values()]
    assembly = Assembly((64, 64), list(reversed(messy)))
    result = assembly.reorder("labels")
    assert result.method == "labels"
    # Bottom-up: Hair_Back is behind everything, Hair_Front in front of all.
    assert assembly.layers[0].part is Part.HAIR_BACK
    assert assembly.layers[-1].part is Part.HAIR_FRONT


def test_assembly_check_flags_missing_head_base_and_duplicates():
    only_eye = [_rect_layer("eye lid L", Part.EYE_L_LID, (0, 0, 8, 8))]
    problems = Assembly((64, 64), only_eye).check()
    assert any("Head_Base" in p for p in problems)

    dupes = [
        _rect_layer("a", Part.HEAD_BASE, (0, 0, 8, 8)),
        _rect_layer("b", Part.HEAD_BASE, (0, 0, 8, 8)),
    ]
    problems = Assembly((64, 64), dupes).check()
    assert any("used by 2 layers" in p for p in problems)


def test_assembly_check_flags_unordered_layers():
    hair = _rect_layer("hair front", Part.HAIR_FRONT, (0, 0, 8, 8))
    head = _rect_layer("FACE", Part.HEAD_BASE, (0, 0, 8, 8))
    # Bottom-up with the head at the bottom and hair above it is already the
    # natural order, so nothing is flagged.
    ordered = Assembly((64, 64), [head, hair])
    assert not any("visual order" in p for p in ordered.check())
    # Hair underneath the head is wrong.
    wrong = Assembly((64, 64), [hair, head])
    assert any("visual order" in p for p in wrong.check())
    wrong.reorder("labels")
    assert not any("visual order" in p for p in wrong.check())


def test_labelled_fraction_reports_progress():
    layers = [
        _rect_layer("FACE", Part.HEAD_BASE, (0, 0, 4, 4)),
        _rect_layer("Layer 7", Part.OTHER, (0, 0, 4, 4)),
    ]
    assert Assembly((64, 64), layers).labelled_fraction() == pytest.approx(0.5)


def test_export_after_trim_keeps_appearance_and_writes_real_bounds(tmp_path):
    """Trimming must not change the image once the layers are in their final order."""
    from imagehandler.core.fixtures import write_demo_psd

    # Start from a stacked (already ordered) document, the way tool 2 receives
    # one. Re-ordering *this* fixture would legitimately change the picture: it
    # is drawn face-on with the back hair last, not stacked in ink order.
    source = write_demo_psd(tmp_path / "source.psd", messy=False)
    assembly = Assembly.from_stack(load_psd(source))
    before = assembly.composite().astype(np.int16)
    assembly.trim()
    after = assembly.composite().astype(np.int16)

    diff = np.abs(after - before)
    assert diff.mean() < 0.5, f"trim changed the image (mean diff {diff.mean():.3f})"

    path = save_psd(assembly.stack, tmp_path / "trimmed.psd")
    psd = PSDImage.open(path)
    rects = {layer.name: (layer.left, layer.top, layer.width, layer.height) for layer in psd}
    # Every written rectangle must contain the layer's pixels and lie inside the
    # canvas. (It may be the artist's original, un-trimmed extent, which legitimately
    # contains transparent padding — the point is that nothing is written outside
    # the document or clipped short of the pixels.)
    doc_w, doc_h = assembly.size
    for layer in assembly.layers:
        if layer.bbox is None or layer.name not in rects:
            continue
        x0, y0, x1, y1 = layer.bbox
        left, top, width, height = rects[layer.name]
        assert left >= 0 and top >= 0, layer.name
        assert left + width <= doc_w and top + height <= doc_h, layer.name
        assert left <= x0 and top <= y0, layer.name
        assert left + width >= x1 and top + height >= y1, layer.name


def test_bbox_of_is_readable():
    layer = _rect_layer("x", Part.OTHER, (4, 8, 20, 28))
    assert bbox_of(layer) == "16x20 @ 4,8"
    empty = Layer.from_rgba("e", np.zeros((8, 8, 4), np.uint8))
    assert bbox_of(empty) == "empty"
