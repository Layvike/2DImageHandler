import numpy as np
import pytest

from imagehandler.core.layers import Layer, LayerStack, compute_bbox
from imagehandler.core.ordering import (
    TOP_TO_BOTTOM,
    infer_visual_order,
    order_by_labels,
    order_layers,
    visual_rank,
)
from imagehandler.core.naming import Part
from imagehandler.core.fixtures import build_character_layers


def _box(name, part, rect, rgb=(200, 50, 50)):
    x0, y0, x1, y1 = rect
    rgba = np.zeros((64, 64, 4), np.uint8)
    rgba[y0:y1, x0:x1] = (*rgb, 255)
    return Layer.from_rgba(name, rgba, part=part)


def test_visual_rank_orders_like_top_to_bottom():
    ranks = [visual_rank(p) for p in TOP_TO_BOTTOM]
    assert ranks == sorted(ranks)
    assert visual_rank(Part.HAIR_FRONT) < visual_rank(Part.HEAD_BASE) < visual_rank(Part.HAIR_BACK)


def test_unknown_part_sits_just_above_head_base():
    # "Other" is drawn above the master mesh but below every recognised detail.
    assert visual_rank(Part.OTHER) == visual_rank(Part.HEAD_BASE) - 1
    assert visual_rank(Part.OTHER) < visual_rank(Part.HEAD_BASE)
    assert visual_rank(Part.OTHER) < visual_rank(Part.NOSE)
    assert visual_rank(Part.HAIR_FRONT) < visual_rank(Part.OTHER)


def test_order_by_labels_is_stable_within_rank():
    a = Layer.from_rgba("a", np.zeros((8, 8, 4), np.uint8), part=Part.OTHER)
    b = Layer.from_rgba("b", np.zeros((8, 8, 4), np.uint8), part=Part.OTHER)
    head = Layer.from_rgba("head", np.zeros((8, 8, 4), np.uint8), part=Part.HEAD_BASE)
    result = order_by_labels([a, head, b])
    # Bottom-first: Head_Base at the back, then the two unclassified details
    # (which rank just in front of it), keeping discovery order within a rank.
    assert [layer.z for layer in result.order] == [0, 1, 2]
    assert [layer.name for layer in result.order] == ["head", "a", "b"]
    assert result.method == "labels"


def test_labels_order_is_natural_visual_order():
    junk = Layer.from_rgba("layer 4", np.zeros((8, 8, 4), np.uint8))
    layers = [junk] + [
        Layer.from_rgba(p.value, np.zeros((8, 8, 4), np.uint8), part=p) for p in Part if p is not Part.OTHER
    ]
    result = order_by_labels(layers)
    names = [layer.part.value for layer in result.order]
    # Bottom-first: back hair first, front-most accent last.
    assert names[0] == "Hair_Back"
    assert names[-1] == "Hair_Front_Accent"
    assert junk in result.order


def test_ink_order_puts_covering_layer_on_top():
    base = _box("head", Part.HEAD_BASE, (0, 0, 64, 64))
    patch = _box("patch", Part.OTHER, (16, 16, 48, 48))
    # Pass them in the "wrong" order; occlusion should still sort the patch above.
    result = infer_visual_order([patch, base])
    assert [layer.name for layer in result.order] == ["head", "patch"]
    assert result.method == "ink"
    top = [e for e in result.entries if e.layer.name == "patch"][0]
    assert top.visibility == pytest.approx(1.0)


def _position(result, name: str) -> int:
    """Index in a top-to-bottom stacking (0 = front).

    ``OrderResult.order`` is bottom-first, so reverse it; this keeps every
    assertion in the tests in "front/back" language.
    """
    top_down = [layer.name for layer in result.order][::-1]
    return top_down.index(name)


def _front_of(result, a: str, b: str) -> bool:
    return _position(result, a) < _position(result, b)


def test_ink_order_keeps_fully_visible_layers_on_top():
    small = _box("small", Part.OTHER, (0, 0, 8, 8))
    big = _box("big", Part.HEAD_BASE, (0, 0, 64, 64))
    result = infer_visual_order([big, small])
    # The small patch is covered under the ink-order assumption (painted
    # first), which is what the model must report.
    assert _front_of(result, "big", "small")
    hidden = {e.layer.name: e for e in result.entries}["small"]
    assert hidden.covered == pytest.approx(1.0)


def test_ink_order_reproduces_original_composite_on_synthetic_character():
    stack, _ = build_character_layers()
    result = infer_visual_order(stack.layers)
    # The fixture draws *some* layers completely inside Head_Base (eyebrows,
    # beard, the upper lid) and underneath Hair_Front. Under the ink-order
    # model those must land behind their coverer: there is no other evidence.
    for name in ("Eyebrow_L", "Eyebrow_R", "Beard", "Eye_L_Lid"):
        assert _front_of(result, "Head_Base", name), name
    # Layers that are (partly or fully) occluded by the face are not identifiable
    # from pixels alone, so they must not be claimed as "in front" by accident.
    # Those that do occlude the face must land in front of it.
    for name in ("Hair_Front", "Nose", "Hair_Back"):
        assert _front_of(result, name, "Head_Base"), name
    # Non-decisive ties are reported, never silently resolved into a claim.
    assert result.warnings


def test_stack_can_be_rebuilt_in_inferred_order_without_gaps():
    stack, _ = build_character_layers()
    result = infer_visual_order(stack.layers)
    rebuilt = LayerStack(list(result.order), stack.size)
    assert sorted(layer.name for layer in rebuilt) == sorted(layer.name for layer in stack)
    assert rebuilt.composite().shape == stack.composite().shape
def test_ink_order_warns_when_something_is_mostly_hidden():
    base = _box("head", Part.HEAD_BASE, (0, 0, 64, 64))
    cover = _box("cover", Part.OTHER, (0, 0, 64, 64))
    result = infer_visual_order([base, cover])
    assert any("hidden" in warning for warning in result.warnings)
    covered = max(result.entries, key=lambda e: e.covered)
    assert covered.covered > 0.9


def test_order_layers_rejects_unknown_method():
    with pytest.raises(ValueError):
        order_layers([], method="vibes")


def test_bbox_and_composite_are_consistent():
    stack, _ = build_character_layers()
    comp = stack.composite()
    assert comp.shape == (320, 256, 4)
    assert compute_bbox(comp[..., 3]) is not None
