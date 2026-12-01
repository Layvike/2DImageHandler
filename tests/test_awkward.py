"""Deliberately awkward, real-world-shaped PSD: blend modes, scale, names.

These are the properties a file from Clip Studio or Photoshop has and the clean
fixtures do not. Each test here corresponds to a bug that only appeared once
such a file was fed through the pipeline.
"""

from __future__ import annotations

import numpy as np
import pytest
from psd_tools import PSDImage

from imagehandler.core.assembly import Assembly
from imagehandler.core.awkward import CANVAS, build_awkward_layers
from imagehandler.core.cubism import export_for_cubism
from imagehandler.core.layers import Layer, LayerStack
from imagehandler.core.live import LiveModel
from imagehandler.core.naming import Part, classify


@pytest.fixture(scope="module")
def awkward_psd(tmp_path_factory):
    from imagehandler.core.psd_writer import write_psd

    path = tmp_path_factory.mktemp("awkward") / "awkward.psd"
    write_psd(build_awkward_layers(), path)
    return path


def test_the_generator_really_is_awkward():
    stack = build_awkward_layers()
    assert len(stack) >= 100
    assert {"multiply", "screen", "overlay"} <= {layer.blend for layer in stack}
    assert any(not layer.visible for layer in stack)
    assert any(layer.opacity < 1.0 for layer in stack)
    assert any("  " in layer.name for layer in stack)  # padded name
    assert len({layer.name for layer in stack}) < len(stack)  # duplicate names
    assert any(layer.clipping for layer in stack), "no clipping masks"
    assert any(layer.mask is not None for layer in stack), "no layer masks"


def test_clipping_and_masks_survive_a_round_trip(awkward_psd):
    from imagehandler.core.psd_io import load_psd

    original = build_awkward_layers()
    reloaded = load_psd(awkward_psd)
    by_name = {layer.name: layer for layer in reloaded}
    for layer in original:
        if layer.clipping:
            assert by_name[layer.name].clipping is True, layer.name
        if layer.mask is not None:
            assert by_name[layer.name].mask is not None, layer.name


def test_blend_modes_survive_a_round_trip(awkward_psd):
    """The writer hardcoded 'norm', silently flattening every export."""
    from imagehandler.core.psd_io import load_psd

    original = build_awkward_layers()
    reloaded = load_psd(awkward_psd)
    want = {layer.name: layer.blend for layer in original}
    for layer in reloaded:
        if layer.name in want:
            assert layer.blend == want[layer.name], layer.name
    assert {"multiply", "screen", "overlay"} <= {layer.blend for layer in reloaded}


def test_a_heavy_document_loads_and_rigs(awkward_psd):
    from imagehandler.core.psd_io import load_psd

    stack = load_psd(awkward_psd)
    assert len(stack) >= 100
    model = LiveModel.from_stack(stack, density=0.08)
    assert model.meshes
    frame = model.step(dt=0.0)
    assert frame.shape == (CANVAS[1], CANVAS[0], 4)


def test_shadow_and_highlight_layers_are_not_the_master_mesh():
    """Regression: 'Body_Shadow' was classified as Body and 'Head_Shading' as
    Head_Base, which made a shadow the anchor for the whole rig."""
    assert classify("Body_Shadow") is Part.OTHER
    assert classify("Head_Shading") is Part.OTHER
    assert classify("Face_Shading") is Part.OTHER
    assert classify("Body highlight") is Part.OTHER
    assert classify("Head copy") is Part.OTHER
    # The real parts still classify.
    assert classify("Body") is Part.BODY
    assert classify("Head_Base") is Part.HEAD_BASE
    assert classify("FACE") is Part.HEAD_BASE


def test_only_one_layer_claims_the_master_mesh(awkward_psd):
    from imagehandler.core.psd_io import load_psd

    stack = load_psd(awkward_psd)
    heads = [layer for layer in stack if layer.part is Part.HEAD_BASE]
    assert len(heads) == 1, [layer.name for layer in heads]
    bodies = [layer for layer in stack if layer.part is Part.BODY]
    assert len(bodies) == 1, [layer.name for layer in bodies]


def test_genuine_duplicate_parts_are_still_reported():
    """A real duplicate (two Hair_Front layers) must not be silenced."""
    a = Layer.from_rgba("Hair_Front", np.full((16, 16, 4), 1, np.uint8), part=Part.HAIR_FRONT)
    b = Layer.from_rgba("Hair_Front #1", np.full((16, 16, 4), 1, np.uint8), part=Part.HAIR_FRONT)
    head = Layer.from_rgba("Head_Base", np.full((16, 16, 4), 1, np.uint8), part=Part.HEAD_BASE)
    problems = Assembly((16, 16), [head, a, b]).check()
    assert any("Hair_Front is used by 2 layers" in problem for problem in problems)


def test_a_heavy_document_exports_for_cubism(awkward_psd):
    from imagehandler.core.psd_io import load_psd

    result = export_for_cubism(load_psd(awkward_psd), awkward_psd.with_name("cubism.psd"))
    assert result.layer_count >= 100
    assert result.folder_count >= 3
    psd = PSDImage.open(result.psd)
    folder_names = [layer.name for layer in psd if layer.is_group()]
    assert len(folder_names) == len(set(folder_names)), "folders must be contiguous"


def test_trimming_a_heavy_document_does_not_change_the_picture(awkward_psd):
    from imagehandler.core.psd_io import load_psd

    assembly = Assembly.from_stack(load_psd(awkward_psd))
    assembly.reorder("labels")
    before = assembly.composite()
    assembly.trim()
    after = assembly.composite()
    assert np.abs(after.astype(int) - before.astype(int)).mean() < 0.5
