"""Cubism-ready export: naming conventions, folders and the manifest."""

from __future__ import annotations

import json

import numpy as np
import pytest
from psd_tools import PSDImage

from imagehandler.core.cubism import (
    CUBISM_FOLDERS,
    CUBISM_NAMES,
    PART_PARAMETERS,
    build_manifest,
    cubism_layer_name,
    export_for_cubism,
    folder_for,
    suggest_mesh_grid,
)
from imagehandler.core.fixtures import MESSY_NAMES, build_character_layers
from imagehandler.core.layers import Layer, LayerStack, from_bgra
from imagehandler.core.naming import Part
from imagehandler.core.psd_io import load_psd


def _messy_stack():
    stack, _ = build_character_layers(MESSY_NAMES)
    return stack


def test_every_part_has_a_cubism_name_and_folder():
    for part in Part:
        assert part in CUBISM_NAMES, part
        assert part in CUBISM_FOLDERS, part
        assert part in PART_PARAMETERS, part


def test_messy_names_become_cubism_names():
    stack = _messy_stack()
    head = stack.find(MESSY_NAMES["Head_Base"])  # "FACE"
    assert cubism_layer_name(head) == "Head"
    eye = stack.find(MESSY_NAMES["Eye_L_Pupil"])  # "L Iris"
    assert cubism_layer_name(eye) == "Eye_L_Iris"


def test_an_already_conventional_name_is_left_alone():
    layer = Layer.from_rgba("Eye_L_Lid", np.zeros((8, 8, 4), np.uint8), part=Part.EYE_L_LID)
    assert cubism_layer_name(layer) == "Eye_L_Lid"


def test_folders_group_related_parts():
    assert folder_for(Layer.from_rgba("x", np.zeros((4, 4, 4), np.uint8), part=Part.EYE_L_PUPIL)) == "Eyes"
    assert folder_for(Layer.from_rgba("x", np.zeros((4, 4, 4), np.uint8), part=Part.HAIR_BACK)) == "Hair"
    assert folder_for(Layer.from_rgba("x", np.zeros((4, 4, 4), np.uint8), part=Part.HEAD_BASE)) == "Face"


def test_export_writes_a_psd_with_named_folders(tmp_path):
    result = export_for_cubism(_messy_stack(), tmp_path / "template.psd")
    assert result.psd.exists()
    assert result.layer_count == 17

    psd = PSDImage.open(result.psd)
    names = {layer.name for layer in psd.descendants()}
    folders = {layer.name for layer in psd if layer.is_group()}
    assert "Head" in names
    assert "Eye_L_Iris" in names
    assert {"Eyes", "Hair", "Face"} <= folders


def test_folders_are_contiguous_not_one_per_layer(tmp_path):
    """A folder must appear once, or Cubism shows a stack of single-layer folders."""
    result = export_for_cubism(_messy_stack(), tmp_path / "template.psd")
    psd = PSDImage.open(result.psd)
    folder_names = [layer.name for layer in psd if layer.is_group()]
    assert len(folder_names) == len(set(folder_names)), folder_names
    assert result.folder_count == len(set(folder_names))


def test_trimming_can_erase_layers_and_is_warned_about(tmp_path):
    """Trim behind an opaque layer leaves nothing; the export must say so."""
    from imagehandler.core.assembly import Assembly

    stack = _messy_stack()
    assembly = Assembly.from_stack(stack)
    assembly.reorder("labels")
    assembly.trim()
    result = export_for_cubism(assembly.stack, tmp_path / "trimmed.psd")
    emptied = [layer.name for layer in assembly.stack if layer.bbox is None]
    if emptied:  # this fixture hides brows/nose/mouth-inside under the face
        assert any("no pixels left" in warning for warning in result.warnings)


def test_export_does_not_modify_the_input_stack(tmp_path):
    stack = _messy_stack()
    before = [layer.name for layer in stack]
    export_for_cubism(stack, tmp_path / "t.psd")
    assert [layer.name for layer in stack] == before


def test_export_can_skip_renaming_and_folders(tmp_path):
    result = export_for_cubism(_messy_stack(), tmp_path / "flat.psd", rename_layers=False, use_folders=False)
    assert result.renamed == []
    psd = PSDImage.open(result.psd)
    assert not any(layer.is_group() for layer in psd)


def test_exported_layers_keep_their_pixels_and_offsets(tmp_path):
    stack = _messy_stack()
    export_for_cubism(stack, tmp_path / "px.psd", rename_layers=False, use_folders=False)
    reloaded = load_psd(tmp_path / "px.psd")
    assert [layer.name for layer in reloaded] == [layer.name for layer in stack]
    for before, after in zip(stack, reloaded):
        # Compare the *visible* result: colour stored under alpha 0 is dropped
        # deliberately on read (the writer trims to opaque bounds).
        x0, y0, x1, y1 = before.bbox
        visible = before.img[y0:y1, x0:x1, 3] > 0
        np.testing.assert_array_equal(
            from_bgra(after.img)[y0:y1, x0:x1][visible],
            before.rgba()[y0:y1, x0:x1][visible],
            err_msg=before.name,
        )


def test_manifest_records_parts_bounds_and_parameters(tmp_path):
    result = export_for_cubism(_messy_stack(), tmp_path / "template.psd")
    data = json.loads(result.manifest.read_text(encoding="utf-8"))
    assert data["format"] == "imagehandler.cubism-template"
    assert data["canvas"] == {"width": 256, "height": 320}
    assert len(data["layers"]) == 17

    by_name = {entry["name"]: entry for entry in data["layers"]}
    head = by_name["Head"]
    assert head["part"] == "Head_Base"
    assert head["folder"] == "Face"
    assert head["bounds"]["width"] > 0
    assert "ParamAngleX" in head["parameters"]
    iris = by_name["Eye_L_Iris"]
    assert "ParamEyeBallX" in iris["parameters"]


def test_manifest_is_ordered_bottom_first_like_the_psd(tmp_path):
    result = export_for_cubism(_messy_stack(), tmp_path / "template.psd")
    data = json.loads(result.manifest.read_text(encoding="utf-8"))
    zs = [entry["z"] for entry in data["layers"]]
    assert zs == sorted(zs)


def test_export_warns_when_there_is_no_head_base(tmp_path):
    layer = Layer.from_rgba("mystery", np.full((8, 8, 4), 9, np.uint8))
    result = export_for_cubism(LayerStack([layer], (8, 8)), tmp_path / "bad.psd")
    assert any("Head_Base" in warning for warning in result.warnings)


def test_export_warns_about_empty_layers(tmp_path):
    solid = Layer.from_rgba("Head", np.full((8, 8, 4), 9, np.uint8), part=Part.HEAD_BASE)
    empty = Layer.from_rgba("Ghost", np.zeros((8, 8, 4), np.uint8))
    result = export_for_cubism(LayerStack([solid, empty], (8, 8)), tmp_path / "e.psd")
    assert any("Ghost" in warning for warning in result.warnings)


def test_suggested_mesh_is_coarser_for_small_parts():
    big = Layer.from_rgba("big", np.full((200, 200, 4), 1, np.uint8), part=Part.HEAD_BASE)
    small = Layer.from_rgba("small", np.zeros((200, 200, 4), np.uint8), part=Part.NOSE)
    small.img[90:100, 90:100] = 1
    small.refresh_bbox()
    big_grid = suggest_mesh_grid(big)
    small_grid = suggest_mesh_grid(small)
    assert big_grid["cols"] * big_grid["rows"] > small_grid["cols"] * small_grid["rows"]
    assert 2 <= small_grid["cols"] <= 16


def test_summary_is_human_readable(tmp_path):
    result = export_for_cubism(_messy_stack(), tmp_path / "template.psd")
    text = result.summary()
    assert "17 layers" in text
    assert "folders" in text


def test_manifest_does_not_write_when_asked(tmp_path):
    result = export_for_cubism(_messy_stack(), tmp_path / "n.psd", write_manifest=False)
    assert not result.manifest.exists()


def test_build_manifest_works_on_a_plain_stack():
    stack, _ = build_character_layers()
    data = build_manifest(stack)
    assert all("suggested_mesh" in entry for entry in data["layers"])
