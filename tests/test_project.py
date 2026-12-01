"""The .vtmodel bundle: what is saved, and what comes back."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from imagehandler.core.fixtures import build_character_layers
from imagehandler.core.layers import LayerStack
from imagehandler.core.mesh import grid_mesh
from imagehandler.core.naming import Part
from imagehandler.core.project import (
    FORMAT_VERSION,
    ModelBundle,
    bundle_from_stack,
    load_model,
    save_model,
)
from imagehandler.core.rig import auto_rig


def _bundle():
    stack, _ = build_character_layers()
    return bundle_from_stack(stack, name="test character", density=0.05)


def test_round_trip_preserves_geometry_and_textures(tmp_path):
    bundle = _bundle()
    path = save_model(bundle, tmp_path / "model.vtmodel")
    loaded = load_model(path)

    assert loaded.name == "test character"
    assert loaded.size == bundle.size
    assert [m.layer_name for m in loaded.meshes] == [m.layer_name for m in bundle.meshes]
    for before, after in zip(bundle.meshes, loaded.meshes):
        assert after.rect == before.rect
        np.testing.assert_allclose(after.points, before.points, atol=1e-2)
        np.testing.assert_array_equal(after.triangles, before.triangles)
        np.testing.assert_allclose(after.uvs, before.uvs, atol=1e-4)


def test_round_trip_preserves_layer_pixels_and_parts(tmp_path):
    bundle = _bundle()
    loaded = load_model(save_model(bundle, tmp_path / "model.vtmodel"))
    by_name = {layer.name: layer for layer in loaded.layers}
    for layer in bundle.layers:
        if layer.bbox is None:
            continue
        restored = by_name[layer.name]
        assert restored.part is layer.part
        x0, y0, x1, y1 = layer.bbox
        np.testing.assert_array_equal(
            restored.img[y0:y1, x0:x1], layer.img[y0:y1, x0:x1], err_msg=layer.name
        )


def test_bundle_contains_the_expected_files(tmp_path):
    path = save_model(_bundle(), tmp_path / "model.vtmodel")
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read("model.json"))
        vtube = json.loads(archive.read("vtube.json"))
    assert "model.json" in names
    assert "parameters.json" in names
    assert "curves.json" in names
    assert "vtube.json" in names
    assert manifest["version"] == FORMAT_VERSION
    assert len(manifest["meshes"]) == 17
    # Textures are cropped per mesh, not full canvas.
    assert any(name.endswith(".png") for name in names)
    ids = {parameter["Id"] for parameter in vtube["Parameters"]}
    assert {"ParamAngleX", "ParamEyeLOpen", "ParamMouthOpenY", "ParamBreath"} <= ids


def test_textures_are_cropped_not_full_canvas(tmp_path):
    bundle = _bundle()
    path = save_model(bundle, tmp_path / "model.vtmodel")
    with zipfile.ZipFile(path) as archive:
        mesh_jsons = [
            json.loads(archive.read(name))
            for name in archive.namelist()
            if name.startswith("meshes/") and name.endswith(".json")
        ]
    total_pixels = sum(rect[2] * rect[3] for item in mesh_jsons for rect in [item["rect"]])
    canvas_pixels = bundle.size[0] * bundle.size[1] * len(mesh_jsons)
    assert total_pixels < canvas_pixels / 2


def test_unknown_format_version_is_refused(tmp_path):
    path = save_model(_bundle(), tmp_path / "model.vtmodel")
    tampered = tmp_path / "tampered.vtmodel"
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(tampered, "w") as target:
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "model.json":
                manifest = json.loads(data)
                manifest["version"] = 999
                data = json.dumps(manifest).encode()
            target.writestr(item.filename, data)
    with pytest.raises(ValueError, match="format version"):
        load_model(tampered)


def test_loaded_model_can_be_rigged_and_posed(tmp_path):
    loaded = load_model(save_model(_bundle(), tmp_path / "model.vtmodel"))
    rig = auto_rig(loaded.meshes)
    rig.params.set(ParamAngleX=20, ParamMouthOpenY=0.5)
    rig.update()
    assert np.isfinite(np.concatenate([m.points.ravel() for m in loaded.meshes])).all()


def test_missing_layer_for_mesh_is_an_error(tmp_path):
    bundle = _bundle()
    bundle.layers = bundle.layers[:-1]
    with pytest.raises(ValueError, match="no layer"):
        save_model(bundle, tmp_path / "bad.vtmodel")


def test_suffix_is_added_when_missing(tmp_path):
    path = save_model(_bundle(), tmp_path / "noext")
    assert path.suffix == ".vtmodel"
    assert path.exists()
