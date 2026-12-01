"""A rigged model driven by parameters: the live pipeline, without Qt."""

from __future__ import annotations

import numpy as np
import pytest

from imagehandler.core.fixtures import build_character_layers
from imagehandler.core.live import LiveModel
from imagehandler.core.naming import Part
from imagehandler.core.params import DEFS
from imagehandler.core.project import load_model, save_model


@pytest.fixture()
def model():
    stack, _ = build_character_layers()
    return LiveModel.from_stack(stack, name="test", density=0.05)


def test_model_has_a_mesh_per_visible_layer(model):
    assert len(model.meshes) == 17
    assert len(model.renderer.items) == 17
    assert [m.layer_name for m in model.meshes] == [layer.name for layer in model.layers]


def test_neutral_pose_renders_the_character(model):
    pixels = model.frame()
    assert pixels.shape == (320, 256, 4)
    coverage = (pixels[..., 3] > 0).mean()
    assert 0.2 < coverage < 0.9


def test_parameters_move_the_picture(model):
    before = model.step(dt=0.0)
    model.params.set(ParamAngleX=30, ParamMouthOpenY=1.0, ParamEyeLOpen=0.0)
    after = model.step(dt=0.0)
    changed = np.abs(after.astype(int) - before.astype(int)).mean()
    assert changed > 0.5, "turning the head and closing an eye did not change the frame"


def test_zero_dt_keeps_the_pose_stable(model):
    model.params.set(ParamAngleX=15)
    first = model.step(dt=0.0)
    for _ in range(5):
        again = model.step(dt=0.0)
    np.testing.assert_array_equal(first, again)


def test_physics_only_animates_hair_and_beard(model):
    chains = set(model.physics.chains)
    expected = {
        layer.name
        for layer in model.layers
        if layer.part in (Part.HAIR_FRONT, Part.HAIR_FRONT_ACCENT, Part.HAIR_BACK, Part.BEARD)
    }
    assert chains == expected
    assert "Head_Base" not in chains


def test_physics_settles_when_the_head_returns_to_neutral(model):
    model.params.set(ParamAngleX=30)
    for _ in range(30):
        model.step(dt=1 / 60)
    turned = max(float(np.abs(model.physics.offsets(name)).max()) for name in model.physics.chains)
    assert turned > 1.0, "the hair should swing when the head turns"

    # While the head stays turned the hair stays swung (that is correct); it is
    # returning to neutral that must bring it back to rest, without oscillation.
    model.params.set(ParamAngleX=0)
    for _ in range(120):
        model.step(dt=1 / 60)
    residual = max(float(np.abs(model.physics.offsets(name)).max()) for name in model.physics.chains)
    assert residual < 1.0, residual


def test_disabling_physics_leaves_the_rig_pose_intact(model):
    model.physics_enabled = False
    model.params.set(ParamAngleX=20)
    model.step(dt=1 / 60)
    for name in model.physics.chains:
        np.testing.assert_allclose(model.physics.offsets(name), 0.0)


def test_reset_returns_to_the_neutral_pose(model):
    model.params.set(ParamAngleX=30, ParamMouthOpenY=1.0)
    model.step(dt=1 / 60)
    model.reset()
    neutral = dict(model.params.snapshot())
    assert all(neutral[d.id] == d.default for d in DEFS)


def test_model_survives_a_save_and_load_cycle(model, tmp_path):
    model.params.set(ParamAngleX=12)
    model.step(dt=0.0)
    path = save_model(model.to_bundle(), tmp_path / "live.vtmodel")
    reloaded = LiveModel.from_bundle(load_model(path))

    assert reloaded.name == model.name
    assert reloaded.size == model.size
    assert [m.layer_name for m in reloaded.meshes] == [m.layer_name for m in model.meshes]
    # And it renders.
    pixels = reloaded.step(dt=0.0)
    assert (pixels[..., 3] > 0).any()


def test_every_parameter_moves_its_own_layers(model):
    """Each parameter must change the geometry of the parts it claims to drive.

    Measured on mesh points rather than rendered pixels: in flat test art an
    eyelid sliding over an identical white eye changes nothing on screen, so a
    pixel diff would wrongly call that parameter dead.
    """
    def geometry() -> np.ndarray:
        return np.concatenate([m.points.ravel() for m in model.meshes])

    model.reset()
    baseline = geometry()
    for definition in DEFS:
        model.reset()
        value = definition.maximum if definition.default != definition.maximum else definition.minimum
        model.params[definition.id] = value
        model.rig.update()  # rig only: no physics noise in the measurement
        assert not np.array_equal(geometry(), baseline), f"{definition.id} moved nothing"
    model.reset()


def test_step_uses_wall_clock_when_dt_is_none(model):
    model.params.set(ParamAngleX=30)
    first = model.step()
    second = model.step()
    assert first.shape == second.shape
