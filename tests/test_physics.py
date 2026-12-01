"""Physics behaviour: follows the head, settles, and never explodes."""

from __future__ import annotations

import numpy as np
import pytest

from imagehandler.core.mesh import grid_mesh
from imagehandler.core.naming import Part
from imagehandler.core.physics import ChainSettings, Physics
from tests.test_rig import _mesh


def test_physics_binds_to_layers_with_artist_names():
    """Regression: binding by layer name gave *no* chains on real PSDs.

    Real layers are called "hair front 2", not "Hair_Front". Physics must be
    told each layer's resolved part, or hair simply never moves.
    """
    from imagehandler.core.fixtures import MESSY_NAMES, build_character_layers
    from imagehandler.core.mesh import grid_mesh
    from imagehandler.core.naming import Part
    from imagehandler.core.physics import Physics

    stack, _ = build_character_layers(MESSY_NAMES)
    meshes = [grid_mesh(layer, density=0.2) for layer in stack.layers if layer.bbox]
    parts = {layer.name: layer.part for layer in stack.layers}

    physics = Physics()
    physics.bind(meshes, parts=parts)
    assert physics.chains, "no chains bound for artist-style layer names"
    assert MESSY_NAMES["Hair_Front"] in physics.chains
    assert MESSY_NAMES["Hair_Back"] in physics.chains
    assert MESSY_NAMES["Beard"] in physics.chains
    # And it really animates.
    name = MESSY_NAMES["Hair_Front"]
    anchor = physics.chains[name].rest[0].copy()
    for _ in range(10):
        physics.step(1 / 60, {name: anchor + np.array([8.0, 0.0], np.float32)})
    assert float(np.abs(physics.offsets(name)).max()) > 1.0


def test_physics_without_a_part_map_does_not_crash():
    """Callers that pass only meshes still work, via name classification."""
    from imagehandler.core.physics import Physics

    hair = _mesh(Part.HAIR_FRONT)  # named "Hair_Front", so classification finds it
    physics = Physics()
    physics.bind([hair])
    assert "Hair_Front" in physics.chains
    meshes = [_mesh(Part.HAIR_FRONT), _mesh(Part.HEAD_BASE), _mesh(Part.BEARD)]
    physics = Physics()
    physics.bind(meshes)
    assert set(physics.chains) == {"Hair_Front", "Beard"}


def test_only_hair_and_beard_get_chains():
    meshes = [_mesh(Part.HAIR_FRONT), _mesh(Part.HEAD_BASE), _mesh(Part.BEARD)]
    physics = Physics()
    physics.bind(meshes)
    assert set(physics.chains) == {"Hair_Front", "Beard"}


def test_chain_starts_at_rest():
    hair = _mesh(Part.HAIR_FRONT)
    physics = Physics()
    physics.bind([hair])
    np.testing.assert_allclose(physics.offsets("Hair_Front"), 0.0)


def test_chain_follows_a_moving_anchor():
    hair = _mesh(Part.HAIR_FRONT)
    physics = Physics()
    physics.bind([hair])
    anchor = physics.chains["Hair_Front"].rest[0].copy()
    # Swing the anchor to the right over 10 frames.
    for _ in range(10):
        anchor = anchor + np.array([6.0, 0.0], np.float32)
        physics.step(1 / 60, {"Hair_Front": anchor})
    offset = physics.offsets("Hair_Front")
    assert offset[:, 0].mean() > 5.0  # the tail is being dragged along


def test_chain_settles_back_to_rest_after_the_anchor_stops():
    hair = _mesh(Part.HAIR_FRONT)
    physics = Physics()
    physics.bind([hair])
    rest_anchor = physics.chains["Hair_Front"].rest[0].copy()
    for _ in range(10):
        physics.step(1 / 60, {"Hair_Front": rest_anchor + np.array([20.0, 0.0], np.float32)})
    # Now hold still for a second and a half.
    for _ in range(90):
        physics.step(1 / 60, {"Hair_Front": rest_anchor})
    residual = np.abs(physics.offsets("Hair_Front")[1:]).max()
    assert residual < 2.0, residual


def test_simulation_is_stable_at_a_low_frame_rate():
    hair = _mesh(Part.HAIR_FRONT)
    physics = Physics()
    physics.bind([hair])
    anchor = physics.chains["Hair_Front"].rest[0].copy()
    # 10 fps with big alternating swings is the worst case a cheap tracker gives.
    for frame in range(200):
        direction = 1.0 if frame % 20 < 10 else -1.0
        anchor = anchor + np.array([direction * 30.0, 0.0], np.float32)
        physics.step(0.1, {"Hair_Front": anchor})
        values = physics.chains["Hair_Front"].positions
        assert np.isfinite(values).all(), "physics produced NaN/inf"
        assert np.abs(values).max() < 1e4, "physics diverged"


def test_more_damping_means_less_oscillation():
    # Each engine gets its own mesh: a Physics mutates the meshes it binds, so
    # sharing one would make the two engines fight over the same points.
    lively_mesh = _mesh(Part.HAIR_FRONT)
    calm_mesh = _mesh(Part.HAIR_FRONT)
    lively = Physics(ChainSettings(damping=1.0))
    calm = Physics(ChainSettings(damping=40.0))
    lively.bind([lively_mesh])
    calm.bind([calm_mesh])
    anchor = lively.chains["Hair_Front"].rest[0].copy()
    for _ in range(8):
        for engine in (lively, calm):
            engine.step(1 / 60, {"Hair_Front": anchor + np.array([15.0, 0.0], np.float32)})
    for writer in (lively, calm):
        writer.step(1 / 60, {"Hair_Front": anchor})  # release
    for _ in range(6):
        for engine in (lively, calm):
            engine.step(1 / 60, {"Hair_Front": anchor})
    assert np.abs(calm.offsets("Hair_Front")).max() < np.abs(lively.offsets("Hair_Front")).max()


def test_apply_moves_the_tail_more_than_the_root():
    hair = _mesh(Part.HAIR_FRONT)
    physics = Physics()
    physics.bind([hair])
    anchor = physics.chains["Hair_Front"].rest[0].copy()
    for _ in range(12):
        anchor = anchor + np.array([5.0, 0.0], np.float32)
        physics.step(1 / 60, {"Hair_Front": anchor})
    before = hair.points.copy()
    physics.apply([hair])
    uvs = hair.grid_uv
    top_shift = np.abs(hair.points[uvs[:, 1] < 0.25, 0] - before[uvs[:, 1] < 0.25, 0]).mean()
    bottom_shift = np.abs(hair.points[uvs[:, 1] > 0.75, 0] - before[uvs[:, 1] > 0.75, 0]).mean()
    assert bottom_shift > top_shift


def test_reset_returns_chains_to_rest():
    hair = _mesh(Part.HAIR_FRONT)
    physics = Physics()
    physics.bind([hair])
    anchor = physics.chains["Hair_Front"].rest[0].copy()
    for _ in range(10):
        anchor = anchor + np.array([8.0, 0.0], np.float32)
        physics.step(1 / 60, {"Hair_Front": anchor})
    physics.reset()
    np.testing.assert_allclose(physics.offsets("Hair_Front"), 0.0)
