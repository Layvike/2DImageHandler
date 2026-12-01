"""Rig behaviour: the properties a viewer would notice if they were broken."""

from __future__ import annotations

import numpy as np
import pytest

from imagehandler.core.layers import Layer
from imagehandler.core.mesh import grid_mesh
from imagehandler.core.naming import Part
from imagehandler.core.params import BY_ID, DEFS, Curve, ParameterState
from imagehandler.core.rig import auto_rig


def _layer(part: Part, rect=(20, 20, 40, 30), canvas=(96, 96)):
    x, y, w, h = rect
    rgba = np.zeros((canvas[1], canvas[0], 4), np.uint8)
    rgba[y : y + h, x : x + w] = (200, 180, 170, 255)
    layer = Layer.from_rgba(part.value, rgba, part=part)
    return layer


def _mesh(part: Part, **kwargs):
    layer = _layer(part, **kwargs)
    mesh = grid_mesh(layer, cols=4, rows=4)
    mesh.layer_name = part.value  # the rig resolves parts by layer name
    return mesh


# --- parameters ------------------------------------------------------------


def test_parameter_ranges_match_the_brief():
    expected = {
        "ParamAngleX": (-30, 30),
        "ParamAngleY": (-30, 30),
        "ParamAngleZ": (-30, 30),
        "ParamEyeLOpen": (0, 1),
        "ParamEyeROpen": (0, 1),
        "ParamEyeBallX": (-1, 1),
        "ParamEyeBallY": (-1, 1),
        "ParamBrowLY": (-1, 1),
        "ParamBrowRY": (-1, 1),
        "ParamMouthOpenY": (0, 1),
        "ParamMouthForm": (-1, 1),
        "ParamBodyAngleX": (-10, 10),
        "ParamBreath": (0, 1),
    }
    assert {d.id: (d.minimum, d.maximum) for d in DEFS} == expected
    assert set(BY_ID) == set(expected)


def test_values_are_clamped_and_unknown_ids_rejected():
    state = ParameterState()
    state["ParamAngleX"] = 999
    assert state["ParamAngleX"] == 30
    state["ParamEyeLOpen"] = -5
    assert state["ParamEyeLOpen"] == 0
    with pytest.raises(KeyError):
        state["ParamNope"] = 1


def test_smoothing_is_frame_rate_independent():
    a, b = ParameterState(), ParameterState()
    a.smoothing["ParamAngleX"] = 0.1
    b.smoothing["ParamAngleX"] = 0.1
    # 0.1 s of motion, sampled at 100 fps vs 20 fps, must land in the same place.
    for _ in range(10):
        a.smooth_towards({"ParamAngleX": 30.0}, 0.01)
    for _ in range(2):
        b.smooth_towards({"ParamAngleX": 30.0}, 0.05)
    assert a["ParamAngleX"] == pytest.approx(b["ParamAngleX"], abs=1e-6)


def test_curve_is_piecewise_linear_and_clamped():
    curve = Curve("ParamEyeBallX")
    curve.add(-1, -10)
    curve.add(0, 0)
    curve.add(1, 10)
    assert curve.evaluate(-2) == -10
    assert curve.evaluate(0) == 0
    assert curve.evaluate(0.5) == pytest.approx(5.0)
    assert curve.evaluate(2) == 10


# --- rig behaviour ---------------------------------------------------------


def test_rest_pose_is_the_neutral_parameter_state():
    mesh = _mesh(Part.HEAD_BASE)
    rig = auto_rig([mesh])
    rig.update()
    np.testing.assert_allclose(mesh.points, mesh.rest_points)


def test_head_base_does_not_move_when_the_head_turns():
    mesh = _mesh(Part.HEAD_BASE)
    rig = auto_rig([mesh])
    rig.params.set(ParamAngleX=30, ParamAngleY=30, ParamAngleZ=30)
    rig.update()
    # The master mesh is the anchor: everything else moves relative to it.
    np.testing.assert_allclose(mesh.points, mesh.rest_points)


def test_front_hair_parallaxes_more_than_the_pupil():
    hair = _mesh(Part.HAIR_FRONT)
    pupil = _mesh(Part.EYE_L_PUPIL)
    rig = auto_rig([hair, pupil])
    rig.params.set(ParamAngleX=30, ParamEyeBallX=0)
    rig.update()
    hair_shift = abs(hair.points[:, 0].mean() - hair.rest_points[:, 0].mean())
    pupil_shift = abs(pupil.points[:, 0].mean() - pupil.rest_points[:, 0].mean())
    assert hair_shift > pupil_shift > 0


def test_back_hair_moves_opposite_the_front_hair():
    back = _mesh(Part.HAIR_BACK)
    front = _mesh(Part.HAIR_FRONT)
    rig = auto_rig([back, front])
    rig.params.set(ParamAngleX=30)
    rig.update()
    back_shift = back.points[:, 0].mean() - back.rest_points[:, 0].mean()
    front_shift = front.points[:, 0].mean() - front.rest_points[:, 0].mean()
    assert back_shift < 0 < front_shift


def test_mirror_flips_lateral_motion():
    mesh = _mesh(Part.HAIR_FRONT)
    normal = auto_rig([mesh])
    normal.params.set(ParamAngleX=30)
    normal.update()
    shift = mesh.points[:, 0].mean() - mesh.rest_points[:, 0].mean()

    mirrored_mesh = _mesh(Part.HAIR_FRONT)
    mirrored = auto_rig([mirrored_mesh], mirror=True)
    mirrored.params.set(ParamAngleX=30)
    mirrored.update()
    mirror_shift = mirrored_mesh.points[:, 0].mean() - mirrored_mesh.rest_points[:, 0].mean()
    assert shift > 0 > mirror_shift


def test_pupil_stays_inside_the_eye_white_at_full_gaze():
    white = _mesh(Part.EYE_L_WHITE, rect=(20, 20, 40, 30))
    pupil = _mesh(Part.EYE_L_PUPIL, rect=(30, 26, 16, 18))
    rig = auto_rig([white, pupil])
    white_w = white.rect[2]
    for gaze in (-1.0, -0.5, 0.0, 0.5, 1.0):
        rig.params.set(ParamEyeBallX=gaze, ParamEyeBallY=0)
        rig.update()
        px = (pupil.points[:, 0].min(), pupil.points[:, 0].max())
        assert white.bounds()[0] <= px[0] and px[1] <= white.bounds()[2], gaze
    # And it actually moves.
    rig.params.set(ParamEyeBallX=1.0)
    rig.update()
    assert pupil.points[:, 0].mean() > pupil.rest_points[:, 0].mean()


def test_closing_the_lid_moves_it_down_over_the_eye():
    lid = _mesh(Part.EYE_L_LID, rect=(20, 18, 40, 14))
    rig = auto_rig([lid])
    rig.params.set(ParamEyeLOpen=1.0)
    rig.update()
    open_y = lid.points[:, 1].mean()
    rig.params.set(ParamEyeLOpen=0.0)
    rig.update()
    assert lid.points[:, 1].mean() > open_y


def test_pupil_squashes_rather_than_disappears_when_the_eye_closes():
    pupil = _mesh(Part.EYE_L_PUPIL)
    rig = auto_rig([pupil])
    rig.params.set(ParamEyeLOpen=1.0)
    rig.update()
    tall = pupil.bounds()[3] - pupil.bounds()[1]
    rig.params.set(ParamEyeLOpen=0.0)
    rig.update()
    short = pupil.bounds()[3] - pupil.bounds()[1]
    assert 0 < short < tall


def test_brows_rise_with_their_own_parameter_only():
    left = _mesh(Part.EYEBROW_L)
    right = _mesh(Part.EYEBROW_R)
    rig = auto_rig([left, right])
    rig.params.set(ParamBrowLY=1.0, ParamBrowRY=-1.0)
    rig.update()
    left_shift = left.points[:, 1].mean() - left.rest_points[:, 1].mean()
    right_shift = right.points[:, 1].mean() - right.rest_points[:, 1].mean()
    assert left_shift < 0 < right_shift  # up is negative y


def test_mouth_opens_by_separating_the_lips():
    top = _mesh(Part.MOUTH_TOP, rect=(30, 50, 30, 8))
    bottom = _mesh(Part.MOUTH_BOTTOM, rect=(30, 58, 30, 8))
    inside = _mesh(Part.MOUTH_INSIDE, rect=(30, 52, 30, 14))
    rig = auto_rig([top, bottom, inside])
    rig.params.set(ParamMouthOpenY=1.0)
    rig.update()
    top_y = top.points[:, 1].mean() - top.rest_points[:, 1].mean()
    bottom_y = bottom.points[:, 1].mean() - bottom.rest_points[:, 1].mean()
    inside_span = inside.bounds()[3] - inside.bounds()[1]
    rest_span = inside.rest_points[:, 1].max() - inside.rest_points[:, 1].min()
    assert bottom_y > 0  # lower lip drops
    assert inside_span > rest_span  # the inside stretches to fill the gap
    assert bottom_y > top_y


def test_body_sway_moves_the_shoulders_more_than_the_feet():
    body = _mesh(Part.BODY, rect=(20, 20, 50, 70))
    rig = auto_rig([body])
    rig.params.set(ParamBodyAngleX=10)
    rig.update()
    rest = body.rest_points
    # Rest-space rows: uv y 0 is the top.
    uvs = body.grid_uv
    top = uvs[:, 1] < 0.25
    bottom = uvs[:, 1] > 0.75
    top_shift = np.abs(body.points[top, 0] - rest[top, 0]).mean()
    bottom_shift = np.abs(body.points[bottom, 0] - rest[bottom, 0]).mean()
    assert top_shift > bottom_shift


def test_breathing_scales_the_body_slightly():
    body = _mesh(Part.BODY, rect=(20, 20, 50, 70))
    rig = auto_rig([body])
    rig.params.set(ParamBreath=1.0)
    rig.update()
    rest_h = body.rest_points[:, 1].max() - body.rest_points[:, 1].min()
    now_h = body.points[:, 1].max() - body.points[:, 1].min()
    assert now_h > rest_h


def test_pose_is_a_pure_function_of_parameters():
    meshes = [_mesh(p) for p in (Part.HAIR_FRONT, Part.EYE_L_PUPIL, Part.MOUTH_BOTTOM)]
    rig = auto_rig(meshes)
    rig.params.set(ParamAngleX=12, ParamEyeBallX=-0.4, ParamMouthOpenY=0.3)
    rig.update()
    first = [m.points.copy() for m in meshes]
    # Wiggle the parameters and come back: same pose, no drift.
    rig.params.set(ParamAngleX=-30, ParamMouthOpenY=1.0)
    rig.update()
    rig.params.set(ParamAngleX=12, ParamEyeBallX=-0.4, ParamMouthOpenY=0.3)
    rig.update()
    for before, mesh in zip(first, meshes):
        np.testing.assert_allclose(mesh.points, before)


def test_rig_binds_parts_by_layer_name():
    hair = _layer(Part.HAIR_FRONT)
    hair.name = "hair front 2"  # a real artist name, not a canonical one
    mesh = grid_mesh(hair, cols=3, rows=3)
    rig = auto_rig([mesh])
    assert rig.part_map["hair front 2"] is Part.HAIR_FRONT
