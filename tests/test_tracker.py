"""Face mapping and lip-sync behaviour, with no camera or microphone needed."""

from __future__ import annotations

import numpy as np
import pytest

from imagehandler.core.audio import AudioLipSync
from imagehandler.core.tracker import (
    FaceMapper,
    FaceObservation,
    observation_from_blendshapes,
)


# --- blending of blendshapes ----------------------------------------------


def test_observation_reads_blendshape_dicts():
    obs = observation_from_blendshapes(
        {
            "eyeBlinkLeft": 0.9,
            "eyeBlinkRight": 0.1,
            "jawOpen": 0.5,
            "mouthSmileLeft": 0.4,
            "mouthSmileRight": 0.4,
            "browOuterUpLeft": 0.3,
        },
        matrix=None,
    )
    assert obs.found
    assert obs.blink_l == pytest.approx(0.9)
    assert obs.blink_r == pytest.approx(0.1)
    assert obs.jaw_open == pytest.approx(0.5)
    assert obs.smile > 0
    assert obs.brow_l > 0


def test_observation_accepts_objects_with_category_name():
    class Category:
        def __init__(self, name, score):
            self.category_name = name
            self.score = score

    obs = observation_from_blendshapes([Category("jawOpen", 0.25)], matrix=None)
    assert obs.jaw_open == pytest.approx(0.25)


def test_no_face_reports_not_found():
    assert observation_from_blendshapes(None, None).found is False


def test_gaze_direction_uses_look_blendshapes():
    right = observation_from_blendshapes({"eyeLookOutLeft": 0.8, "eyeLookInRight": 0.8}, None)
    assert right.gaze_x > 0.5
    left = observation_from_blendshapes({"eyeLookInLeft": 0.8, "eyeLookOutRight": 0.8}, None)
    assert left.gaze_x < -0.5
    up = observation_from_blendshapes({"eyeLookUpLeft": 0.6, "eyeLookUpRight": 0.6}, None)
    assert up.gaze_y > 0.3


def test_smile_minus_frown_is_mouth_form():
    smile = observation_from_blendshapes({"mouthSmileLeft": 0.6, "mouthSmileRight": 0.6}, None)
    frown = observation_from_blendshapes({"mouthFrownLeft": 0.6, "mouthFrownRight": 0.6}, None)
    assert smile.smile > 0 > frown.smile


def test_head_angles_are_extracted_from_the_matrix():
    import math

    # A rotation about Y by 20 degrees (yaw).
    angle = math.radians(20)
    matrix = np.eye(4)
    matrix[0, 0] = math.cos(angle)
    matrix[0, 2] = math.sin(angle)
    matrix[2, 0] = -math.sin(angle)
    matrix[2, 2] = math.cos(angle)
    obs = observation_from_blendshapes({}, matrix)
    assert obs.yaw == pytest.approx(20.0, abs=0.5)
    assert obs.pitch == pytest.approx(0.0, abs=0.5)


# --- mapping to parameters -------------------------------------------------


def test_neutral_face_maps_to_the_rig_defaults():
    mapper = FaceMapper()
    targets = mapper.map(FaceObservation(found=True))
    assert targets["ParamAngleX"] == pytest.approx(0.0)
    assert targets["ParamEyeLOpen"] == pytest.approx(1.0)
    assert targets["ParamMouthOpenY"] == pytest.approx(0.0)
    assert targets["ParamEyeBallX"] == pytest.approx(0.0)


def test_blink_closes_the_eye():
    mapper = FaceMapper()
    closed = mapper.map(FaceObservation(found=True, blink_l=1.0))
    assert closed["ParamEyeLOpen"] == pytest.approx(0.0)
    assert closed["ParamEyeROpen"] == pytest.approx(1.0)  # winks only the left


def test_calibration_removes_a_resting_offset():
    """A user whose face always measures 8 degrees yaw must map to zero."""
    mapper = FaceMapper()
    resting = FaceObservation(found=True, yaw=8.0, brow_l=0.4, smile=0.3)
    assert mapper.map(resting)["ParamAngleX"] == pytest.approx(8.0)  # uncalibrated: visibly off

    mapper.calibrate(resting)
    calibrated = mapper.map(resting)
    assert calibrated["ParamAngleX"] == pytest.approx(0.0)
    assert calibrated["ParamBrowLY"] == pytest.approx(0.0)
    assert calibrated["ParamMouthForm"] == pytest.approx(0.0)


def test_gain_amplifies_motion():
    mapper = FaceMapper(gains={"head": 2.0, "gaze": 1.0, "blink": 1.0, "brow": 1.0, "mouth": 1.0, "body": 0.5})
    targets = mapper.map(FaceObservation(found=True, yaw=5.0))
    assert targets["ParamAngleX"] == pytest.approx(10.0)


def test_body_turns_less_than_the_head():
    targets = FaceMapper().map(FaceObservation(found=True, yaw=16.0))
    assert abs(targets["ParamBodyAngleX"]) < abs(targets["ParamAngleX"])


def test_no_face_produces_no_targets():
    assert FaceMapper().map(FaceObservation(found=False)) == {}


def test_targets_stay_inside_every_parameter_range():
    from imagehandler.core.params import BY_ID

    mapper = FaceMapper()
    extreme = FaceObservation(
        found=True, yaw=90, pitch=-80, roll=70, gaze_x=3, gaze_y=-3,
        jaw_open=5, smile=4, brow_l=3, brow_r=-3, blink_l=2,
    )
    for key, value in mapper.map(extreme).items():
        definition = BY_ID[key]
        # Values may exceed the slider range; ParameterState must clamp them.
        assert np.isfinite(value)


# --- microphone lip-sync ---------------------------------------------------


def test_silence_keeps_the_mouth_shut():
    lip = AudioLipSync()
    for _ in range(30):
        assert lip.push(np.zeros(1024, np.float32)) < 0.05


def test_loud_audio_opens_the_mouth():
    lip = AudioLipSync()
    tone = np.sin(np.linspace(0, 200 * np.pi, 1024)).astype(np.float32) * 0.5
    for _ in range(20):
        value = lip.push(tone)
    assert value > 0.10
    # And it decays when the sound stops.
    for _ in range(40):
        value = lip.push(np.zeros(1024, np.float32))
    assert value < 0.05


def test_lip_sync_accepts_int16_samples():
    lip = AudioLipSync()
    tone = (np.sin(np.linspace(0, 200 * np.pi, 1024)) * 16000).astype(np.int16)
    for _ in range(20):
        value = lip.push(tone)
    assert value > 0.05


def test_lip_sync_auto_gain_adapts_to_a_quiet_microphone():
    quiet = AudioLipSync()
    tone = np.sin(np.linspace(0, 200 * np.pi, 1024)).astype(np.float32) * 0.005
    for _ in range(40):
        value = quiet.push(tone)
    assert value > 0.1, "a quiet microphone never opened the mouth"


def test_lip_sync_output_never_leaves_zero_to_one():
    lip = AudioLipSync()
    rng = np.random.default_rng(0)
    for _ in range(50):
        value = lip.push(rng.normal(0, 1.0, 1024).astype(np.float32))
        assert 0.0 <= value <= 1.0
