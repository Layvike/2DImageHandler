"""Tracking wired into the rig window, with a fake camera (no hardware needed)."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from imagehandler.core.fixtures import build_character_layers  # noqa: E402
from imagehandler.core.psd_io import save_psd  # noqa: E402
from imagehandler.core.tracker import FaceMapper, FaceObservation  # noqa: E402


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def window(app, tmp_path):
    from imagehandler.gui.tool3_rig import RigWindow

    stack, _ = build_character_layers()
    path = save_psd(stack, tmp_path / "character.psd")
    rig = RigWindow()
    rig.open_psd(str(path))
    return rig


class FakeTracker:
    """Stands in for WebcamTracker: returns whatever observation it is given."""

    def __init__(self, observation: FaceObservation | None = None) -> None:
        self.observation = observation or FaceObservation(found=True)
        self.closed = False

    def read(self, **_kwargs):
        return self.observation

    def close(self) -> None:
        self.closed = True


def test_head_turn_reaches_the_model(window):
    window.tracker = FakeTracker(FaceObservation(found=True, yaw=12.0, jaw_open=0.5))
    window.mapper = FaceMapper()
    window._track_once()
    assert window.model.params["ParamAngleX"] == pytest.approx(12.0, abs=0.5)
    assert window.model.params["ParamMouthOpenY"] > 0.3


def test_calibration_zeroes_the_current_pose(window):
    resting = FaceObservation(found=True, yaw=9.0, brow_l=0.3)
    window.tracker = FakeTracker(resting)
    window.mapper = FaceMapper()
    window._track_once()
    assert window.model.params["ParamAngleX"] == pytest.approx(9.0, abs=0.5)

    window.calibrate()
    window._track_once()
    assert window.model.params["ParamAngleX"] == pytest.approx(0.0, abs=0.5)
    assert window.model.params["ParamBrowLY"] == pytest.approx(0.0, abs=0.5)


def test_calibration_without_a_face_is_reported(window):
    window.tracker = FakeTracker(FaceObservation(found=False))
    window.mapper = FaceMapper()
    window.calibrate()
    assert "no face" in window.statusBar().currentMessage().lower()
    assert window.mapper.calibrated is False


def test_losing_the_face_holds_the_pose_instead_of_resetting(window):
    window.tracker = FakeTracker(FaceObservation(found=True, yaw=15.0))
    window.mapper = FaceMapper()
    window._track_once()
    held = window.model.params["ParamAngleX"]
    assert held > 5

    window.tracker.observation = FaceObservation(found=False)
    window._track_once()
    assert window.model.params["ParamAngleX"] == pytest.approx(held)
    assert "face lost" in window.statusBar().currentMessage().lower()


def test_camera_button_reports_failure_without_raising(window, monkeypatch):
    from imagehandler.core import tracker as tracker_module

    def failing_open(self) -> bool:
        self.last_error = "camera 0 could not be opened"
        return False

    monkeypatch.setattr(tracker_module.WebcamTracker, "open", failing_open)
    window.camera_button.setChecked(True)
    assert window.statusBar().currentMessage() == "camera 0 could not be opened"
    assert window.tracker is None
    assert window.camera_button.isChecked() is False


def test_audio_button_reports_failure_without_raising(window, monkeypatch):
    from imagehandler.core import audio as audio_module

    def failing_open(self) -> bool:
        self.last_error = "microphone could not be opened"
        return False

    monkeypatch.setattr(audio_module.Microphone, "open", failing_open)
    window.audio_button.setChecked(True)
    assert "microphone" in window.statusBar().currentMessage().lower()
    assert window.audio is None


def test_audio_lip_sync_raises_the_mouth_without_lowering_it(window):
    window.model.params["ParamMouthOpenY"] = 0.2
    window.model.apply_audio(0.8)
    assert window.model.params["ParamMouthOpenY"] == pytest.approx(0.8)
    window.model.apply_audio(0.1)  # a quiet block must not clamp it shut
    assert window.model.params["ParamMouthOpenY"] == pytest.approx(0.8)


def test_output_mode_changes_how_the_frame_is_composited(window):
    from imagehandler.core.output import composite_for_output

    window.output_combo.setCurrentIndex(1)  # chroma
    assert window._output.background == "chroma"
    frame = window.model.frame()
    flattened = composite_for_output(frame, window._output)
    assert flattened[..., 3].min() == 255
    assert tuple(flattened[0, 0, :3]) == (0, 255, 0)


def test_closing_the_window_stops_the_camera(window):
    tracker = FakeTracker()
    window.tracker = tracker
    window.close()
    assert tracker.closed is True
    assert not window._tracking_timer.isActive()
