"""Headless smoke tests for the rig window (tool 3)."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from imagehandler.core.fixtures import build_character_layers  # noqa: E402
from imagehandler.core.params import DEFS  # noqa: E402
from imagehandler.core.psd_io import save_psd  # noqa: E402


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def character_psd(tmp_path):
    stack, _ = build_character_layers()
    return save_psd(stack, tmp_path / "character.psd")


def test_window_opens_a_psd_and_builds_every_slider(app, character_psd):
    from imagehandler.gui.tool3_rig import RigWindow

    window = RigWindow()
    window.open_psd(str(character_psd))
    assert window.model is not None
    assert set(window._sliders) == {definition.id for definition in DEFS}


def test_moving_a_slider_moves_the_model(app, character_psd):
    from imagehandler.gui.tool3_rig import RigWindow

    window = RigWindow()
    window.open_psd(str(character_psd))
    assert window.model is not None
    before = window.model.frame()
    window._sliders["ParamAngleX"].setValue(1000)  # maximum
    assert window.model.params["ParamAngleX"] == 30
    after = window.model.frame()
    assert not np.array_equal(before, after)


def test_slider_reflects_a_programmatic_parameter_change(app, character_psd):
    from imagehandler.gui.tool3_rig import RigWindow

    window = RigWindow()
    window.open_psd(str(character_psd))
    window.model.params["ParamMouthOpenY"] = 0.75
    window._sync_sliders()
    value = window._sliders["ParamMouthOpenY"].value()
    assert 700 <= value <= 800


def test_reset_returns_sliders_and_model_to_neutral(app, character_psd):
    from imagehandler.gui.tool3_rig import RigWindow

    window = RigWindow()
    window.open_psd(str(character_psd))
    window._sliders["ParamAngleX"].setValue(1000)
    window.reset_pose()
    assert window._sliders["ParamAngleX"].value() == 500  # midpoint of -30..30
    assert window.model.params["ParamAngleX"] == 0


def test_save_and_reopen_a_vtmodel(app, character_psd, tmp_path):
    from imagehandler.gui.tool3_rig import RigWindow

    window = RigWindow()
    window.open_psd(str(character_psd))
    path = tmp_path / "character.vtmodel"
    window.save_model(str(path))
    assert path.exists()

    other = RigWindow()
    other.open_model(str(path))
    assert other.model is not None
    assert len(other.model.meshes) == 17


def test_physics_can_be_switched_off(app, character_psd):
    from imagehandler.gui.tool3_rig import RigWindow

    window = RigWindow()
    window.open_psd(str(character_psd))
    window.physics_box.setChecked(False)
    assert window.model.physics_enabled is False


def test_bad_file_reports_instead_of_crashing(app, tmp_path, monkeypatch):
    from imagehandler.gui import tool3_rig

    monkeypatch.setattr(tool3_rig.QMessageBox, "critical", lambda *a, **k: None)
    window = tool3_rig.RigWindow()
    broken = tmp_path / "broken.psd"
    broken.write_bytes(b"not a psd")
    window.open_psd(str(broken))
    assert window.model is None
