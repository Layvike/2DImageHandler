"""The one-click launcher: entry point, icon and shortcut generator."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from imagehandler.make_icon import SIZES, render, save_icon


@pytest.fixture(scope="session")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_icon_renders_at_every_required_size():
    for size in SIZES:
        image = render(size)
        assert image.shape == (size, size, 4)
        assert image.dtype == np.uint8
        # Corners are rounded away; the middle is painted.
        assert image[0, 0, 3] == 0
        assert image[size // 2, size // 2, 3] > 200


def test_small_icon_uses_the_simplified_design():
    """At 16 px the detailed face collapses into a blob of hair.

    The small variant must still read as a face: two clearly dark eyes on
    either side of a light head. Measured at the known eye pixels rather than
    by eyeballing, so a future proportion change fails loudly.
    """
    tiny = render(16)
    # Robust to sub-pixel placement: assert each eye *contains* dark pixels and
    # the head between them stays light, rather than averaging a fixed window.
    left_eye = tiny[8:10, 4:8, 0].min()
    right_eye = tiny[8:10, 8:12, 0].min()
    assert left_eye < 80, f"left eye is not dark enough ({left_eye})"
    assert right_eye < 80, f"right eye is not dark enough ({right_eye})"
    # The head between them is light, so the face is not one dark mass.
    assert tiny[8, 7, 0] > 150 and tiny[8, 8, 0] > 150


def test_icon_has_visible_colour_not_just_shape():
    image = render(64)
    opaque = image[image[..., 3] > 200]
    assert opaque.size > 0
    assert float(opaque[:, :3].std()) > 10, "icon is a flat blob"


def test_save_icon_writes_a_multi_size_ico(tmp_path):
    from PIL import Image

    path = save_icon(tmp_path / "icon.ico")
    assert path.exists()
    with Image.open(path) as image:
        assert image.format == "ICO"
        assert (32, 32) in image.info.get("sizes", set())


def test_app_module_imports_without_starting_qt():
    """Importing the entry point must not create an application or a window."""
    import importlib

    module = importlib.import_module("imagehandler.app")
    assert callable(module.main)


def test_drop_routes_each_file_type_to_the_right_tool():
    from imagehandler.gui.hub import tool_for_path

    assert tool_for_path("art.psd") == "layers"
    assert tool_for_path("ART.PSD") == "layers"
    assert tool_for_path("photo.png") == "extract"
    assert tool_for_path("photo.JPG") == "extract"
    assert tool_for_path("character.vtmodel") == "rig"
    assert tool_for_path("notes.txt") is None
    assert tool_for_path("noext") is None


def test_hub_opens_a_dropped_psd_in_the_layer_window(app, tmp_path):
    from imagehandler.core.fixtures import build_character_layers
    from imagehandler.core.psd_io import save_psd
    from imagehandler.gui.hub import HubWindow

    stack, _ = build_character_layers()
    path = save_psd(stack, tmp_path / "dropped.psd")
    hub = HubWindow()
    window = hub.open_path(str(path))
    assert window is not None
    assert window.assembly is not None
    assert len(window.assembly.layers) == 17


def test_hub_opens_a_dropped_image_in_the_extract_window(app, tmp_path):
    from imagehandler.core.fixtures import write_demo_scene
    from imagehandler.gui.hub import HubWindow

    path = write_demo_scene(tmp_path / "scene.png", canvas=(160, 200))
    hub = HubWindow()
    window = hub.open_path(str(path))
    assert window is not None
    assert window.canvas.doc is not None


def test_hub_reports_an_unknown_file_instead_of_crashing(app):
    from imagehandler.gui.hub import HubWindow

    hub = HubWindow()
    assert hub.open_path("something.txt") is None
    assert "Don't know how to open" in hub.hint.text


def test_shortcut_generator_reports_a_missing_environment(tmp_path):
    from imagehandler.make_shortcut import create_shortcut

    with pytest.raises(FileNotFoundError, match="environment"):
        create_shortcut(tmp_path / "x", root=tmp_path)  # no .venv inside tmp_path


@pytest.mark.skipif(sys.platform != "win32", reason="Windows shortcuts only")
def test_shortcut_points_at_the_app(tmp_path, monkeypatch):
    import subprocess

    from imagehandler import make_shortcut

    root = make_shortcut.project_root()
    if not (root / ".venv" / "Scripts" / "pythonw.exe").exists():
        pytest.skip("no virtual environment in this checkout")

    link = make_shortcut.create_shortcut(tmp_path / "Test App", root=root)
    assert link.suffix == ".lnk" and link.exists()

    ps = (
        "$w = New-Object -ComObject WScript.Shell; "
        f"$s = $w.CreateShortcut('{link}'); "
        "Write-Output $s.TargetPath; Write-Output $s.Arguments; Write-Output $s.WorkingDirectory"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
        capture_output=True,
        text=True,
    )
    target, arguments, working = result.stdout.strip().splitlines()
    assert target.lower().endswith("pythonw.exe")
    assert arguments == "-m imagehandler.app"
    assert Path(working) == root
