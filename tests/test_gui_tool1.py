"""Headless smoke tests for the Qt GUIs.

Qt runs with the ``offscreen`` platform plugin, so these exercise the real
widgets (document loading, canvas painting, wand, export) without a display.
Skipped automatically when PySide6 is not installed.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def flat_scene():
    """A 64x64 image: flat background with a 32x32 subject square."""
    img = np.full((64, 64, 3), 240, np.uint8)
    img[16:48, 16:48] = (60, 60, 160)
    alpha = np.full((64, 64), 255, np.uint8)
    return np.dstack([img, alpha])


def test_extract_window_loads_and_exports(app, flat_scene, tmp_path):
    from imagehandler.gui.tool1_extract import Document, ExtractWindow

    window = ExtractWindow()
    window.canvas.set_document(Document.from_rgba(flat_scene))
    window.canvas.select_subject()
    assert 0.2 < window.canvas.doc.mask.mean() < 0.3

    out = window.canvas.export_rgba()
    assert out.shape == (64, 64, 4)
    assert out[32, 32, 3] == 255
    assert out[0, 0, 3] == 0

    path = tmp_path / "cutout.png"
    window.save_png(str(path))
    assert path.exists()


def test_canvas_wand_drag_unions_regions(app, flat_scene):
    from imagehandler.gui.tool1_extract import Document, ExtractWindow

    window = ExtractWindow()
    doc = Document.from_rgba(flat_scene)
    window.canvas.set_document(doc)
    window.canvas._apply_wand([(2, 2)])
    background_area = int(doc.mask.sum())
    window.canvas._apply_wand([(32, 32)])
    subject_area = int(doc.mask.sum())
    assert background_area == 64 * 64 - 32 * 32
    assert subject_area == 32 * 32


def test_brush_and_eraser_edit_the_mask(app, flat_scene):
    from imagehandler.gui.tool1_extract import Document, ExtractWindow

    window = ExtractWindow()
    doc = Document.from_rgba(flat_scene)
    window.canvas.set_document(doc)
    window.canvas.tool = "brush"
    window.canvas.brush_radius = 5
    window.canvas._paint((32, 32))
    assert doc.mask[32, 32]
    window.canvas.tool = "eraser"
    window.canvas._paint((32, 32))
    assert not doc.mask[32, 32]


def test_open_image_accepts_png(app, tmp_path, flat_scene):
    from PIL import Image

    from imagehandler.gui.tool1_extract import ExtractWindow

    path = tmp_path / "art.png"
    Image.fromarray(flat_scene, "RGBA").save(path)
    window = ExtractWindow()
    window.open_image(str(path))
    assert window.canvas.doc is not None
    assert window.canvas.doc.size == (64, 64)


def test_open_image_accepts_psd(app, tmp_path):
    from imagehandler.core.fixtures import build_character_layers
    from imagehandler.core.psd_io import save_psd
    from imagehandler.gui.tool1_extract import ExtractWindow

    stack, _ = build_character_layers()
    path = save_psd(stack, tmp_path / "char.psd")
    window = ExtractWindow()
    window.open_image(str(path))
    assert window.canvas.doc is not None
    assert window.canvas.doc.size == stack.size
