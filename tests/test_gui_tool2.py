"""Headless smoke tests for tool 2 and the tool 1 -> tool 2 hand-off."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from imagehandler.core.fixtures import build_character_layers  # noqa: E402
from imagehandler.core.naming import Part  # noqa: E402
from imagehandler.core.psd_io import load_psd, save_psd  # noqa: E402


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def scene_png(tmp_path):
    from imagehandler.core.fixtures import write_demo_scene

    return write_demo_scene(tmp_path / "scene.png")


@pytest.fixture()
def character_psd(tmp_path):
    stack, _ = build_character_layers()
    return save_psd(stack, tmp_path / "character.psd")


def test_layers_window_opens_a_psd_and_lists_top_first(app, character_psd):
    from imagehandler.gui.tool2_layers import LayersWindow

    window = LayersWindow()
    window.open_file(str(character_psd))
    assert window.assembly is not None
    assert len(window.assembly.layers) == 17
    # Rows are top-first: row 0 is the last layer in the bottom-up assembly.
    assert window.list.topLevelItem(0).data(0, 0x0100) is window.assembly.layers[-1]
    assert window.list.topLevelItem(16).data(0, 0x0100) is window.assembly.layers[0]
    # The list shows names in the same order as the assembly, reversed.
    rows = [window.list.topLevelItem(i).text(0) for i in range(17)]
    assert rows == [layer.name for layer in reversed(window.assembly.layers)]


def test_part_dropdown_reassigns_a_layer(app, character_psd):
    from imagehandler.gui.tool2_layers import PART_CHOICES, LayersWindow

    window = LayersWindow()
    window.open_file(str(character_psd))
    layer = window.assembly.layers[-1]
    window._part_changed(layer, Part.OTHER)
    assert layer.part is Part.OTHER
    window._part_changed(layer, Part.HAIR_FRONT)
    assert layer.part is Part.HAIR_FRONT
    assert Part.HAIR_FRONT in PART_CHOICES


def test_apply_natural_order_puts_layers_in_visual_order(app):
    from imagehandler.core.assembly import Assembly
    from imagehandler.core.layers import Layer
    from imagehandler.core.ordering import visual_rank
    from imagehandler.gui.tool2_layers import LayersWindow

    head = np.zeros((32, 32, 4), np.uint8)
    head[8:24, 8:24] = (250, 220, 200, 255)
    hair = np.zeros((32, 32, 4), np.uint8)
    hair[0:16, 0:32] = (80, 50, 200, 255)
    assembly = Assembly(
        (32, 32),
        [Layer.from_rgba("Hair_Front", hair), Layer.from_rgba("Head_Base", head)],
    )
    window = LayersWindow()
    window._set_assembly(assembly, auto_order=False)  # keep the wrong order
    assert window.assembly.layers[0].part is Part.HAIR_FRONT  # hair at the bottom

    window.apply_order("labels")
    ranks = [visual_rank(layer.part) for layer in window.assembly.layers]
    # Bottom-up: rank must decrease towards the top of the stack.
    assert ranks == sorted(ranks, reverse=True)
    assert window.assembly.layers[-1].part is Part.HAIR_FRONT


def test_trim_updates_the_list_and_keeps_the_image(app, character_psd):
    from imagehandler.gui.tool2_layers import LayersWindow

    window = LayersWindow()
    window.open_file(str(character_psd))
    before = window.assembly.composite().astype(np.int16)
    window.trim()
    after = window.assembly.composite().astype(np.int16)
    assert np.abs(after - before).mean() < 0.5
    assert "trimmed" in window.statusBar().currentMessage()


def test_export_writes_a_psd_that_reloads(app, character_psd, tmp_path):
    from imagehandler.gui.tool2_layers import LayersWindow

    window = LayersWindow()
    window.open_file(str(character_psd))
    window.apply_order("labels")
    window.trim()
    out = tmp_path / "export.psd"
    window.export_psd(str(out))
    assert out.exists()
    reloaded = load_psd(out)
    assert len(reloaded) == 17
    assert [layer.name for layer in reloaded] == [layer.name for layer in window.assembly.layers]


def test_tool1_sends_a_cutout_into_the_layers_window(app, scene_png, monkeypatch):
    from imagehandler.gui import tool1_extract, tool2_layers

    created = {}

    def fake_window():
        created["window"] = tool2_layers.LayersWindow()
        return created["window"]

    # Route tool 1's module-level single window to a fresh one for this test.
    monkeypatch.setattr(tool1_extract, "layers_window", fake_window)

    extract = tool1_extract.ExtractWindow()
    extract.open_image(str(scene_png))
    extract.canvas.select_subject()
    extract.send_onwards()

    window = created["window"]
    assert window.assembly is not None
    assert len(window.assembly.layers) == 1
    layer = window.assembly.layers[0]
    assert layer.name == "scene"
    assert layer.bbox is not None
    assert int((layer.img[..., 3] > 0).sum()) > 1000


def test_add_cutout_to_an_existing_document(app, character_psd, scene_png):
    from imagehandler.gui.tool2_layers import LayersWindow

    window = LayersWindow()
    window.open_file(str(character_psd))
    window.add_cutout(str(scene_png))
    # A differently sized cut-out is reported rather than silently mis-placed,
    # and the size note is not swallowed by the "added" message.
    message = window.statusBar().currentMessage()
    assert "placed at the top-left" in message, message
    assert len(window.assembly.layers) == 18


def test_opening_a_plain_image_makes_one_layer(app, tmp_path):
    """Regression: this raised AttributeError on ``rgba_composite``.

    Tool 2 can open a PNG/JPG as well as a PSD. ``Document`` holds RGB plus an
    optional alpha hint, not an RGBA buffer, so the layer has to be rebuilt
    from those two.
    """
    from PIL import Image

    from imagehandler.gui.tool2_layers import LayersWindow

    path = tmp_path / "photo.png"
    Image.new("RGB", (120, 90), (200, 120, 60)).save(path)

    window = LayersWindow()
    window.open_file(str(path))
    assert window.assembly is not None
    assert len(window.assembly.layers) == 1
    layer = window.assembly.layers[0]
    assert layer.name == "photo"
    assert window.assembly.size == (120, 90)
    # An opaque image keeps full alpha, so the whole canvas is the layer.
    assert layer.bbox == (0, 0, 120, 90)
    assert int(layer.img[..., 3].min()) == 255


def test_opening_a_transparent_png_keeps_its_shape(app, tmp_path):
    from PIL import Image

    from imagehandler.gui.tool2_layers import LayersWindow

    rgba = np.zeros((100, 80, 4), np.uint8)
    rgba[20:60, 10:50] = (30, 200, 90, 255)
    path = tmp_path / "cut.png"
    Image.fromarray(rgba, "RGBA").save(path)

    window = LayersWindow()
    window.open_file(str(path))
    assert window.assembly is not None
    layer = window.assembly.layers[0]
    # The alpha hint becomes the layer's transparency, so the bounds are the art.
    assert layer.bbox == (10, 20, 50, 60)
