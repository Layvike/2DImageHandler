"""Streaming output: compositing for OBS and the optional virtual camera."""

from __future__ import annotations

import numpy as np
import pytest

from imagehandler.core.output import CHROMA_GREEN, OutputSettings, VirtualCamera, composite_for_output


def _canvas():
    rgba = np.zeros((10, 10, 4), np.uint8)
    rgba[4:6, 4:6] = (200, 40, 40, 255)  # a red square, rest transparent
    return rgba


def test_transparent_output_is_untouched():
    canvas = _canvas()
    out = composite_for_output(canvas, OutputSettings(background="transparent"))
    np.testing.assert_array_equal(out, canvas)


def test_chroma_output_is_opaque_green_behind_the_character():
    out = composite_for_output(_canvas(), OutputSettings(background="chroma"))
    assert out[..., 3].min() == 255, "chroma output must be fully opaque to key cleanly"
    assert tuple(out[0, 0, :3]) == CHROMA_GREEN
    assert tuple(out[5, 5, :3]) == (200, 40, 40)


def test_solid_output_uses_the_configured_colour():
    settings = OutputSettings(background="solid", solid_colour=(10, 20, 30))
    out = composite_for_output(_canvas(), settings)
    assert tuple(out[0, 0, :3]) == (10, 20, 30)
    assert out[..., 3].min() == 255


def test_half_transparent_pixels_blend_towards_the_chroma():
    rgba = np.zeros((4, 4, 4), np.uint8)
    rgba[:] = (0, 0, 0, 128)
    out = composite_for_output(rgba, OutputSettings(background="chroma"))
    # A half-transparent black over green lands halfway between them.
    assert tuple(out[0, 0, :3]) == pytest.approx((0, 128, 0), abs=2)


def test_describe_explains_each_mode():
    assert "transparent" in OutputSettings(background="transparent").describe()
    assert "chroma" in OutputSettings(background="chroma").describe()
    assert "solid" in OutputSettings(background="solid").describe()


def test_virtual_camera_failure_is_explained_not_raised():
    cam = VirtualCamera()
    started = cam.start()
    if started:  # a real device exists on this machine
        cam.stop()
        pytest.skip("a virtual camera is installed; the failure path cannot be tested")
    assert cam.active is False
    assert cam.last_error
    assert "virtual" in cam.last_error.lower()
    # Sending without a device is a no-op, not an exception.
    assert cam.send(_canvas()) is False


def test_virtual_camera_stop_is_safe_when_never_started():
    VirtualCamera().stop()
