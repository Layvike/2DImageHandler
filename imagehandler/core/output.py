"""Streaming output: chroma key, transparency, and an optional virtual camera.

Three ways to get the character into OBS, in order of how much setup they need:

1. **Transparent window** — OBS Window/Game Capture with the canvas alpha
   preserved. No installs.
2. **Chroma key** — the canvas composited over `#00FF00`, for capture sources
   that drop alpha. Works everywhere.
3. **Virtual camera** — ``pyvirtualcam`` publishes a real camera device. On
   Windows this needs the OBS virtual-camera driver; if it is missing the
   publisher reports *why* and the app keeps using option 1 or 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CHROMA_GREEN = (0, 255, 0)


@dataclass
class OutputSettings:
    """How the canvas should be presented to the outside world."""

    background: str = "transparent"  # "transparent" | "chroma" | "solid"
    chroma_colour: tuple[int, int, int] = CHROMA_GREEN
    #: optional flat colour for ``background == "solid"``
    solid_colour: tuple[int, int, int] = (30, 30, 34)
    #: scale for the virtual camera, e.g. (1280, 720)
    virtual_size: tuple[int, int] = (1280, 720)
    fps: int = 30

    def describe(self) -> str:
        if self.background == "transparent":
            return "transparent window (OBS: Window Capture, alpha on)"
        if self.background == "chroma":
            r, g, b = self.chroma_colour
            return f"chroma key #{r:02X}{g:02X}{b:02X}"
        return "solid background"


def composite_for_output(rgba: np.ndarray, settings: OutputSettings) -> np.ndarray:
    """Flatten the canvas for a consumer that may not support alpha.

    Returns RGBA. Transparent output is passed through untouched; chroma and
    solid outputs are fully opaque, because a half-transparent green would key
    unevenly.
    """
    if settings.background == "transparent":
        return np.ascontiguousarray(rgba)
    colour = (
        settings.chroma_colour if settings.background == "chroma" else settings.solid_colour
    )
    out = np.empty_like(rgba)
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    out[..., :3] = (
        rgba[..., :3].astype(np.float32) * alpha
        + np.array(colour, np.float32) * (1.0 - alpha)
    ).astype(np.uint8)
    out[..., 3] = 255
    return out


@dataclass
class VirtualCamera:
    """Publishes frames to a virtual camera device if one is available."""

    settings: OutputSettings = field(default_factory=OutputSettings)
    _cam: object | None = None
    last_error: str | None = None

    @property
    def active(self) -> bool:
        return self._cam is not None

    def start(self, *, size: tuple[int, int] | None = None, fps: int | None = None) -> bool:
        """Open the device. Returns ``False`` with ``last_error`` describing why."""
        self.stop()
        try:
            import pyvirtualcam
        except Exception as exc:
            self.last_error = (
                f"pyvirtualcam is not installed ({exc}). "
                "Install requirements-cam.txt to publish a camera device."
            )
            return False

        width, height = size or self.settings.virtual_size
        try:
            self._cam = pyvirtualcam.Camera(
                width=width, height=height, fps=fps or self.settings.fps, fmt=pyvirtualcam.PixelFormat.RGBA
            )
        except Exception as exc:
            self._cam = None
            self.last_error = (
                f"no virtual camera device could be opened ({exc}). On Windows this "
                "needs the OBS virtual-camera driver; use OBS Window/Game Capture "
                "with the transparent or chroma-key canvas instead."
            )
            return False
        self.last_error = None
        return True

    def send(self, rgba: np.ndarray) -> bool:
        """Publish one frame (resized to the device size)."""
        if self._cam is None:
            return False
        frame = composite_for_output(rgba, self.settings)
        target = (self._cam.width, self._cam.height)
        if (frame.shape[1], frame.shape[0]) != target:
            frame = _resize(frame, target)
        try:
            self._cam.send(np.ascontiguousarray(frame))
        except Exception as exc:  # pragma: no cover - device errors
            self.last_error = f"virtual camera rejected a frame: {exc}"
            self.stop()
            return False
        return True

    def stop(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None

    def __enter__(self) -> "VirtualCamera":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()


def _resize(rgba: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize with OpenCV when present, else nearest-neighbour via numpy."""
    width, height = size
    try:
        import cv2

        return cv2.resize(rgba, (width, height), interpolation=cv2.INTER_AREA)
    except Exception:  # pragma: no cover - OpenCV is a hard dependency
        ys = (np.arange(height) * rgba.shape[0] // height).clip(0, rgba.shape[0] - 1)
        xs = (np.arange(width) * rgba.shape[1] // width).clip(0, rgba.shape[1] - 1)
        return rgba[ys][:, xs]
