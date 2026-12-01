"""Qt <-> numpy image conversion helpers shared by the tool GUIs."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap


def bgra_bytes_to_qimage(arr: np.ndarray) -> QImage:
    """``(h, w, 4)`` BGRA `uint8` -> a deep-copied ``QImage``.

    Copying matters: the numpy buffer is usually a temporary view whose
    lifetime Qt does not manage.
    """
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, 4 * w, QImage.Format.Format_ARGB32).copy()


def rgba_to_qimage(arr: np.ndarray) -> QImage:
    return bgra_bytes_to_qimage(rgba_to_bgra(arr))


def rgba_to_bgra(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr[..., [2, 1, 0, 3]])


def mask_to_qimage(mask: np.ndarray) -> QImage:
    """Bool/uint8 mask -> black/white ``QImage`` (opaque)."""
    if mask.dtype != np.uint8:
        mask = (mask > 0).astype(np.uint8) * 255
    h, w = mask.shape
    gray = np.ascontiguousarray(np.repeat(mask[..., None], 3, axis=2))
    return QImage(gray.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def checkerboard(w: int, h: int, cell: int = 8) -> QPixmap:
    """Alpha backdrop so transparent art is visible while editing."""
    yy, xx = np.mgrid[0:h, 0:w]
    light = (((yy // cell) + (xx // cell)) % 2) == 0
    value = np.where(light, 200, 150).astype(np.uint8)
    rgb = np.ascontiguousarray(np.repeat(value[..., None], 3, axis=2))
    qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)
