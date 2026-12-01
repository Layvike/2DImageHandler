"""Tool 1: character extraction.

Open an image, click-drag the magic wand to select the character, tidy the
selection with a brush and eraser, then save a transparent PNG or send the
cut-out to tools 2 and 3.

The window is a thin shell around :mod:`imagehandler.core.segment`: every
decision (colour distance, flood fill, edge refinement) lives there and is
covered by tests, so this file only does input handling and painting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSpinBox,
    QStatusBar,
    QToolBar,
    QWidget,
)

from ..core.layers import Layer
from ..core.segment import apply_mask, feather, magic_wand, refine_edges, subject_mask
from .qt_image import checkerboard, mask_to_qimage, rgba_to_qimage

TOOLS = ("wand", "brush", "eraser", "pan")


@dataclass
class Document:
    """The image being extracted, plus the mask being built for it."""

    path: Path | None
    rgb: np.ndarray  # (h, w, 3) uint8
    alpha_hint: np.ndarray | None  # existing alpha, if the file had one
    mask: np.ndarray  # (h, w) bool

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.mask.shape
        return w, h

    @classmethod
    def from_rgba(cls, rgba: np.ndarray, path: Path | None = None) -> "Document":
        rgb = np.ascontiguousarray(rgba[..., :3])
        alpha = rgba[..., 3]
        has_alpha = bool(alpha.min() < 250)
        hint = alpha > 0 if has_alpha else None
        return cls(path, rgb, hint, hint.copy() if hint is not None else np.zeros(alpha.shape, bool))


class Canvas(QGraphicsView):
    """Zoomable/panable view that paints the art, the mask overlay and a cursor ring."""

    maskChanged = Signal()
    statusChanged = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setMouseTracking(True)
        self.setBackgroundBrush(QColor(40, 40, 44))

        self.doc: Document | None = None
        self.tool = "wand"
        self.tolerance = 20
        self.contiguous = True
        self.brush_radius = 12
        self.show_mask = False
        self.refine = True

        self._art_pixmap: QPixmap | None = None
        self._mask_pixmap: QPixmap | None = None
        self._checker: QPixmap | None = None
        self._zoom = 1.0
        self._panning = False
        self._pan_start = QPoint()
        self._dragging = False
        self._hover: QPointF | None = None
        self._last_paint: tuple[int, int] | None = None

    # -- document ---------------------------------------------------------
    def set_document(self, doc: Document) -> None:
        self.doc = doc
        self._checker = checkerboard(*doc.size)
        self.refresh_art()
        self.refresh_mask()
        self.fit()

    def refresh_art(self) -> None:
        if self.doc is None:
            return
        rgba = np.zeros((*self.doc.mask.shape, 4), np.uint8)
        rgba[..., :3] = self.doc.rgb
        rgba[..., 3] = 255
        self._art_pixmap = QPixmap.fromImage(rgba_to_qimage(rgba))
        self.viewport().update()

    def refresh_mask(self) -> None:
        if self.doc is None:
            return
        img = mask_to_qimage(self.doc.mask)
        self._mask_pixmap = QPixmap.fromImage(img)
        self.maskChanged.emit()
        self.viewport().update()

    # -- zoom / pan -------------------------------------------------------
    def fit(self) -> None:
        if self.doc is None:
            return
        w, h = self.doc.size
        view_w = max(1, self.viewport().width() - 8)
        view_h = max(1, self.viewport().height() - 8)
        self._zoom = min(view_w / w, view_h / h)
        self._apply_zoom()

    def _apply_zoom(self) -> None:
        if self.doc is None:
            return
        self.resetTransform()
        self.scale(self._zoom, self._zoom)
        self.setSceneRect(QRectF(0, 0, *self.doc.size))

    def wheelEvent(self, event) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self._zoom = min(40.0, max(0.05, self._zoom * factor))
        self._apply_zoom()
        event.accept()

    # -- painting ---------------------------------------------------------
    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        if self.doc is None or self._checker is None:
            painter.fillRect(rect, QColor(40, 40, 44))
            return
        w, h = self.doc.size
        painter.drawPixmap(QRectF(0, 0, w, h), self._checker, QRectF(self._checker.rect()))

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        if self.doc is None or self._art_pixmap is None:
            return
        painter.drawPixmap(QPointF(0, 0), self._art_pixmap)
        if self.show_mask:
            # Magenta wash where the subject is: art stays readable underneath.
            if self._mask_pixmap is not None:
                painter.setOpacity(0.75)
                painter.drawPixmap(QPointF(0, 0), self._mask_pixmap)
                painter.setOpacity(1.0)
        if self._hover is not None and self.tool in ("wand", "brush", "eraser"):
            radius = self.brush_radius if self.tool in ("brush", "eraser") else 4
            painter.setPen(QPen(QColor(255, 255, 255, 220), 0))
            painter.setBrush(QColor(255, 255, 255, 40))
            painter.drawEllipse(self._hover, radius, radius)

    # -- input ------------------------------------------------------------
    def _to_image(self, pos: QPointF) -> tuple[int, int] | None:
        if self.doc is None:
            return None
        w, h = self.doc.size
        x, y = int(pos.x()), int(pos.y())
        if 0 <= x < w and 0 <= y < h:
            return x, y
        return None

    def mousePressEvent(self, event) -> None:
        if self.doc is None:
            return super().mousePressEvent(event)
        scene_pos = self.mapToScene(event.position().toPoint())
        point = self._to_image(scene_pos)
        if self.tool == "pan" or event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_start = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if point is None:
            return super().mousePressEvent(event)
        if self.tool == "wand":
            self._drag_seeds: list[tuple[int, int]] = [point]
            self._apply_wand(self._drag_seeds)
            self._dragging = True
        elif self.tool in ("brush", "eraser"):
            self._last_paint = point
            self._paint(point)
            self._dragging = True
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        scene_pos = self.mapToScene(event.position().toPoint())
        self._hover = scene_pos if self.doc is not None else None
        self.viewport().update()
        if self._panning:
            delta = event.position().toPoint() - self._pan_start
            self._pan_start = event.position().toPoint()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            return
        if not self._dragging or self.doc is None:
            return
        point = self._to_image(scene_pos)
        if point is None:
            return
        if self.tool == "wand":
            # A drag adds seeds, so one gesture can pick up several regions.
            if point not in self._drag_seeds:
                self._drag_seeds.append(point)
                self._apply_wand(self._drag_seeds)
        elif self.tool in ("brush", "eraser"):
            self._paint_line(self._last_paint, point)
            self._last_paint = point

    def mouseReleaseEvent(self, event) -> None:
        self._panning = False
        self._dragging = False
        self.setCursor(Qt.CursorShape.ArrowCursor)
        super().mouseReleaseEvent(event)

    # -- operations -------------------------------------------------------
    def _apply_wand(self, seeds: list[tuple[int, int]]) -> None:
        assert self.doc is not None
        result = magic_wand(
            self.doc.rgb,
            seeds,
            tolerance=self.tolerance,
            contiguous=self.contiguous,
            include_alpha=False,
        )
        mask = result.mask
        if self.refine:
            mask = refine_edges(self.doc.rgb, mask, spread=2, snap=22)
        self.doc.mask = mask
        self.refresh_mask()
        self.statusChanged.emit(
            f"wand: {result.area:,} px ({result.fraction:.1%}) at tolerance {result.tolerance:g}"
            + (f" - {result.warnings[0]}" if result.warnings else "")
        )

    def _paint(self, point: tuple[int, int]) -> None:
        assert self.doc is not None
        x, y = point
        r = self.brush_radius
        h, w = self.doc.mask.shape
        x0, x1 = max(0, x - r), min(w, x + r + 1)
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disc = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
        self.doc.mask[y0:y1, x0:x1][disc] = self.tool == "brush"
        self.refresh_mask()

    def _paint_line(self, start: tuple[int, int] | None, end: tuple[int, int]) -> None:
        if start is None:
            self._paint(end)
            return
        steps = max(abs(end[0] - start[0]), abs(end[1] - start[1]), 1)
        for i in range(1, steps + 1):
            t = i / steps
            self._paint((round(start[0] + (end[0] - start[0]) * t), round(start[1] + (end[1] - start[1]) * t)))

    # -- public actions ---------------------------------------------------
    def select_subject(self) -> None:
        if self.doc is None:
            return
        if self.doc.alpha_hint is not None:
            mask = self.doc.alpha_hint.copy()
            message = "used the image's existing transparency"
        else:
            mask = subject_mask(self.doc.rgb, tolerance=18)
            message = "auto-detected the subject"
        if self.refine:
            mask = refine_edges(self.doc.rgb, mask, spread=2, snap=22)
        self.doc.mask = mask
        self.refresh_mask()
        self.statusChanged.emit(f"select subject: {message} ({mask.mean():.1%} of pixels)")

    def invert_mask(self) -> None:
        if self.doc is not None:
            self.doc.mask = ~self.doc.mask
            self.refresh_mask()

    def clear_mask(self) -> None:
        if self.doc is not None:
            self.doc.mask[:] = False
            self.refresh_mask()

    def export_rgba(self) -> np.ndarray:
        assert self.doc is not None
        alpha = feather(self.doc.mask, radius=1)
        return apply_mask(self.doc.rgb, alpha)


class ExtractWindow(QMainWindow):
    """The tool 1 window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Imagehandler - Extract character")
        self.resize(1100, 800)

        self.canvas = Canvas(self)
        self.setCentralWidget(self.canvas)
        self.canvas.statusChanged.connect(self._show_status)
        self.canvas.maskChanged.connect(self._update_status)

        bar = QToolBar("tools", self)
        self.addToolBar(bar)
        open_action = bar.addAction("Open image...")
        open_action.triggered.connect(self.open_image)
        bar.addSeparator()
        self._tool_actions = {}
        for name, label in (("wand", "Wand"), ("brush", "Brush"), ("eraser", "Eraser"), ("pan", "Pan")):
            action = bar.addAction(label)
            action.setCheckable(True)
            action.setChecked(name == "wand")
            action.triggered.connect(lambda _checked=False, n=name: self._set_tool(n))
            self._tool_actions[name] = action
        subject_action = bar.addAction("Select subject")
        subject_action.triggered.connect(self.canvas.select_subject)
        invert_action = bar.addAction("Invert")
        invert_action.triggered.connect(self.canvas.invert_mask)
        clear_action = bar.addAction("Clear")
        clear_action.triggered.connect(self.canvas.clear_mask)

        self.tolerance_spin = QSpinBox()
        self.tolerance_spin.setRange(1, 100)
        self.tolerance_spin.setValue(20)
        self.tolerance_spin.valueChanged.connect(self._set_tolerance)
        bar.addWidget(QLabel(" Tolerance "))
        bar.addWidget(self.tolerance_spin)

        self.radius_spin = QSpinBox()
        self.radius_spin.setRange(1, 120)
        self.radius_spin.setValue(12)
        self.radius_spin.valueChanged.connect(self._set_radius)
        bar.addWidget(QLabel(" Brush "))
        bar.addWidget(self.radius_spin)

        self.contiguous_box = QCheckBox("Contiguous")
        self.contiguous_box.setChecked(True)
        self.contiguous_box.toggled.connect(self._set_contiguous)
        bar.addWidget(self.contiguous_box)

        self.refine_box = QCheckBox("Refine edges")
        self.refine_box.setChecked(True)
        self.refine_box.toggled.connect(self._set_refine)
        bar.addWidget(self.refine_box)

        self.mask_only_box = QCheckBox("Mask view")
        self.mask_only_box.toggled.connect(self._set_mask_view)
        bar.addWidget(self.mask_only_box)

        bar.addSeparator()
        save_action = bar.addAction("Save PNG...")
        save_action.triggered.connect(self.save_png)
        send_action = bar.addAction("Send to Layers")
        send_action.triggered.connect(self.send_onwards)

        self.setStatusBar(QStatusBar(self))
        self._show_status("Open an image, then click-drag the wand over the character.")

    # -- wiring -----------------------------------------------------------
    def _set_tool(self, name: str) -> None:
        self.canvas.tool = name
        for tool, action in self._tool_actions.items():
            action.setChecked(tool == name)
        cursor = {
            "wand": Qt.CursorShape.CrossCursor,
            "brush": Qt.CursorShape.CrossCursor,
            "eraser": Qt.CursorShape.CrossCursor,
            "pan": Qt.CursorShape.OpenHandCursor,
        }[name]
        self.canvas.setCursor(cursor)

    def _set_tolerance(self, value: int) -> None:
        self.canvas.tolerance = value

    def _set_radius(self, value: int) -> None:
        self.canvas.brush_radius = value

    def _set_contiguous(self, value: bool) -> None:
        self.canvas.contiguous = value

    def _set_refine(self, value: bool) -> None:
        self.canvas.refine = value

    def _set_mask_view(self, value: bool) -> None:
        self.canvas.show_mask = value
        self.canvas.viewport().update()

    def _show_status(self, text: str) -> None:
        self.statusBar().showMessage(text)

    def _update_status(self) -> None:
        doc = self.canvas.doc
        if doc is None:
            return
        self.statusBar().showMessage(
            f"{doc.size[0]}x{doc.size[1]} - {doc.mask.sum():,} px selected ({doc.mask.mean():.1%})"
        )

    # -- files ------------------------------------------------------------
    def open_image(self, path: str | None = None) -> None:
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, "Open image", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp *.psd)"
            )
        if not path:
            return
        try:
            doc = load_document(Path(path))
        except Exception as exc:
            QMessageBox.critical(self, "Could not open image", str(exc))
            return
        self.canvas.set_document(doc)
        self._update_status()

    def save_png(self, path: str | None = None) -> None:
        if self.canvas.doc is None:
            return
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save cut-out", "cutout.png", "PNG (*.png)")
        if not path:
            return
        from PIL import Image

        Image.fromarray(self.canvas.export_rgba(), "RGBA").save(path)
        self._show_status(f"saved {path}")

    def send_onwards(self) -> None:
        """Hand the cut-out to tool 2 as a new layer."""
        doc = self.canvas.doc
        if doc is None:
            return
        if not doc.mask.any():
            QMessageBox.information(
                self, "Nothing selected", "Select the character first (wand or 'Select subject')."
            )
            return
        layer = Layer.from_rgba(self._source_name(), self.canvas.export_rgba())
        window = layers_window()
        window._add_layer_object(layer)
        window.show()
        window.raise_()
        self._show_status(f"sent cut-out to Layers as {layer.name!r}")
        return window

    def _source_name(self) -> str:
        doc = self.canvas.doc
        path = doc.path if doc is not None else None
        return path.stem if path else "Cut-out"


def layers_window():
    """The one tool-2 window for this process (created on first use)."""
    global _LAYERS_WINDOW
    if _LAYERS_WINDOW is None:
        from .tool2_layers import LayersWindow

        _LAYERS_WINDOW = LayersWindow()
    return _LAYERS_WINDOW


_LAYERS_WINDOW = None


def load_document(path: Path) -> Document:
    """Load a PSD or a normal image into a :class:`Document`."""
    if path.suffix.lower() == ".psd":
        from ..core.psd_io import load_psd

        stack = load_psd(path)
        return Document.from_rgba(stack.composite(), path)
    from PIL import Image

    with Image.open(path) as img:
        rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
    return Document.from_rgba(rgba, path)
