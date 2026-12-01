"""Tool 2: split, label and order a character into riggable layers.

The window is a layered inspector on top of :mod:`imagehandler.core.assembly`:

* a layer list (top layer first, as artists think of a stack) where each row
  shows the detected part, the pixel bounds and how much was trimmed;
* drag to re-order, or press *Apply natural order* to let the visual-order table
  or the occlusion model decide;
* change a layer's part from a drop-down (that is the drag-and-drop
  reassignment the brief asks for, without the drag);
* *Trim hidden pixels* removes what each layer hides, which is what stops parts
  from smudging when they slide at rig time;
* *Export PSD* writes the ordered, trimmed stack with the artist's real layer
  bounds, ready for tool 3 or Live2D Cubism.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStatusBar,
    QToolBar,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.assembly import Assembly, bbox_of, split_letters_by_connected_component
from ..core.cubism import export_for_cubism
from ..core.layers import Layer
from ..core.naming import Part
from ..core.psd_io import load_psd, save_psd
from .qt_image import rgba_to_qimage

PART_CHOICES: tuple[Part, ...] = tuple(Part)
PART_LABEL = {part: part.value for part in PART_CHOICES}


class LayerList(QTreeWidget):
    """Top layer first, with a per-row part drop-down; drag rows to re-order."""

    orderChanged = Signal()
    partChanged = Signal(object, object)  # (layer, Part)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setColumnCount(4)
        self.setHeaderLabels(["Layer", "Part", "Bounds", "Trimmed"])
        self.setRootIsDecorated(False)
        self.setUniformRowHeights(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setIconSize(QSize(40, 40))
        self._syncing = False

    # -- population -------------------------------------------------------
    def set_layers(self, layers_top_down: list[Layer], trimmed: dict[int, int] | None = None) -> None:
        self._syncing = True
        self.clear()
        trimmed = trimmed or {}
        for layer in layers_top_down:
            item = QTreeWidgetItem(self)
            item.setText(0, layer.name)
            item.setText(2, bbox_of(layer))
            removed = trimmed.get(id(layer))
            item.setText(3, f"-{removed:,}" if removed else "")
            item.setIcon(0, self._icon_for(layer))
            if not layer.visible:
                item.setForeground(0, QColor(140, 140, 140))
            # Tag the row with its layer so drag-reordering can be read back
            # from the widget without any index bookkeeping.
            item.setData(0, Qt.ItemDataRole.UserRole, layer)
            combo = QComboBox()
            for part in PART_CHOICES:
                combo.addItem(PART_LABEL[part], part)
            combo.setCurrentIndex(PART_CHOICES.index(layer.part))
            combo.currentIndexChanged.connect(
                lambda index, layer=layer: self._emit_part(layer, PART_CHOICES[index])
            )
            self.setItemWidget(item, 1, combo)
        self.resizeColumnToContents(0)
        self._syncing = False

    def _emit_part(self, layer: Layer, part: Part) -> None:
        if not self._syncing:
            self.partChanged.emit(layer, part)

    def _icon_for(self, layer: Layer) -> QPixmap:
        """Thumbnail of the layer's own pixels, cropped to its bounds."""
        thumb = QPixmap(40, 40)
        thumb.fill(QColor(60, 60, 66))
        if layer.bbox is None:
            return thumb
        x0, y0, x1, y1 = layer.bbox
        crop = np.ascontiguousarray(layer.img[y0:y1, x0:x1])
        qimg = rgba_to_qimage(crop[..., [2, 1, 0, 3]])
        scaled = qimg.scaled(
            40, 40, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        painter = QPainter(thumb)
        painter.drawImage((40 - scaled.width()) // 2, (40 - scaled.height()) // 2, scaled)
        painter.end()
        return thumb

    # -- drag re-order ----------------------------------------------------
    def dropEvent(self, event) -> None:
        super().dropEvent(event)
        if not self._syncing:
            self.orderChanged.emit()

    def rows_top_down(self) -> list[Layer]:
        """Layers in current row order, read from each row's tag."""
        out: list[Layer] = []
        for row in range(self.topLevelItemCount()):
            item = self.topLevelItem(row)
            layer = item.data(0, Qt.ItemDataRole.UserRole)
            if layer is not None:
                out.append(layer)
        return out


class ProgramCanvas(QWidget):
    """Composite preview with optional per-layer visibility tinting."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 320)
        self._pixmap: QPixmap | None = None
        self._empty = True

    def set_composite(self, rgba: np.ndarray) -> None:
        self._pixmap = QPixmap.fromImage(rgba_to_qimage(rgba))
        self._empty = False
        self.update()

    def clear(self) -> None:
        self._pixmap = None
        self._empty = True
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(34, 34, 38))
        if self._empty or self._pixmap is None:
            painter.setPen(QColor(150, 150, 155))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open an image or PSD")
            return
        scaled = self._pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        # Checkerboard so transparency reads as transparency.
        painter.fillRect(x, y, scaled.width(), scaled.height(), QColor(150, 150, 150))
        painter.drawPixmap(x, y, scaled)
        painter.end()


class LayersWindow(QMainWindow):
    """The tool 2 window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Imagehandler - Layers")
        self.resize(1180, 820)
        self.assembly: Assembly | None = None

        self.preview = ProgramCanvas(self)
        self.list = LayerList(self)
        self.list.orderChanged.connect(self._rows_reordered)
        self.list.partChanged.connect(self._part_changed)

        right = QWidget(self)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(QLabel("Layers (top first)"))
        right_layout.addWidget(self.list, 1)

        buttons = QHBoxLayout()
        self.order_button = QPushButton("Apply natural order")
        self.order_button.clicked.connect(lambda: self.apply_order("labels"))
        buttons.addWidget(self.order_button)
        self.ink_button = QPushButton("Order by occlusion")
        self.ink_button.clicked.connect(lambda: self.apply_order("ink"))
        buttons.addWidget(self.ink_button)
        self.trim_button = QPushButton("Trim hidden pixels")
        self.trim_button.clicked.connect(self.trim)
        buttons.addWidget(self.trim_button)
        self.split_button = QPushButton("Split selected")
        self.split_button.clicked.connect(self.split_selected)
        buttons.addWidget(self.split_button)
        right_layout.addLayout(buttons)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(self.preview)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)

        bar = QToolBar("file", self)
        self.addToolBar(bar)
        bar.addAction("Open...", self.open_file)
        bar.addAction("Add cut-out...", self.add_cutout)
        bar.addSeparator()
        bar.addAction("Export PSD...", self.export_psd)
        bar.addAction("Export for Cubism...", self.export_cubism)
        bar.addAction("Send to rig", self.send_to_rig)

        self.setStatusBar(QStatusBar(self))
        self._status("Open a PSD (layered) or start from a cut-out PNG.")

    # -- helpers ----------------------------------------------------------
    def _status(self, text: str) -> None:
        self.statusBar().showMessage(text)

    def _refresh(self, *, trimmed: dict[int, int] | None = None) -> None:
        if self.assembly is None:
            self.preview.clear()
            self.list.clear()
            return
        self.preview.set_composite(self.assembly.composite())
        self.list.set_layers(self.assembly.top_down(), trimmed)

    def _set_assembly(self, assembly: Assembly, *, auto_order: bool = True) -> None:
        self.assembly = assembly
        if auto_order:
            result = assembly.reorder("labels")
            for warning in result.warnings:
                self._status(warning)
        self._refresh()

    # -- file actions -----------------------------------------------------
    def open_file(self, path: str | None = None) -> None:
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, "Open layered PSD", "", "Photoshop (*.psd);;Images (*.png *.jpg *.jpeg)"
            )
        if not path:
            return
        try:
            if path.lower().endswith(".psd"):
                assembly = Assembly.from_stack(load_psd(path))
            else:
                from .tool1_extract import load_document

                document = load_document(Path(path))
                # ``Document`` keeps RGB plus an optional alpha hint rather than
                # a single RGBA buffer, so rebuild the layer from those.
                rgba = np.dstack(
                    [
                        document.rgb,
                        (
                            document.alpha_hint.astype(np.uint8) * 255
                            if document.alpha_hint is not None
                            else np.full(document.size[::-1], 255, np.uint8)
                        ),
                    ]
                )
                layer = Layer.from_rgba(Path(path).stem, rgba)
                assembly = Assembly(document.size, [layer], source=path)
        except Exception as exc:
            QMessageBox.critical(self, "Could not open", str(exc))
            return
        self._set_assembly(assembly)
        problems = assembly.check()
        self._status(
            f"{len(assembly.layers)} layers, {assembly.size[0]}x{assembly.size[1]}"
            + (f" - {problems[0]}" if problems else "")
        )

    def add_cutout(self, path: str | None = None) -> None:
        """Add a cut-out (from tool 1, or any PNG) as a new layer on top."""
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Add cut-out", "", "PNG (*.png)")
        if not path:
            return
        from PIL import Image

        with Image.open(path) as img:
            rgba = np.array(img.convert("RGBA"), np.uint8)
        if self.assembly is None:
            self._set_assembly(Assembly((rgba.shape[1], rgba.shape[0]), [], source=path))
        assert self.assembly is not None
        doc_w, doc_h = self.assembly.size
        layer, _ = Layer.from_placed_rgba(
            Path(path).stem, rgba, canvas=self.assembly.size, at=(0, 0)
        )
        note = ""
        if rgba.shape[1] != doc_w or rgba.shape[0] != doc_h:
            note = (
                f" (cut-out is {rgba.shape[1]}x{rgba.shape[0]} vs {doc_w}x{doc_h}, "
                f"so it was placed at the top-left)"
            )
        self._add_layer_object(layer, note=note)

    def _add_layer_object(self, layer: Layer, *, note: str = "") -> None:
        """Append a ready-made layer (used by tool 1's hand-off)."""
        if self.assembly is None:
            self._set_assembly(Assembly(layer.canvas_size, [], source=layer.name))
        assert self.assembly is not None
        self.assembly.layers.append(layer)
        self.assembly._renumber()
        result = self.assembly.reorder("labels")
        self._refresh()
        detail = result.warnings[0] if result.warnings else f"detected as {layer.part.value}"
        self._status(f"added {layer.name} - {detail}{note}")

    def export_psd(self, path: str | None = None) -> None:
        if self.assembly is None or not self.assembly.layers:
            return
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Export PSD", "layers.psd", "Photoshop (*.psd)")
        if not path:
            return
        try:
            save_psd(self.assembly.stack, Path(path))
        except Exception as exc:
            QMessageBox.critical(self, "Could not export", str(exc))
            return
        self._status(f"exported {path}")

    def export_cubism(self, path: str | None = None) -> None:
        """Export a Cubism-ready PSD plus its manifest."""
        if self.assembly is None or not self.assembly.layers:
            return
        if not path:
            path, _ = QFileDialog.getSaveFileName(
                self, "Export for Cubism", "cubism_template.psd", "Photoshop (*.psd)"
            )
        if not path:
            return
        try:
            result = export_for_cubism(self.assembly.stack, Path(path))
        except Exception as exc:
            QMessageBox.critical(self, "Could not export", str(exc))
            return
        message = f"Cubism template: {result.summary()}"
        if result.warnings:
            message += f" - {result.warnings[0]}"
        self._status(message)

    def send_to_rig(self) -> None:
        self._status("tool 3 (rig) arrives in the next phase; export a PSD for now")

    # -- edit actions -----------------------------------------------------
    def apply_order(self, method: str) -> None:
        if self.assembly is None:
            return
        result = self.assembly.reorder(method)
        self._refresh()
        message = f"ordered by {'visual order' if method == 'labels' else 'occlusion'}"
        if result.warnings:
            message += f" - {result.warnings[0]}"
        self._status(message)

    def trim(self) -> None:
        if self.assembly is None:
            return
        reports = self.assembly.trim()
        removed = sum(report.removed for report in reports)
        self._refresh(trimmed={id(report.layer): report.removed for report in reports})
        self._status(f"trimmed {removed:,} hidden pixels across {len(reports)} layers")

    def split_selected(self) -> None:
        if self.assembly is None:
            return
        item = self.list.currentItem()
        if item is None:
            self._status("select a layer to split")
            return
        layer = item.data(0, Qt.ItemDataRole.UserRole)
        if layer is None:
            return
        pieces = split_letters_by_connected_component(layer)
        if len(pieces) < 2:
            self._status("that layer has a single connected region; nothing to split")
            return
        index = self.assembly.layers.index(layer)
        self.assembly.layers[index : index + 1] = pieces
        self.assembly._renumber()
        self._refresh()
        self._status(f"split into {len(pieces)} layers - label each one")

    def _rows_reordered(self) -> None:
        if self.assembly is None:
            return
        rows = self.list.rows_top_down()
        if len(rows) == len(self.assembly.layers):
            self.assembly.layers = list(reversed(rows))
            self.assembly._renumber()
            self._refresh()
            self._status("re-ordered by hand")

    def _part_changed(self, layer: Layer, part: Part) -> None:
        if self.assembly is None:
            return
        self.assembly.set_part(layer, part)
        self._status(f"{layer.name} -> {part.value}")
