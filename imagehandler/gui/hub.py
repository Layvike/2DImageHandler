"""The app hub: one window that opens each tool, and routes dropped files.

Tools are independent windows, so they can be used side by side (extract, then
send a cut-out to the layer window without losing your mask). Dropping a file
here opens the tool that makes sense for it, so the common case is drag, drop,
use — no menus.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

_DESCRIPTIONS = {
    "extract": (
        "Tool 1 - Extract character",
        "Open an image and select the character with a magic wand, then send the "
        "cut-out to the layer window.",
    ),
    "layers": (
        "Tool 2 - Layers",
        "Open a PSD, or receive a cut-out. Label each layer, apply the natural "
        "visual order, trim hidden pixels, and export a PSD or a Cubism template.",
    ),
    "rig": (
        "Tool 3 - Rig",
        "Open a PSD or .vtmodel, drive the character from the sliders, and track "
        "your face with the webcam.",
    ),
}

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
_MODEL_SUFFIXES = {".vtmodel"}


def tool_for_path(path: str | Path) -> str | None:
    """Which tool should open ``path``.

    A ``.vtmodel`` is a saved rig, so it belongs in tool 3. A PSD is ambiguous:
    the layer window shows its layers, which is the more useful first stop,
    and the rig window can be opened from there. Everything else is a picture,
    so it goes to the wand.
    """
    suffix = Path(path).suffix.lower()
    if suffix in _MODEL_SUFFIXES:
        return "rig"
    if suffix == ".psd":
        return "layers"
    if suffix in _IMAGE_SUFFIXES:
        return "extract"
    return None


class DropHint(QWidget):
    """The dashed drop target shown in the hub, drawn rather than styled."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(72)
        self.active = False
        self.text = "Drop a PSD, image or .vtmodel here"

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colour = QColor(120, 170, 255) if self.active else QColor(90, 90, 98)
        painter.setPen(colour)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(self.rect().adjusted(2, 2, -3, -3), 8, 8)
        painter.setPen(QColor(220, 220, 225) if self.active else QColor(150, 150, 158))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text)
        painter.end()


class HubWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("2D Animated Imagehandler")
        self.resize(760, 420)
        self._windows: dict[str, QWidget] = {}
        self.setAcceptDrops(True)

        central = QWidget(self)
        layout = QVBoxLayout(central)
        for key, (title, description) in _DESCRIPTIONS.items():
            row = QHBoxLayout()
            button = QPushButton(title)
            button.setFixedWidth(240)
            button.clicked.connect(lambda _checked=False, key=key: self.open_tool(key))
            row.addWidget(button)
            label = QLabel(description)
            label.setWordWrap(True)
            row.addWidget(label, 1)
            layout.addLayout(row)

        self.hint = DropHint(central)
        layout.addStretch(1)
        layout.addWidget(self.hint)
        self.setCentralWidget(central)

    # -- tools ------------------------------------------------------------
    def open_tool(self, key: str):
        """Create (once) and show the requested tool window."""
        if key == "rig":
            from .tool3_rig import RigWindow

            window = self._windows.setdefault(key, RigWindow())
        elif key == "extract":
            from .tool1_extract import ExtractWindow

            window = self._windows.setdefault(key, ExtractWindow())
        else:
            from .tool2_layers import LayersWindow

            window = self._windows.setdefault(key, LayersWindow())
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    def open_path(self, path: str | Path):
        """Open ``path`` in the tool that suits it. Returns that window, or ``None``."""
        key = tool_for_path(path)
        if key is None:
            self.hint.text = f"Don't know how to open {Path(path).name}"
            self.hint.update()
            return None
        window = self.open_tool(key)
        if key == "rig":
            if Path(path).suffix.lower() in _MODEL_SUFFIXES:
                window.open_model(str(path))
            else:
                window.open_psd(str(path))
        elif key == "layers":
            window.open_file(str(path))
        else:
            window.open_image(str(path))
        self.hint.text = "Drop a PSD, image or .vtmodel here"
        self.hint.update()
        return window

    # -- drag and drop ----------------------------------------------------
    def dragEnterEvent(self, event) -> None:
        if self._first_supported_url(event):
            self.hint.active = True
            self.hint.update()
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self.hint.active = False
        self.hint.update()

    def dropEvent(self, event) -> None:
        self.hint.active = False
        url = self._first_supported_url(event)
        self.hint.update()
        if url is None:
            event.ignore()
            return
        self.open_path(url.toLocalFile())
        event.acceptProposedAction()

    @staticmethod
    def _first_supported_url(event):
        if not event.mimeData().hasUrls():
            return None
        for url in event.mimeData().urls():
            if url.isLocalFile() and tool_for_path(url.toLocalFile()) is not None:
                return url
        return None
