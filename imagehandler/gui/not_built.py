"""Placeholder window for a tool that this build does not include yet."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QMainWindow


class NotBuiltWindow(QMainWindow):
    def __init__(self, message: str = "This tool is not built in this version yet.") -> None:
        super().__init__()
        self.setWindowTitle("Imagehandler")
        self.resize(420, 160)
        label = QLabel(message)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        self.setCentralWidget(label)
