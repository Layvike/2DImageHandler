"""Frozen-safe entry point for the desktop app.

``python -m imagehandler`` runs the CLI (a console script). This module starts
the GUI with no console window, which is what the desktop shortcut and the
``Imagehandler.exe`` built by PyInstaller both call.
"""

from __future__ import annotations

import sys


def main() -> int:
    from PySide6.QtWidgets import QApplication

    from .gui.hub import HubWindow

    app = QApplication.instance() or QApplication([])
    app.setApplicationName("2D Animated Imagehandler")
    window = HubWindow()
    window.show()
    # A file path on the command line (a drop onto the launcher) opens straight
    # into the right tool, so drag-and-drop works from Explorer too.
    paths = [arg for arg in sys.argv[1:] if not arg.startswith("-")]
    if paths:
        window.open_path(paths[0])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
