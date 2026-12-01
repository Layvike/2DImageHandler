"""Tool 3: the rig viewer.

Opens a PSD or a ``.vtmodel``, rigs it, and drives it from parameter sliders on a
timer so the model actually moves. This phase has no webcam tracking yet (that is
phase 5); the sliders stand in for the tracker so the rig can be judged now.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ..core.live import LiveModel
from ..core.params import DEFS
from ..core.project import load_model, save_model
from ..core.psd_io import load_psd
from .qt_image import rgba_to_qimage


class ModelCanvas(QWidget):
    """Shows the rendered frame, scaled to fit with a checkerboard behind it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 360)
        self._pixmap: QPixmap | None = None

    def set_frame(self, rgba: np.ndarray) -> None:
        self._pixmap = QPixmap.fromImage(rgba_to_qimage(rgba))
        self.update()

    def clear(self) -> None:
        self._pixmap = None
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(34, 34, 38))
        if self._pixmap is None:
            painter.setPen(QColor(150, 150, 155))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open a PSD or .vtmodel")
            painter.end()
            return
        scaled = self._pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        # Checkerboard so transparency reads as transparency.
        cell = 12
        for row in range(0, scaled.height(), cell):
            for col in range(0, scaled.width(), cell):
                shade = 150 if ((row // cell) + (col // cell)) % 2 else 190
                painter.fillRect(x + col, y + row, cell, cell, QColor(shade, shade, shade))
        painter.drawPixmap(x, y, scaled)
        painter.end()


class RigWindow(QMainWindow):
    """The tool 3 window: sliders on the right, the live model on the left."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Imagehandler - Rig")
        self.resize(1180, 860)
        self.model: LiveModel | None = None
        self._sliders: dict[str, QSlider] = {}
        self._labels: dict[str, QLabel] = {}

        self.canvas = ModelCanvas(self)
        self.sliders_panel = QWidget(self)
        panel_layout = QVBoxLayout(self.sliders_panel)
        panel_layout.addWidget(QLabel("Parameters"))
        self._sliders_layout = QVBoxLayout()
        panel_layout.addLayout(self._sliders_layout)
        panel_layout.addStretch(1)
        self._build_sliders()

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.sliders_panel)

        row = QHBoxLayout()
        row.addWidget(self.canvas, 1)
        row.addWidget(scroll, 0)
        central = QWidget(self)
        central.setLayout(row)
        self.setCentralWidget(central)

        bar = QToolBar("file", self)
        self.addToolBar(bar)
        bar.addAction("Open PSD...", self.open_psd)
        bar.addAction("Open .vtmodel...", self.open_model)
        bar.addAction("Save .vtmodel...", self.save_model)
        bar.addSeparator()
        bar.addAction("Reset pose", self.reset_pose)
        self.physics_box = QCheckBox("Physics")
        self.physics_box.setChecked(True)
        self.physics_box.toggled.connect(self._toggle_physics)
        bar.addWidget(self.physics_box)

        self.setStatusBar(QStatusBar(self))
        self._status("Open a PSD (or a saved .vtmodel) to start rigging.")

        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60 Hz wall clock; a CPU frame may take longer
        self._timer.timeout.connect(self._tick)

        # -- tracking and output state ------------------------------------
        from ..core.output import OutputSettings

        self._output = OutputSettings()
        self.tracker = None
        self.audio = None
        self.mapper = None
        self.virtual_camera = None
        self._tracking_timer = QTimer(self)
        self._tracking_timer.setInterval(33)  # 30 fps camera analysis
        self._tracking_timer.timeout.connect(self._track_once)

        self._build_tracking_bar()

    # -- tracking controls ------------------------------------------------
    def _build_tracking_bar(self) -> QToolBar:
        bar = QToolBar("tracking", self)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, bar)
        self.camera_button = QPushButton("Start camera")
        self.camera_button.setCheckable(True)
        self.camera_button.toggled.connect(self._toggle_camera)
        bar.addWidget(self.camera_button)
        self.calibrate_button = QPushButton("Calibrate neutral pose")
        self.calibrate_button.clicked.connect(self.calibrate)
        self.calibrate_button.setEnabled(False)
        bar.addWidget(self.calibrate_button)
        self.audio_button = QPushButton("Mic lip-sync")
        self.audio_button.setCheckable(True)
        self.audio_button.toggled.connect(self._toggle_audio)
        bar.addWidget(self.audio_button)
        bar.addSeparator()
        from PySide6.QtWidgets import QComboBox

        bar.addWidget(QLabel(" Output "))
        self.output_combo = QComboBox()
        self.output_combo.addItem("Transparent window", "transparent")
        self.output_combo.addItem("Chroma key green", "chroma")
        self.output_combo.addItem("Solid background", "solid")
        self.output_combo.currentIndexChanged.connect(self._output_changed)
        bar.addWidget(self.output_combo)
        self.camera_button.setEnabled(False)
        self.addToolBar(bar)
        return bar

    def _toggle_camera(self, enabled: bool) -> None:
        if not enabled:
            self._tracking_timer.stop()
            if self.tracker is not None:
                self.tracker.close()
                self.tracker = None
            self.calibrate_button.setEnabled(False)
            self._status("camera stopped")
            return
        from ..core.live import LiveModel as _Live  # noqa: F401  (keeps the import local)
        from ..core.tracker import FaceMapper, WebcamTracker

        tracker = WebcamTracker()
        if not tracker.open():
            self.camera_button.setChecked(False)
            self._status(tracker.last_error or "camera could not be opened")
            return
        self.tracker = tracker
        self.mapper = FaceMapper()
        self.calibrate_button.setEnabled(True)
        self._tracking_timer.start()
        self._status("camera running - press 'Calibrate neutral pose' while looking at the screen")

    def _toggle_audio(self, enabled: bool) -> None:
        if not enabled:
            if self.audio is not None:
                self.audio.close()
                self.audio = None
            self._status("microphone stopped")
            return
        from ..core.audio import Microphone

        microphone = Microphone()
        if not microphone.open():
            self.audio_button.setChecked(False)
            self._status(microphone.last_error or "microphone could not be opened")
            return
        self.audio = microphone
        self._status("microphone running (opens the mouth on top of camera tracking)")

    def calibrate(self) -> None:
        if self.tracker is None or self.mapper is None:
            self._status("start the camera first")
            return
        observation = self.tracker.read()
        if observation is None or not observation.found:
            self._status("no face visible - look at the camera and try again")
            return
        self.mapper.calibrate(observation)
        self._status("neutral pose calibrated")

    def _track_once(self) -> None:
        if self.tracker is None or self.model is None:
            return
        observation = self.tracker.read()
        if observation is not None and self.mapper is not None:
            seen = self.model.apply_observation(observation, self.mapper)
            if not seen:
                self._status("face lost - holding the last pose")
        if self.audio is not None:
            self.model.apply_audio(self.audio.read())

    def _output_changed(self) -> None:
        from ..core.output import OutputSettings

        if self.model is None:
            return
        mode = self.output_combo.currentData()
        self._output = OutputSettings(background=mode)
        self._status(f"output: {self._output.describe()}")

    # -- sliders ----------------------------------------------------------
    def _build_sliders(self) -> None:
        current_group = None
        for definition in DEFS:
            if definition.group != current_group:
                current_group = definition.group
                heading = QLabel(definition.group.title())
                heading.setStyleSheet("font-weight: bold; margin-top: 6px;")
                self._sliders_layout.addWidget(heading)
            row = QHBoxLayout()
            name = QLabel(definition.label)
            name.setFixedWidth(110)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 1000)
            slider.setValue(self._to_slider(definition, definition.default))
            slider.valueChanged.connect(
                lambda _value, key=definition.id: self._on_slider(key)
            )
            readout = QLabel(self._format(definition, definition.default))
            readout.setFixedWidth(52)
            row.addWidget(name)
            row.addWidget(slider, 1)
            row.addWidget(readout)
            self._sliders_layout.addLayout(row)
            self._sliders[definition.id] = slider
            self._labels[definition.id] = readout

    @staticmethod
    def _to_slider(definition, value: float) -> int:
        span = definition.maximum - definition.minimum
        if span <= 0:
            return 0
        return int(round((value - definition.minimum) / span * 1000))

    @staticmethod
    def _from_slider(definition, position: int) -> float:
        span = definition.maximum - definition.minimum
        return definition.minimum + (position / 1000.0) * span

    @staticmethod
    def _format(definition, value: float) -> str:
        return f"{value:.2f}" if definition.maximum <= 2 else f"{value:.0f}"

    def _on_slider(self, key: str) -> None:
        definition = next(d for d in DEFS if d.id == key)
        value = self._from_slider(definition, self._sliders[key].value())
        self._labels[key].setText(self._format(definition, value))
        if self.model is not None:
            self.model.params[key] = value
            # Render immediately so dragging feels direct even if the timer stalls.
            self._render_now()

    def _sync_sliders(self) -> None:
        if self.model is None:
            return
        for definition in DEFS:
            value = self.model.params[definition.id]
            slider = self._sliders[definition.id]
            slider.blockSignals(True)
            slider.setValue(self._to_slider(definition, value))
            slider.blockSignals(False)
            self._labels[definition.id].setText(self._format(definition, value))

    # -- model lifecycle --------------------------------------------------
    def set_model(self, model: LiveModel) -> None:
        self.model = model
        model.physics_enabled = self.physics_box.isChecked()
        self.camera_button.setEnabled(True)
        self._sync_sliders()
        self._render_now()
        self._timer.start()
        backend = type(model.renderer).__name__
        speed = "GPU" if "Gpu" in backend else "software"
        self._status(
            f"{model.name}: {len(model.meshes)} meshes, {model.size[0]}x{model.size[1]}, "
            f"{speed} renderer"
        )

    def open_psd(self, path: str | None = None) -> None:
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open PSD", "", "Photoshop (*.psd)")
        if not path:
            return
        try:
            stack = load_psd(path)
            model = LiveModel.from_stack(stack, name=Path(path).stem)
        except Exception as exc:
            QMessageBox.critical(self, "Could not rig this PSD", str(exc))
            return
        self.set_model(model)

    def open_model(self, path: str | None = None) -> None:
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open model", "", "Model (*.vtmodel)")
        if not path:
            return
        try:
            model = LiveModel.from_bundle(load_model(path))
        except Exception as exc:
            QMessageBox.critical(self, "Could not open model", str(exc))
            return
        self.set_model(model)

    def save_model(self, path: str | None = None) -> None:
        if self.model is None:
            return
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save model", "character.vtmodel", "Model (*.vtmodel)")
        if not path:
            return
        try:
            save_model(self.model.to_bundle(), Path(path))
        except Exception as exc:
            QMessageBox.critical(self, "Could not save", str(exc))
            return
        self._status(f"saved {path}")

    def reset_pose(self) -> None:
        if self.model is None:
            return
        self.model.reset()
        self._sync_sliders()
        self._render_now()

    def _toggle_physics(self, enabled: bool) -> None:
        if self.model is not None:
            self.model.physics_enabled = enabled

    # -- frame loop -------------------------------------------------------
    def _tick(self) -> None:
        if self.model is None:
            return
        self.model.pose(dt=1 / 60)
        self._show_frame()

    def _render_now(self) -> None:
        if self.model is None:
            return
        self.model.pose(dt=0.0)
        self._show_frame()

    def _show_frame(self) -> None:
        assert self.model is not None
        self.canvas.set_frame(self.model.frame())

    def _status(self, text: str) -> None:
        self.statusBar().showMessage(text)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self._tracking_timer.stop()
        if self.tracker is not None:
            self.tracker.close()
        if self.audio is not None:
            self.audio.close()
        super().closeEvent(event)
