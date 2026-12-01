"""Face tracking: webcam -> rig parameters.

Uses MediaPipe's Face Landmarker Tasks API (478 landmarks + 52 blendshapes +
a 4x4 head transform). Three pieces, deliberately separate:

* :class:`FaceObservation` — the raw per-frame numbers, in neutral units.
* :class:`FaceMapper` — observation -> parameter targets, with a **calibration**
  offset so "looking at the camera" is zero rather than whatever the user's
  resting face happens to measure. Without calibration a neutral pose registers
  as a permanent squint or head tilt.
* :class:`WebcamTracker` — camera capture and MediaPipe plumbing.

The mapper is pure and testable without a camera; the tracker is thin.
Smoothing lives in :class:`~imagehandler.core.params.ParameterState`, not here,
so the tracker and renderer cannot double-filter a signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Blendshape names we consume, verified against mediapipe 1.2.3.
BLINK_L = "eyeBlinkLeft"
BLINK_R = "eyeBlinkRight"
LOOK_IN_L = "eyeLookInLeft"
LOOK_IN_R = "eyeLookInRight"
LOOK_OUT_L = "eyeLookOutLeft"
LOOK_OUT_R = "eyeLookOutRight"
LOOK_UP_L = "eyeLookUpLeft"
LOOK_UP_R = "eyeLookUpRight"
LOOK_DOWN_L = "eyeLookDownLeft"
LOOK_DOWN_R = "eyeLookDownRight"
JAW_OPEN = "jawOpen"
SMILE_L = "mouthSmileLeft"
SMILE_R = "mouthSmileRight"
FROWN_L = "mouthFrownLeft"
FROWN_R = "mouthFrownRight"
BROW_OUTER_L = "browOuterUpLeft"
BROW_OUTER_R = "browOuterUpRight"
BROW_INNER = "browInnerUp"

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "assets" / "models" / "face_landmarker.task"


@dataclass
class FaceObservation:
    """One frame of face measurements, in neutral units.

    Angles are degrees; blink/mouth/brow/gaze are 0..1-ish blendshape values.
    """

    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    blink_l: float = 0.0
    blink_r: float = 0.0
    gaze_x: float = 0.0  # -1 (left) .. +1 (right)
    gaze_y: float = 0.0  # -1 (down) .. +1 (up)
    jaw_open: float = 0.0
    smile: float = 0.0  # -1 frown .. +1 smile
    brow_l: float = 0.0  # -1 .. +1
    brow_r: float = 0.0
    found: bool = False


def _blend(blendshapes: dict[str, float], name: str) -> float:
    return float(blendshapes.get(name, 0.0))


def observation_from_blendshapes(blendshapes, matrix: np.ndarray | None) -> FaceObservation:
    """Turn MediaPipe's output into a :class:`FaceObservation`.

    MediaPipe reports blendshapes as a list of objects with ``category_name`` and
    ``score``; a plain dict is also accepted so tests need no MediaPipe.
    """
    if blendshapes is None:
        return FaceObservation(found=False)
    if not isinstance(blendshapes, dict):
        blendshapes = {category.category_name: category.score for category in blendshapes}

    yaw = pitch = roll = 0.0
    if matrix is not None:
        yaw, pitch, roll = _angles_from_matrix(np.asarray(matrix, np.float64))

    look_x = (_blend(blendshapes, LOOK_OUT_L) + _blend(blendshapes, LOOK_IN_R)) - (
        _blend(blendshapes, LOOK_IN_L) + _blend(blendshapes, LOOK_OUT_R)
    )
    look_y = (_blend(blendshapes, LOOK_UP_L) + _blend(blendshapes, LOOK_UP_R)) - (
        _blend(blendshapes, LOOK_DOWN_L) + _blend(blendshapes, LOOK_DOWN_R)
    )
    smile = (_blend(blendshapes, SMILE_L) + _blend(blendshapes, SMILE_R)) - (
        _blend(blendshapes, FROWN_L) + _blend(blendshapes, FROWN_R)
    )
    brow_l = _blend(blendshapes, BROW_OUTER_L) + 0.5 * _blend(blendshapes, BROW_INNER)
    brow_r = _blend(blendshapes, BROW_OUTER_R) + 0.5 * _blend(blendshapes, BROW_INNER)

    return FaceObservation(
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        blink_l=_blend(blendshapes, BLINK_L),
        blink_r=_blend(blendshapes, BLINK_R),
        gaze_x=float(np.clip(look_x, -1.0, 1.0)),
        gaze_y=float(np.clip(look_y, -1.0, 1.0)),
        jaw_open=_blend(blendshapes, JAW_OPEN),
        smile=float(np.clip(smile, -1.0, 1.0)),
        brow_l=float(np.clip(brow_l, -1.0, 1.0)),
        brow_r=float(np.clip(brow_r, -1.0, 1.0)),
        found=True,
    )


def _angles_from_matrix(matrix: np.ndarray) -> tuple[float, float, float]:
    """Yaw/pitch/roll in degrees from MediaPipe's 4x4 face transform.

    The rotation part is read as a standard right-handed rotation; yaw is taken
    from the forward axis, and the ordering is chosen so that turning the head to
    *your* left gives a positive yaw, which is the sign a viewer perceives.
    """
    rotation = matrix[:3, :3]
    # Orthonormalise lightly: tracker output is already a rotation, but rounding
    # to float16 in the model can push it a hair off.
    for _ in range(2):
        rotation = (rotation + np.linalg.inv(rotation).T) / 2.0

    sy = math.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
    if sy > 1e-6:
        x_angle = math.atan2(rotation[2, 1], rotation[2, 2])
        y_angle = math.atan2(-rotation[2, 0], sy)
        z_angle = math.atan2(rotation[1, 0], rotation[0, 0])
    else:  # gimbal lock
        x_angle = math.atan2(-rotation[1, 2], rotation[1, 1])
        y_angle = math.atan2(-rotation[2, 0], sy)
        z_angle = 0.0
    return (math.degrees(y_angle), math.degrees(x_angle), math.degrees(z_angle))


@dataclass
class FaceMapper:
    """Observation -> parameter targets, with calibration and gain.

    ``calibrate(observation)`` records the user's neutral pose; every later
    frame is reported relative to it. ``gains`` lets a user make the avatar more
    expressive than they are without changing the tracker.
    """

    offset: FaceObservation = field(default_factory=FaceObservation)
    gains: dict[str, float] = field(
        default_factory=lambda: {
            "head": 1.0,
            "gaze": 1.0,
            "blink": 1.0,
            "brow": 1.0,
            "mouth": 1.0,
            "body": 0.5,
        }
    )
    #: eyes are treated as closed above this blink score
    blink_threshold: float = 0.55
    calibrated: bool = False

    def calibrate(self, observation: FaceObservation) -> None:
        self.offset = FaceObservation(
            yaw=observation.yaw,
            pitch=observation.pitch,
            roll=observation.roll,
            gaze_x=observation.gaze_x,
            gaze_y=observation.gaze_y,
            brow_l=observation.brow_l,
            brow_r=observation.brow_r,
            smile=observation.smile,
        )
        self.calibrated = True

    def map(self, observation: FaceObservation) -> dict[str, float]:
        """The full parameter target set for one observation."""
        if not observation.found:
            return {}

        yaw = (observation.yaw - self.offset.yaw) * self.gains["head"]
        pitch = (observation.pitch - self.offset.pitch) * self.gains["head"]
        roll = (observation.roll - self.offset.roll) * self.gains["head"]
        gaze_x = (observation.gaze_x - self.offset.gaze_x) * self.gains["gaze"]
        gaze_y = (observation.gaze_y - self.offset.gaze_y) * self.gains["gaze"]
        brow_l = (observation.brow_l - self.offset.brow_l) * self.gains["brow"]
        brow_r = (observation.brow_r - self.offset.brow_r) * self.gains["brow"]
        smile = (observation.smile - self.offset.smile) * self.gains["mouth"]

        blink_l = observation.blink_l * self.gains["blink"]
        blink_r = observation.blink_r * self.gains["blink"]

        return {
            "ParamAngleX": yaw,
            "ParamAngleY": -pitch,  # screen +y is down; nodding up is negative
            "ParamAngleZ": -roll,
            "ParamEyeLOpen": float(np.clip(1.0 - blink_l / max(self.blink_threshold, 1e-3), 0.0, 1.0)),
            "ParamEyeROpen": float(np.clip(1.0 - blink_r / max(self.blink_threshold, 1e-3), 0.0, 1.0)),
            "ParamEyeBallX": gaze_x,
            "ParamEyeBallY": gaze_y,
            "ParamBrowLY": brow_l,
            "ParamBrowRY": brow_r,
            "ParamMouthOpenY": float(np.clip(observation.jaw_open * 1.4, 0.0, 1.0)) * self.gains["mouth"],
            "ParamMouthForm": smile,
            "ParamBodyAngleX": float(np.clip(yaw * 0.3, -10.0, 10.0)) * self.gains["body"],
        }


class WebcamTracker:
    """Owns the camera and a MediaPipe Face Landmarker.

    ``open()`` reports why it failed (no camera, missing model) rather than
    raising into the UI, and ``read()`` returns ``None`` when no face is visible
    so the renderer can hold the last pose instead of snapping to neutral.
    """

    def __init__(
        self,
        *,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        model_path: str | Path | None = None,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL
        self.capture = None
        self.landmarker = None
        self.last_error: str | None = None
        self.frames_seen = 0
        self.faces_seen = 0

    # -- lifecycle --------------------------------------------------------
    def open(self) -> bool:
        """Start the camera and model. Returns ``False`` and sets ``last_error``."""
        self.close()
        try:
            import cv2
        except Exception as exc:  # pragma: no cover - dependency guard
            self.last_error = f"OpenCV is not available: {exc}"
            return False

        capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            # CAP_DSHOW is Windows-specific; fall back to the default backend.
            capture = cv2.VideoCapture(self.camera_index)
        if not capture.isOpened():
            capture.release()
            self.last_error = f"camera {self.camera_index} could not be opened"
            return False
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FPS, self.fps)
        self.capture = capture

        if not self.model_path.exists():
            self.last_error = (
                f"face model missing at {self.model_path}\n"
                "Download face_landmarker.task (see README) into assets/models/"
            )
            self.close()
            return False
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except Exception as exc:  # pragma: no cover - dependency guard
            self.last_error = f"MediaPipe is not available: {exc}"
            self.close()
            return False

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self._mp = mp
        self.last_error = None
        return True

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

    def __enter__(self) -> "WebcamTracker":
        self.open()
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # -- capture ----------------------------------------------------------
    def grab_frame(self) -> np.ndarray | None:
        """Read one BGR frame from the camera (``None`` if the read failed)."""
        if self.capture is None:
            return None
        ok, frame = self.capture.read()
        if not ok or frame is None:
            return None
        self.frames_seen += 1
        return frame

    def observe(self, frame: np.ndarray, *, timestamp_ms: int = 0) -> FaceObservation:
        """Run the landmarker on a BGR frame and map it to an observation."""
        if self.landmarker is None:
            return FaceObservation(found=False)
        import cv2

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, int(timestamp_ms))
        if not result.face_blendshapes:
            return FaceObservation(found=False)
        self.faces_seen += 1
        matrix = (
            np.array(result.facial_transformation_matrixes[0])
            if result.facial_transformation_matrixes
            else None
        )
        return observation_from_blendshapes(result.face_blendshapes[0], matrix)

    def read(self, *, timestamp_ms: int | None = None) -> FaceObservation | None:
        """Grab and analyse one frame end to end."""
        import time

        frame = self.grab_frame()
        if frame is None:
            return None
        if timestamp_ms is None:
            timestamp_ms = int(time.monotonic() * 1000)
        return self.observe(frame, timestamp_ms=timestamp_ms)


__all__ = [
    "FaceObservation",
    "FaceMapper",
    "WebcamTracker",
    "observation_from_blendshapes",
    "DEFAULT_MODEL",
]
