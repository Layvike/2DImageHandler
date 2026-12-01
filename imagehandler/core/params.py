"""Parameters: the vocabulary a rig and a tracker share.

The IDs and ranges are the Live2D-compatible ones the brief asks for, so a rig
can be exported to tools that speak that language and a tracker can be mapped
onto it without translation tables.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ParamDef:
    id: str
    label: str
    minimum: float
    maximum: float
    default: float = 0.0
    group: str = "face"

    def clamp(self, value: float) -> float:
        if self.maximum <= self.minimum:
            return self.default
        return float(min(max(value, self.minimum), self.maximum))

    def normalised(self, value: float) -> float:
        """Map a value to ``-1..1`` (or ``0..1`` for one-sided parameters)."""
        if self.maximum == self.minimum:
            return 0.0
        mid = (self.maximum + self.minimum) / 2.0
        half = (self.maximum - self.minimum) / 2.0
        return float((value - mid) / half)


DEFS: tuple[ParamDef, ...] = (
    # head
    ParamDef("ParamAngleX", "Head yaw", -30, 30, 0, "head"),
    ParamDef("ParamAngleY", "Head pitch", -30, 30, 0, "head"),
    ParamDef("ParamAngleZ", "Head roll", -30, 30, 0, "head"),
    # eyes
    ParamDef("ParamEyeLOpen", "Left eye open", 0, 1, 1, "eyes"),
    ParamDef("ParamEyeROpen", "Right eye open", 0, 1, 1, "eyes"),
    ParamDef("ParamEyeBallX", "Gaze X", -1, 1, 0, "eyes"),
    ParamDef("ParamEyeBallY", "Gaze Y", -1, 1, 0, "eyes"),
    # brows
    ParamDef("ParamBrowLY", "Left brow", -1, 1, 0, "brows"),
    ParamDef("ParamBrowRY", "Right brow", -1, 1, 0, "brows"),
    # mouth
    ParamDef("ParamMouthOpenY", "Mouth open", 0, 1, 0, "mouth"),
    ParamDef("ParamMouthForm", "Mouth form", -1, 1, 0, "mouth"),
    # body
    ParamDef("ParamBodyAngleX", "Body turn", -10, 10, 0, "body"),
    ParamDef("ParamBreath", "Breath", 0, 1, 0, "body"),
)

BY_ID: dict[str, ParamDef] = {definition.id: definition for definition in DEFS}


class ParameterState:
    """Live parameter values, with clamping and smoothing in one place.

    Smoothing lives here *once* on purpose: if the tracker and the renderer each
    smoothed, the result would be double-filtered and impossible to tune. The
    tracker writes raw values in, this object smooths them, the rig reads them.
    """

    def __init__(self) -> None:
        self.values: dict[str, float] = {d.id: d.default for d in DEFS}
        #: per-parameter smoothing time constant in seconds; 0 = no smoothing.
        self.smoothing: dict[str, float] = {d.id: 0.0 for d in DEFS}

    def __getitem__(self, key: str) -> float:
        return self.values[key]

    def __setitem__(self, key: str, value: float) -> None:
        definition = BY_ID.get(key)
        if definition is None:
            raise KeyError(f"unknown parameter {key!r}")
        self.values[key] = definition.clamp(float(value))

    def set(self, **kwargs: float) -> None:
        for key, value in kwargs.items():
            self[key] = value

    def snapshot(self) -> dict[str, float]:
        return dict(self.values)

    def reset(self) -> None:
        for definition in DEFS:
            self.values[definition.id] = definition.default

    def smooth_towards(self, target: dict[str, float], dt: float) -> None:
        """Exponential smoothing towards ``target`` with per-parameter time constants."""
        for key, wanted in target.items():
            tau = self.smoothing.get(key, 0.0)
            if tau <= 0.0:
                self[key] = wanted
                continue
            # Frame-rate independent: alpha depends on dt and tau only.
            alpha = 1.0 - float(np.exp(-max(dt, 0.0) / tau))
            current = self.values.get(key, BY_ID[key].default)
            self[key] = current + (wanted - current) * alpha


@dataclass
class Keyframe:
    """One value of one parameter at a normalised position ``-1..1``."""

    position: float
    value: float


@dataclass
class Curve:
    """Parameter -> mesh deformation keyed on one parameter.

    Curves are piecewise linear between keyframes and clamped outside the
    keyed range, which is what makes them safe to blend: a curve only moves
    vertices in proportion to its own parameter.
    """

    param: str
    keys: list[Keyframe] = field(default_factory=list)

    def add(self, position: float, value: float) -> None:
        self.keys.append(Keyframe(float(position), float(value)))
        self.keys.sort(key=lambda k: k.position)

    def evaluate(self, position: float) -> float:
        if not self.keys:
            return 0.0
        if position <= self.keys[0].position:
            return self.keys[0].value
        if position >= self.keys[-1].position:
            return self.keys[-1].value
        for left, right in zip(self.keys, self.keys[1:]):
            if left.position <= position <= right.position:
                span = right.position - left.position
                if span <= 1e-9:
                    return right.value
                t = (position - left.position) / span
                return left.value + (right.value - left.value) * t
        return self.keys[-1].value
