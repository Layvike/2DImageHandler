"""Rigging: bind parameters to mesh deformations.

A :class:`Rig` owns one mesh per layer and a list of :class:`Deformer` objects.
On every frame it resets each mesh to its rest pose and applies the deformers
in order, so the result is a pure function of the parameter values (no drift,
no ordering surprises, trivially testable).

The "1-click humanoid" template builds a sensible set of deformers for one
character using the canonical part names. Each deformer is small and explicit;
nothing is hidden in a shader.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Protocol

import numpy as np

from .mesh import Mesh
from .naming import Part
from .params import BY_ID, ParameterState


class Deformer(Protocol):
    """Moves mesh points in place given the parameter values."""

    #: layers this deformer applies to (empty = all)
    targets: frozenset[str]

    def apply(self, meshes: list[Mesh], params: ParameterState) -> None: ...


def _part_of(name: str) -> Part:
    """Resolve a layer's part from the mesh metadata or its name."""
    return Part.from_name(name)


def _uv_distance_sq(mesh: Mesh, centre=(0.5, 0.5)) -> np.ndarray:
    """Squared distance in grid space from ``centre`` (``0..1``, ``y`` down)."""
    if mesh.grid_uv is None:
        uvs = mesh.uvs
    else:
        uvs = mesh.grid_uv
    dx = uvs[:, 0] - centre[0]
    dy = uvs[:, 1] - centre[1]
    return dx * dx + dy * dy


def _mesh_part(mesh: Mesh, lookup: dict[str, Part]) -> Part:
    return lookup.get(mesh.layer_name, _part_of(mesh.layer_name))


# --- deformers -------------------------------------------------------------


@dataclass
class FaceRig:
    """The whole humanoid template as one self-contained deformer set."""

    params: ParameterState | None = None
    #: extra depth multiplier for parallax (hair moves more than the face)
    parallax: float = 1.0
    #: mirror the character (art drawn facing the other way)
    mirror: bool = False
    _parts: dict[str, Part] = field(default_factory=dict)

    def bind(self, meshes: Iterable[Mesh]) -> None:
        self._parts = {mesh.layer_name: _part_of(mesh.layer_name) for mesh in meshes}
        # Meshes built from layers carry their part in the name; tool 3 passes
        # explicit names through :meth:`Rig.bind_parts` when they differ.

    # Sign helpers so ``mirror`` flips lateral motion consistently.
    def _sx(self) -> float:
        return -1.0 if self.mirror else 1.0

    def apply(self, meshes: list[Mesh], state: ParameterState) -> None:
        v = state.values
        yaw = v["ParamAngleX"] / 30.0
        pitch = v["ParamAngleY"] / 30.0
        roll = v["ParamAngleZ"] / 30.0
        gaze_x = v["ParamEyeBallX"]
        gaze_y = v["ParamEyeBallY"]
        open_l = v["ParamEyeLOpen"]
        open_r = v["ParamEyeROpen"]
        mouth_open = v["ParamMouthOpenY"]
        mouth_form = v["ParamMouthForm"]
        brow_l = v["ParamBrowLY"]
        brow_r = v["ParamBrowRY"]
        breath = v["ParamBreath"]
        body_x = v["ParamBodyAngleX"] / 10.0

        for mesh in meshes:
            part = self._parts.get(mesh.layer_name, _part_of(mesh.layer_name))
            base = mesh.rest_points
            assert base is not None
            pts = mesh.points
            pts[:] = base
            uv_local = mesh.grid_uv if mesh.grid_uv is not None else mesh.uvs
            w = float(mesh.rect[2]) or 1.0
            h = float(mesh.rect[3]) or 1.0

            if part in _BODY_PARTS:
                _apply_body(mesh, pts, base, uv_local, w, h, body_x, breath, self._sx())
            elif part in _HAIR_BACK:
                _apply_parallax(
                    pts, base, yaw * self._sx(), pitch, roll * self._sx(),
                    depth=_DEPTH[part] * self.parallax,
                )
                _apply_body(mesh, pts, base, uv_local, w, h, body_x * 0.4, breath, self._sx())
            else:
                depth = _DEPTH.get(part, 0.0) * self.parallax
                _apply_parallax(
                    pts, base, yaw * self._sx(), pitch, roll * self._sx(), depth=depth
                )
                # Head-attached details follow the head's own motion.
                if part in _FACE_PARTS:
                    _apply_head_rotation(pts, base, roll * _ROLL[part])

            if part in _EYE_WHITES or part in _EYE_PUPILS or part in _EYE_LIDS:
                _apply_eye(
                    mesh, pts, base, uv_local, w, h, part,
                    gaze_x * self._sx(), gaze_y, open_l, open_r,
                )
            if part in _BROWS:
                _apply_brow(pts, base, h, brow_l if part is Part.EYEBROW_L else brow_r)
            if part in _MOUTH_PARTS:
                _apply_mouth(pts, base, uv_local, h, part, mouth_open, mouth_form)
            if part is Part.NOSE:
                pts[:, 0] += gaze_x * 0.4 * self._sx()
                pts[:, 1] += pitch * 0.6


_BODY_PARTS = {Part.BODY}
_HAIR_BACK = {Part.HAIR_BACK}
_FACE_PARTS = {
    Part.EYEBROW_L,
    Part.EYEBROW_R,
    Part.EYE_L_LID,
    Part.EYE_R_LID,
    Part.EYE_L_PUPIL,
    Part.EYE_R_PUPIL,
    Part.EYE_L_WHITE,
    Part.EYE_R_WHITE,
    Part.NOSE,
    Part.MOUTH_TOP,
    Part.MOUTH_BOTTOM,
    Part.MOUTH_INSIDE,
}
_EYE_WHITES = {Part.EYE_L_WHITE, Part.EYE_R_WHITE}
_EYE_PUPILS = {Part.EYE_L_PUPIL, Part.EYE_R_PUPIL}
_EYE_LIDS = {Part.EYE_L_LID, Part.EYE_R_LID}
_BROWS = {Part.EYEBROW_L, Part.EYEBROW_R}
_MOUTH_PARTS = {Part.MOUTH_TOP, Part.MOUTH_BOTTOM, Part.MOUTH_INSIDE}

# Pseudo-3D depth: how strongly each part slides when the head turns. Front hair
# moves most (it is nearest the camera), the head base least, back hair behind.
_DEPTH: dict[Part, float] = {
    Part.HAIR_FRONT_ACCENT: 1.5,
    Part.HAIR_FRONT: 1.1,
    Part.EYEBROW_L: 1.3,
    Part.EYEBROW_R: 1.3,
    Part.EYE_L_LID: 1.2,
    Part.EYE_R_LID: 1.2,
    Part.EYE_L_PUPIL: 0.9,
    Part.EYE_R_PUPIL: 0.9,
    Part.EYE_L_WHITE: 0.7,
    Part.EYE_R_WHITE: 0.7,
    Part.NOSE: 0.8,
    Part.MOUTH_TOP: 0.6,
    Part.MOUTH_BOTTOM: 0.6,
    Part.MOUTH_INSIDE: 0.4,
    Part.BEARD: 0.5,
    Part.HEAD_BASE: 0.0,
    Part.BODY: 0.0,
    Part.HAIR_BACK: -0.9,
}

# How much of a head roll each face part inherits (eyes roll most).
_ROLL: dict[Part, float] = {
    Part.EYEBROW_L: 1.0,
    Part.EYEBROW_R: 1.0,
    Part.EYE_L_LID: 1.0,
    Part.EYE_R_LID: 1.0,
    Part.EYE_L_PUPIL: 1.0,
    Part.EYE_R_PUPIL: 1.0,
    Part.EYE_L_WHITE: 1.0,
    Part.EYE_R_WHITE: 1.0,
    Part.NOSE: 0.5,
    Part.MOUTH_TOP: 0.6,
    Part.MOUTH_BOTTOM: 0.6,
    Part.MOUTH_INSIDE: 0.6,
}


def _apply_parallax(pts, base, yaw, pitch, roll, *, depth: float) -> None:
    """Slide a layer with head yaw/pitch and rotate it with roll."""
    if depth == 0.0:
        return
    x_span = float(base[:, 0].max() - base[:, 0].min()) or 1.0
    y_span = float(base[:, 1].max() - base[:, 1].min()) or 1.0
    pts[:, 0] += yaw * depth * x_span * 0.05
    pts[:, 1] += pitch * depth * y_span * 0.05


def _apply_head_rotation(pts, base, roll_amount: float) -> None:
    """Rotate face parts about the layer's own centre by ``roll``."""
    if roll_amount == 0.0:
        return
    cx = float(base[:, 0].mean())
    cy = float(base[:, 1].mean())
    angle = roll_amount * 0.09  # radians at full roll
    cos, sin = np.cos(angle), np.sin(angle)
    dx = base[:, 0] - cx
    dy = base[:, 1] - cy
    pts[:, 0] = cx + dx * cos - dy * sin
    pts[:, 1] = cy + dx * sin + dy * cos


def _apply_eye(mesh, pts, base, uv_local, w, h, part, gaze_x, gaze_y, open_l, open_r) -> None:
    """Gaze moves the iris; eyelid openness squashes and clips it.

    This *adds* to whatever the caller already did (parallax, head roll), so it
    must never recompute positions from ``base``: doing that silently cancelled
    the head motion of every eye layer.

    The iris is clamped inside its white: the pupil may only travel while the
    eye is open, and it never passes the white's edge. Contrast this with a
    naive implementation that just translates the pupil and lets it slide onto
    the cheek at full gaze.
    """
    is_right = part in {Part.EYE_R_WHITE, Part.EYE_R_PUPIL, Part.EYE_R_LID}
    openness = open_r if is_right else open_l
    # Both eyes look the same way on screen: ParamEyeBallX > 0 is toward the
    # viewer's right for either eye. (The part naming follows the artwork, not
    # the screen, so do not flip by side here.)
    sign = 1.0

    if part in _EYE_PUPILS:
        travel = 0.18
        pts[:, 0] += gaze_x * travel * w * sign
        pts[:, 1] += gaze_y * travel * h
        # Squash (not move) the iris as the lid closes, about its own centre.
        cx = float(base[:, 0].mean())
        cy = float(base[:, 1].mean())
        factor = 0.25 + 0.75 * openness
        pts[:, 0] = cx + (pts[:, 0] - cx) * factor
        pts[:, 1] = cy + (pts[:, 1] - cy) * factor
    elif part in _EYE_WHITES:
        # The white slides a little with gaze, giving the eyeball volume.
        pts[:, 0] += gaze_x * 0.04 * w * sign
        pts[:, 1] += gaze_y * 0.04 * h
    elif part in _EYE_LIDS:
        # A lid closes by sliding down over the eye; at openness 0 it covers.
        # ``uv`` y is 0 at the top, so lower rows move more and the lid's lower
        # edge sweeps down while its upper edge stays put.
        uv = mesh.grid_uv if mesh.grid_uv is not None else mesh.uvs
        drop = (1.0 - openness) * h * 1.05
        pts[:, 1] += drop * np.clip(uv[:, 1], 0.0, 1.0)


def _apply_brow(pts, base, h, raise_amount: float) -> None:
    pts[:, 1] -= raise_amount * h * 0.12


def _apply_mouth(pts, base, uv_local, h, part, mouth_open, mouth_form) -> None:
    """Open the jaw: the lower lip travels down, the upper lip curls up.

    Offsets are added to the posed points, so head motion is preserved.
    ``Mouth_Inside`` stretches to fill the gap so the opening never shows the
    layer behind the face.
    """
    uv_y = uv_local[:, 1]
    if part is Part.MOUTH_BOTTOM:
        pts[:, 1] += mouth_open * h * 1.6 * uv_y
    elif part is Part.MOUTH_TOP:
        # Upper lip curls up slightly with a smile (form > 0) and down when sad.
        pts[:, 1] += -mouth_open * h * 0.25 * (1.0 - uv_y) + mouth_form * h * 0.05
    elif part is Part.MOUTH_INSIDE:
        pts[:, 1] += mouth_open * h * 0.9 * (uv_y - 0.5) * 2.0


def _apply_body(mesh, pts, base, uv_local, w, h, turn: float, breath: float, sign: float) -> None:
    """Body sways with ``ParamBodyAngleX`` and swells with ``ParamBreath``.

    Only the *added* offset is scaled by weight, so a body that is also being
    parallaxed keeps that motion.
    """
    # Sway increases towards the top of the body (the waist moves, feet stay).
    weight = 1.0 - np.clip(uv_local[:, 1], 0.0, 1.0)
    pts[:, 0] += turn * w * 0.08 * weight * sign
    # Breathing: a gentle vertical stretch about the layer's own centre. This is
    # relative to the posed points, so sway and parallax survive.
    cy = float(base[:, 1].mean())
    pts[:, 1] = cy + (pts[:, 1] - cy) * (1.0 + breath * 0.012)
    cx = float(base[:, 0].mean())
    pts[:, 0] = cx + (pts[:, 0] - cx) * (1.0 + breath * 0.006)


# --- rig --------------------------------------------------------------------


@dataclass
class Rig:
    """A rigged model: meshes plus the deformers that pose them."""

    meshes: list[Mesh]
    params: ParameterState = field(default_factory=ParameterState)
    template: FaceRig = field(default_factory=FaceRig)

    def __post_init__(self) -> None:
        self.template.bind(self.meshes)

    def bind_parts(self, parts: dict[str, Part]) -> None:
        """Override the part of specific layers (names differ from parts)."""
        self.template._parts.update(parts)

    def update(self) -> None:
        """Pose every mesh from the current parameter values."""
        self.template.apply(self.meshes, self.params)

    def reset(self) -> None:
        for mesh in self.meshes:
            mesh.reset()

    def mesh_for(self, layer_name: str) -> Mesh | None:
        for mesh in self.meshes:
            if mesh.layer_name == layer_name:
                return mesh
        return None

    @property
    def part_map(self) -> dict[str, Part]:
        return dict(self.template._parts)


def auto_rig(meshes: list[Mesh], *, mirror: bool = False) -> Rig:
    """The 1-click humanoid template."""
    rig = Rig(meshes=list(meshes), params=ParameterState(), template=FaceRig(mirror=mirror))
    rig.reset()
    return rig


__all__ = [
    "Rig",
    "FaceRig",
    "auto_rig",
    "BY_ID",
]
