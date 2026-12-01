"""Triangulated 2D "art meshes": the deformable geometry of one layer.

Every layer becomes a :class:`Mesh`: a grid of control points covering the
layer's bounds, triangulated, with UVs pointing into the layer texture. The rig
moves the points; the renderer draws the triangles with the texture sampled
between them, which is exactly how Live2D art meshes work.

Coordinate spaces, stated once:

* **document space** — pixels, origin at the top-left, ``+y`` down. Matches
  :class:`~imagehandler.core.layers.Layer` bounds and PSD rectangles.
* **texture space** — ``0..1`` over the layer's own cropped pixels.
* **view space** — ``-1..1``, ``+y`` up, used by the renderer.

Points are stored in document space and converted at render time, so a rig
never has to think about the camera.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .layers import Layer


@dataclass
class Mesh:
    """A triangulated, textured patch for one layer."""

    layer_name: str
    #: control points, ``(n, 2)`` float32, document space.
    points: np.ndarray
    #: ``(m, 3)`` int32 triangle indices into ``points``.
    triangles: np.ndarray
    #: ``(n, 2)`` float32 UVs into the layer texture.
    uvs: np.ndarray
    #: where the layer's pixels live in the document: ``(x, y, w, h)``.
    rect: tuple[int, int, int, int]
    #: rest positions, used by the rig as the neutral pose.
    rest_points: np.ndarray | None = None
    #: per-point grid coordinates in ``0..1`` (handy for deformers).
    grid_uv: np.ndarray | None = None
    #: row/column counts of the grid that generated the points.
    grid_shape: tuple[int, int] = (0, 0)
    #: optional baked display list (filled in by the core renderer cache)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.rest_points is None:
            self.rest_points = self.points.copy()

    # -- queries ----------------------------------------------------------
    @property
    def point_count(self) -> int:
        return int(self.points.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.triangles.shape[0])

    def bounds(self) -> tuple[float, float, float, float]:
        """``(x0, y0, x1, y1)`` of the current posed points."""
        if self.point_count == 0:
            return (0.0, 0.0, 0.0, 0.0)
        x = self.points[:, 0]
        y = self.points[:, 1]
        return (float(x.min()), float(y.min()), float(x.max()), float(y.max()))

    def reset(self) -> None:
        """Return to the rest pose."""
        assert self.rest_points is not None
        self.points[...] = self.rest_points

    def copy(self) -> "Mesh":
        return Mesh(
            layer_name=self.layer_name,
            points=self.points.copy(),
            triangles=self.triangles.copy(),
            uvs=self.uvs.copy(),
            rect=self.rect,
            rest_points=None if self.rest_points is None else self.rest_points.copy(),
            grid_uv=None if self.grid_uv is None else self.grid_uv.copy(),
            grid_shape=self.grid_shape,
            meta=dict(self.meta),
        )


def grid_mesh(
    layer: Layer,
    *,
    cols: int = 0,
    rows: int = 0,
    density: float = 0.02,
    min_cols: int = 2,
    max_cols: int = 24,
    rect: tuple[int, int, int, int] | None = None,
) -> Mesh:
    """Build a regular grid mesh over ``rect`` (defaults to the layer bounds).

    ``rect`` is ``(x, y, w, h)`` document pixels; note this is not ``Layer.bbox``
    (which is ``x0, y0, x1, y1``) — use :attr:`Layer.trimmed_rect` for that.

    ``cols``/``rows`` pin the subdivision; otherwise the cell size is
    ``density * max(w, h)`` clamped to ``min_cols..max_cols`` per axis. A face
    wants a coarse grid (few control points are easy to animate); hair wants a
    finer one along its length.
    """
    box = rect or layer.trimmed_rect
    if box is None:
        raise ValueError(f"layer {layer.name!r} has no pixels to mesh")
    x, y, w, h = box

    if cols <= 0:
        cell = max(8.0, density * max(w, h))
        cols = int(np.clip(round(w / cell), min_cols, max_cols))
    if rows <= 0:
        cell = max(8.0, density * max(h, w))
        rows = int(np.clip(round(h / cell), min_cols, max_cols))

    xs = np.linspace(x, x + w, cols + 1, dtype=np.float32)
    ys = np.linspace(y, y + h, rows + 1, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    points = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)

    # UVs live in the *cropped* texture, so normalise against the rect.
    us = np.linspace(0.0, 1.0, cols + 1, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, rows + 1, dtype=np.float32)
    gu, gv = np.meshgrid(us, vs)
    uvs = np.stack([gu.ravel(), gv.ravel()], axis=1).astype(np.float32)

    triangles = []
    for row in range(rows):
        for col in range(cols):
            i0 = row * (cols + 1) + col
            i1 = i0 + 1
            i2 = i0 + (cols + 1)
            i3 = i2 + 1
            triangles.append((i0, i1, i3))
            triangles.append((i0, i3, i2))

    return Mesh(
        layer_name=layer.name,
        points=points,
        triangles=np.asarray(triangles, np.int32),
        uvs=uvs,
        rect=(x, y, w, h),
        grid_uv=uvs.copy(),  # the grid is regular, so grid coords are the UVs
        grid_shape=(rows, cols),
    )


def delaunay_mesh(layer: Layer, *, spacing: float, margin: float = 2.0) -> Mesh:
    """Mesh a *mask-shaped* layer by triangulating a jittered point set.

    A rectangular grid drawn over a hand-shaped layer is wasteful (most cells
    are transparent) and, worse, its rectangle edge cuts a straight line across
    soft shapes. This variant samples the opaque area, adds a denser ring just
    inside the boundary, and triangulates with Delaunay, so the mesh hugs the
    art. Useful for hair strands and capes, where most of the layer is empty.
    """
    from scipy.spatial import Delaunay

    import cv2

    box = layer.trimmed_rect
    if box is None:
        raise ValueError(f"layer {layer.name!r} has no pixels to mesh")
    x, y, w, h = box
    alpha = layer.img[y : y + h, x : x + w, 3]
    mask = (alpha > 0).astype(np.uint8)

    ys, xs = np.mgrid[0:h, 0:w]
    inner = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
    # Sample interior on a spacing grid, then always keep the boundary ring so
    # the silhouette is preserved exactly.
    step = max(2, int(spacing))
    samples = inner & (xs % step == 0) & (ys % step == 0)
    edge = mask.astype(np.int8) - cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(np.int8)
    boundary = edge > 0
    keep = samples | boundary
    px = xs[keep].astype(np.float32) + x
    py = ys[keep].astype(np.float32) + y

    if len(px) < 3:
        return grid_mesh(layer, rect=box)

    pts = np.stack([px, py], axis=1)
    tri = Delaunay(pts)

    # Drop triangles whose centroid lands outside the mask (Delaunay fills the
    # convex hull, which for a crescent would invent geometry across the gap).
    centroids = pts[tri.simplices].mean(axis=1)
    cx = np.clip((centroids[:, 0] - x).astype(int), 0, w - 1)
    cy = np.clip((centroids[:, 1] - y).astype(int), 0, h - 1)
    inside = mask[cy, cx] > 0
    simplices = tri.simplices[inside].astype(np.int32)

    uvs = np.stack([(pts[:, 0] - x) / max(w, 1), (pts[:, 1] - y) / max(h, 1)], axis=1).astype(
        np.float32
    )
    return Mesh(
        layer_name=layer.name,
        points=pts.astype(np.float32),
        triangles=simplices,
        uvs=uvs,
        rect=(x, y, w, h),
        grid_uv=uvs.copy(),
        grid_shape=(0, 0),
        meta={"kind": "delaunay", "margin": margin},
    )


def build_meshes(
    layers: list[Layer],
    *,
    density: float = 0.02,
    per_part: dict[str, float] | None = None,
) -> list[Mesh]:
    """Build meshes for every non-empty layer, top-down order preserved.

    ``per_part`` maps a part value (``"Hair_Front"``) to a density override, so
    faces can be coarse and hair fine without special-casing names here.
    """
    per_part = per_part or {}
    meshes: list[Mesh] = []
    for layer in layers:
        if not layer.visible or layer.bbox is None:
            continue
        value = getattr(layer.part, "value", str(layer.part))
        meshes.append(grid_mesh(layer, density=per_part.get(value, density)))
    return meshes
