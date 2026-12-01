"""Meshes: triangulated, textured geometry for one layer at a time."""

from __future__ import annotations

import numpy as np
import pytest

from imagehandler.core.layers import Layer
from imagehandler.core.mesh import Mesh, build_meshes, delaunay_mesh, grid_mesh


def _blob(name="Face", size=(64, 64), rect=(8, 8, 40, 40)):
    rgba = np.zeros((size[1], size[0], 4), np.uint8)
    x, y, w, h = rect
    rgba[y : y + h, x : x + w] = (200, 180, 170, 255)
    return Layer.from_rgba(name, rgba)


def test_grid_mesh_covers_the_layer_bounds_exactly():
    layer = _blob(rect=(10, 20, 40, 30))
    mesh = grid_mesh(layer, cols=4, rows=3)
    assert mesh.rect == (10, 20, 40, 30)
    assert mesh.grid_shape == (3, 4)
    assert mesh.point_count == 5 * 4  # (cols+1)*(rows+1)
    assert mesh.triangle_count == 4 * 3 * 2
    x0, y0, x1, y1 = mesh.bounds()
    assert (x0, y0, x1, y1) == pytest.approx((10, 20, 50, 50))


def test_grid_mesh_uvs_span_the_texture():
    mesh = grid_mesh(_blob(), cols=2, rows=2)
    assert mesh.uvs.min() == pytest.approx(0.0)
    assert mesh.uvs.max() == pytest.approx(1.0)
    # Every point maps to UVs proportionally inside the rect.
    assert np.allclose(mesh.uvs[:, 0], (mesh.points[:, 0] - mesh.rect[0]) / mesh.rect[2])


def test_grid_mesh_triangles_are_valid_indices():
    mesh = grid_mesh(_blob(), cols=5, rows=4)
    assert mesh.triangles.min() >= 0
    assert mesh.triangles.max() < mesh.point_count
    assert mesh.triangles.dtype == np.int32


def test_grid_mesh_density_is_clamped():
    big = _blob(size=(1024, 1024), rect=(0, 0, 1000, 1000))
    mesh = grid_mesh(big, density=0.001, max_cols=10)
    assert mesh.grid_shape[0] <= 10 and mesh.grid_shape[1] <= 10
    dense = grid_mesh(big, density=0.5, min_cols=3)
    assert min(dense.grid_shape) >= 3


def test_higher_density_means_more_points():
    big = _blob(size=(512, 512), rect=(0, 0, 500, 500))
    coarse = grid_mesh(big, density=0.2)
    fine = grid_mesh(big, density=0.1)
    assert fine.point_count > coarse.point_count


def test_mesh_reset_restores_the_rest_pose():
    mesh = grid_mesh(_blob(), cols=3, rows=3)
    original = mesh.points.copy()
    mesh.points[:, 0] += 25.0
    assert not np.allclose(mesh.points, original)
    mesh.reset()
    np.testing.assert_allclose(mesh.points, original)


def test_empty_layer_cannot_be_meshed():
    empty = Layer.from_rgba("empty", np.zeros((16, 16, 4), np.uint8))
    with pytest.raises(ValueError):
        grid_mesh(empty)


def test_build_meshes_skips_invisible_and_empty_layers():
    visible = _blob("A")
    hidden = Layer.from_rgba("B", _blob("B", rect=(0, 0, 8, 8)).img, visible=False)
    empty = Layer.from_rgba("C", np.zeros((64, 64, 4), np.uint8))
    meshes = build_meshes([visible, hidden, empty])
    assert [m.layer_name for m in meshes] == ["A"]


def test_build_meshes_density_override_per_part():
    from imagehandler.core.naming import Part

    face = _blob("FACE")
    face.part = Part.HEAD_BASE
    # Full density is one enormous cell (clamped to 2). A *smaller* density
    # means a smaller cell, i.e. more points: that is what a per-part override
    # is for (faces coarse, hair fine).
    base = build_meshes([face], density=0.5, )
    finer = build_meshes([face], density=0.5, per_part={"Head_Base": 0.1})
    assert finer[0].point_count > base[0].point_count


def test_delaunay_mesh_hugs_a_crescent_shape():
    # A ring/crescent: Delaunay's convex hull would fill the hole, so the mesh
    # must drop triangles whose centroid falls outside the art.
    rgba = np.zeros((96, 96, 4), np.uint8)
    yy, xx = np.mgrid[0:96, 0:96]
    d1 = np.sqrt((xx - 48.0) ** 2 + (yy - 48.0) ** 2)
    d2 = np.sqrt((xx - 48.0) ** 2 + (yy - 20.0) ** 2)
    ring = (d1 < 40) & (d2 > 30)
    rgba[ring] = (90, 60, 160, 255)
    layer = Layer.from_rgba("Crescent", rgba)
    mesh = delaunay_mesh(layer, spacing=8)
    assert mesh.triangle_count > 0
    # No triangle centroid may sit in the empty crescent interior.
    pts = mesh.points
    centroids = pts[mesh.triangles].mean(axis=1)
    inside_hole = (np.sqrt((centroids[:, 0] - 48) ** 2 + (centroids[:, 1] - 20) ** 2) < 28)
    assert not inside_hole.any()


def test_delaunay_mesh_scales_with_spacing():
    layer = _blob(rect=(0, 0, 64, 64))
    coarse = delaunay_mesh(layer, spacing=16)
    fine = delaunay_mesh(layer, spacing=6)
    assert fine.point_count > coarse.point_count


def test_mesh_copy_is_independent():
    mesh = grid_mesh(_blob(), cols=2, rows=2)
    clone = mesh.copy()
    clone.points += 5
    assert not np.array_equal(mesh.points, clone.points)
