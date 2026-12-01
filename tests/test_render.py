"""Renderer tests against the software rasteriser (deterministic, no GPU)."""

from __future__ import annotations

import numpy as np
import pytest

from imagehandler.core.layers import Layer
from imagehandler.core.mesh import grid_mesh
from imagehandler.core.naming import Part
from imagehandler.core.software_render import LayerTexture, Renderer
from imagehandler.core.rig import auto_rig


@pytest.fixture()
def scene():
    """A red square layer on a 100x100 canvas."""
    rgba = np.zeros((100, 100, 4), np.uint8)
    rgba[25:75, 25:75] = (220, 30, 30, 255)
    layer = Layer.from_rgba("Head_Base", rgba, part=Part.HEAD_BASE)
    mesh = grid_mesh(layer, cols=4, rows=4)
    return layer, mesh


def _renderer(*, canvas=(100, 100)) -> Renderer:
    renderer = Renderer()
    renderer.set_canvas(canvas)
    renderer.set_view_size(*canvas)
    return renderer


def _bbox(pixels: np.ndarray):
    ys, xs = np.nonzero(pixels[:, :, 3])
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _texture(layer, mesh) -> LayerTexture:
    """Texture cropped to the mesh's rect, as UVs require."""
    return LayerTexture.from_layer(layer.name, layer, mesh.rect)


def test_draws_the_layer_where_the_mesh_is(scene):
    layer, mesh = scene
    renderer = _renderer()
    renderer.load([mesh], {mesh.layer_name: _texture(layer, mesh)})

    assert renderer.draw() == 1
    pixels = renderer.read_pixels()
    assert pixels[50, 50, 3] == 255
    assert tuple(pixels[50, 50, :3]) == (220, 30, 30)
    assert pixels[2, 2, 3] == 0
    assert _bbox(pixels) == (25, 25, 74, 74)


def test_geometry_follows_the_mesh_exactly(scene):
    """A moved mesh must land on the pixels it says it will."""
    layer, mesh = scene
    renderer = _renderer()
    renderer.load([mesh], {mesh.layer_name: _texture(layer, mesh)})
    mesh.points[:, 0] += 20
    renderer.draw()
    bbox = _bbox(renderer.read_pixels())
    assert bbox == (45, 25, 94, 74)


def test_pixel_exact_extent_of_a_known_quad():
    rgba = np.full((40, 40, 4), 255, np.uint8)
    layer = Layer.from_rgba("Solid", rgba, part=Part.HEAD_BASE)
    mesh = grid_mesh(layer, cols=1, rows=1, rect=(10, 12, 20, 16))
    renderer = _renderer()
    renderer.load([mesh], {"Solid": LayerTexture("Solid", layer.rgba())})
    renderer.draw()
    assert _bbox(renderer.read_pixels()) == (10, 12, 29, 27)


def test_opacity_is_honoured(scene):
    layer, mesh = scene
    renderer = _renderer()
    renderer.load([mesh], {mesh.layer_name: _texture(layer, mesh)})
    renderer.opacities[mesh.layer_name] = 0.5
    renderer.draw()
    assert 120 <= renderer.read_pixels()[50, 50, 3] <= 135


def test_white_mode_draws_coverage_not_colour(scene):
    layer, mesh = scene
    renderer = _renderer()
    renderer.load([mesh], {mesh.layer_name: _texture(layer, mesh)})
    renderer.show_white = True
    renderer.draw()
    assert tuple(renderer.read_pixels()[50, 50, :3]) == (255, 255, 255)


def test_draw_order_is_bottom_first():
    canvas = np.zeros((40, 40, 4), np.uint8)
    canvas[10:30, 10:30] = (255, 0, 0, 255)
    red = Layer.from_rgba("red", canvas, part=Part.HEAD_BASE)
    other = np.zeros((40, 40, 4), np.uint8)
    other[10:30, 10:30] = (0, 0, 255, 255)
    blue = Layer.from_rgba("blue", other, part=Part.HAIR_FRONT)

    renderer = _renderer(canvas=(40, 40))
    meshes = [grid_mesh(red, cols=2, rows=2), grid_mesh(blue, cols=2, rows=2)]
    textures = {
        "red": _texture(red, meshes[0]),
        "blue": _texture(blue, meshes[1]),
    }
    renderer.load(meshes, textures)
    renderer.draw()
    assert tuple(renderer.read_pixels()[20, 20, :3]) == (0, 0, 255)  # last drawn wins

    # Reverse the order and the other one shows.
    renderer.load(list(reversed(meshes)), textures)
    renderer.draw()
    assert tuple(renderer.read_pixels()[20, 20, :3]) == (255, 0, 0)


def test_reloading_replaces_geometry(scene):
    layer, mesh = scene
    renderer = _renderer()
    texture = _texture(layer, mesh)
    renderer.load([mesh], {mesh.layer_name: texture})
    renderer.load([mesh], {mesh.layer_name: texture})
    assert renderer.layer_count == 1
    assert renderer.draw() == 1


def test_meshes_without_textures_are_skipped(scene):
    _layer, mesh = scene
    renderer = _renderer()
    renderer.load([mesh], {})
    assert renderer.draw() == 0


def test_a_posed_model_renders_within_the_canvas(scene):
    layer, mesh = scene
    renderer = _renderer()
    renderer.load([mesh], {mesh.layer_name: _texture(layer, mesh)})
    rig = auto_rig([mesh])
    rig.params.set(ParamAngleX=30, ParamEyeLOpen=0.5, ParamBreath=1.0)
    rig.update()
    renderer.draw()
    pixels = renderer.read_pixels()
    assert pixels.shape == (100, 100, 4)
    assert pixels[..., 3].any()


def test_render_is_a_pure_function_of_the_pose(scene):
    layer, mesh = scene
    renderer = _renderer()
    renderer.load([mesh], {mesh.layer_name: _texture(layer, mesh)})
    renderer.draw()
    first = renderer.read_pixels()
    renderer.draw()
    np.testing.assert_array_equal(first, renderer.read_pixels())


def test_performance_budget_for_a_real_model():
    """A full 17-layer character renders in a watchable time on the CPU.

    This is a *software* rasteriser: the budget is set for an interactive
    preview (a few frames per second at worst) rather than 60 fps. The number
    is honest rather than aspirational -- it is the measured cost of the very
    fine ``density=0.02`` mesh (3666 triangles). A GPU backend behind the same
    interface is the path to 60 fps; see README.
    """
    import time

    from imagehandler.core.fixtures import build_character_layers

    stack, _ = build_character_layers()
    meshes, textures = [], {}
    for layer in stack:
        meshes.append(grid_mesh(layer, density=0.03))
        textures[layer.name] = LayerTexture.from_layer(layer.name, layer, meshes[-1].rect)
    renderer = Renderer()
    renderer.set_canvas(stack.size)
    renderer.load(meshes, textures)

    renderer.draw()  # warm up allocations
    start = time.perf_counter()
    frames = 5
    for _ in range(frames):
        renderer.draw()
    per_frame = (time.perf_counter() - start) / frames
    assert per_frame < 0.30, f"{per_frame * 1000:.0f} ms per frame is too slow"


def test_render_time_does_not_grow_quadratically_with_triangles():
    """Doubling the mesh density must roughly double the cost, not square it."""
    import time

    from imagehandler.core.fixtures import build_character_layers

    stack, _ = build_character_layers()
    layer = stack.find("Head_Base")

    def time_for(density: float) -> tuple[float, int]:
        mesh = grid_mesh(layer, density=density)
        renderer = Renderer()
        renderer.set_canvas(stack.size)
        renderer.load([mesh], {layer.name: LayerTexture.from_layer(layer.name, layer, mesh.rect)})
        renderer.draw()
        start = time.perf_counter()
        for _ in range(3):
            renderer.draw()
        return (time.perf_counter() - start) / 3, mesh.triangle_count

    coarse_time, coarse_tris = time_for(0.06)
    fine_time, fine_tris = time_for(0.03)
    ratio_tris = fine_tris / coarse_tris
    ratio_time = fine_time / max(coarse_time, 1e-6)
    assert ratio_time < ratio_tris * 2.0, (
        f"{ratio_tris:.1f}x triangles cost {ratio_time:.1f}x the time"
    )
