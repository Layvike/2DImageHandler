"""The GPU renderer agrees with the software one (or is skipped without a GPU)."""

from __future__ import annotations

import numpy as np
import pytest

moderngl = pytest.importorskip("moderngl")

from imagehandler.core.gpu_render import GpuRenderer, make_renderer
from imagehandler.core.layers import Layer
from imagehandler.core.mesh import grid_mesh
from imagehandler.core.naming import Part
from imagehandler.core.software_render import LayerTexture, Renderer


@pytest.fixture()
def ctx():
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as exc:  # pragma: no cover - machine dependent
        pytest.skip(f"no OpenGL 3.3 context: {exc}")
    yield context
    context.release()


def _renderers(ctx, canvas=(100, 100)):
    fbo = ctx.framebuffer(color_attachments=[ctx.texture(canvas, 4)])
    gpu = GpuRenderer(ctx, target=fbo)
    gpu.set_canvas(canvas)
    software = Renderer()
    software.set_canvas(canvas)
    return gpu, software


def _scene(rect=(25, 25, 50, 50), colour=(220, 30, 30)):
    rgba = np.zeros((100, 100, 4), np.uint8)
    x, y, w, h = rect
    rgba[y : y + h, x : x + w] = (*colour, 255)
    layer = Layer.from_rgba("Head_Base", rgba, part=Part.HEAD_BASE)
    mesh = grid_mesh(layer, cols=4, rows=4)
    # The texture MUST be cropped to the mesh rect; a full canvas renders inset.
    texture = LayerTexture.from_layer("Head_Base", layer, mesh.rect)
    return layer, mesh, texture


def _bbox(pixels):
    ys, xs = np.nonzero(pixels[:, :, 3] > 40)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def test_gpu_draws_the_layer_where_the_mesh_is(ctx):
    _layer, mesh, texture = _scene()
    gpu, _software = _renderers(ctx)
    gpu.load([mesh], {mesh.layer_name: texture})
    assert gpu.draw() == 1
    assert _bbox(gpu.read_pixels()) == (25, 25, 74, 74)


def test_gpu_agrees_with_software_on_extent(ctx):
    _layer, mesh, texture = _scene()
    gpu, software = _renderers(ctx)
    gpu.load([mesh], {mesh.layer_name: texture})
    software.load([mesh], {mesh.layer_name: texture})
    gpu.draw()
    software.draw()
    assert _bbox(gpu.read_pixels()) == _bbox(software.read_pixels())


def test_gpu_geometry_follows_the_mesh(ctx):
    _layer, mesh, texture = _scene()
    gpu, _software = _renderers(ctx)
    gpu.load([mesh], {mesh.layer_name: texture})
    mesh.points[:, 0] += 20
    gpu.draw()
    assert _bbox(gpu.read_pixels()) == (45, 25, 94, 74)


def test_gpu_honours_opacity(ctx):
    _layer, mesh, texture = _scene()
    gpu, _software = _renderers(ctx)
    gpu.opacities[mesh.layer_name] = 0.5
    gpu.load([mesh], {mesh.layer_name: texture})
    gpu.draw()
    alpha = int(gpu.read_pixels()[50, 50, 3])
    assert 100 < alpha < 160, alpha


def test_gpu_white_mode(ctx):
    _layer, mesh, texture = _scene()
    gpu, _software = _renderers(ctx)
    gpu.show_white = True
    gpu.load([mesh], {mesh.layer_name: texture})
    gpu.draw()
    assert tuple(gpu.read_pixels()[50, 50, :3]) == (255, 255, 255)


def test_gpu_reload_does_not_leak_geometry(ctx):
    _layer, mesh, texture = _scene()
    gpu, _software = _renderers(ctx)
    gpu.load([mesh], {mesh.layer_name: texture})
    gpu.load([mesh], {mesh.layer_name: texture})
    assert gpu.layer_count == 1
    assert gpu.draw() == 1


def test_make_renderer_falls_back_cleanly():
    renderer = make_renderer("software")
    assert isinstance(renderer, Renderer)


def test_make_renderer_auto_picks_something_usable():
    renderer = make_renderer("auto")
    renderer.set_canvas((32, 32))
    renderer.load([], {})
    renderer.draw()
    assert renderer.read_pixels().shape == (32, 32, 4)


def test_gpu_is_much_faster_than_software(ctx):
    """The whole point of this backend."""
    import time

    from imagehandler.core.fixtures import build_character_layers

    stack, _ = build_character_layers()
    meshes, textures = [], {}
    for layer in stack:
        mesh = grid_mesh(layer, density=0.03)
        meshes.append(mesh)
        textures[layer.name] = LayerTexture.from_layer(layer.name, layer, mesh.rect)

    fbo = ctx.framebuffer(color_attachments=[ctx.texture(stack.size, 4)])
    gpu = GpuRenderer(ctx, target=fbo)
    gpu.set_canvas(stack.size)
    gpu.load(meshes, textures)

    software = Renderer()
    software.set_canvas(stack.size)
    software.load(meshes, textures)

    for renderer in (gpu, software):
        renderer.draw()  # warm up

    def time_it(renderer, frames=5):
        start = time.perf_counter()
        for _ in range(frames):
            renderer.draw()
        if isinstance(renderer, GpuRenderer):
            # Force the GPU to finish so the timing is honest.
            renderer.read_pixels()
        return (time.perf_counter() - start) / frames

    gpu_time = time_it(gpu)
    software_time = time_it(software)
    assert gpu_time < software_time / 3, (
        f"GPU {gpu_time * 1000:.0f} ms vs software {software_time * 1000:.0f} ms"
    )
