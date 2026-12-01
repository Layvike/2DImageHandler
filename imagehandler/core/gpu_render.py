"""OpenGL renderer: the fast backend, behind the same interface as the software one.

Same public surface as :class:`imagehandler.core.software_render.Renderer`
(``set_canvas``, ``load``, ``draw``, ``read_pixels``, ``opacities``,
``show_white``), so the rig, the UI and the tests do not care which is in use.

Two things learned the hard way, documented so they are not repeated:

* **Texture UVs are normalised to each layer's cropped rect.** The texture
  uploaded here must be cropped the same way (``LayerTexture.from_layer``),
  never a full-canvas image. Supplying a full canvas makes the art render inset —
  it looks like a geometry bug and is not one.
* **Blend modes are ignored here.** The shader composites straight-alpha
  "normal". The software renderer honours them; this one trades that for speed.
  Tool 2's preview is the place to see blend modes.

Requires ``moderngl``; import this module only when a GPU backend is wanted.
"""

from __future__ import annotations

import numpy as np

import moderngl

from .software_render import LayerTexture

VERTEX_SHADER = """
#version 330
in vec2 in_pos;   // document pixels, converted to clip space on the CPU
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330
uniform sampler2D u_tex;
uniform float u_opacity;
uniform bool u_white;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec4 texel = texture(u_tex, v_uv);
    vec3 rgb = u_white ? vec3(1.0) : texel.rgb;
    // Output premultiplied alpha: the caller blends with
    // ONE / ONE_MINUS_SRC_ALPHA. Non-premultiplied output with SRC_ALPHA
    // blending measured alpha at half the expected value on this driver
    // (0.5 arrived as 0.25), so premultiplying is both standard practice and
    // the fix.
    f_color = vec4(rgb * texel.a * u_opacity, texel.a * u_opacity);
}
"""


class _GpuTexture:
    """A GPU texture built from a :class:`LayerTexture` (already cropped)."""

    def __init__(self, ctx: moderngl.Context, source: LayerTexture) -> None:
        self.name = source.name
        self.width = source.width
        self.height = source.height
        self.texture = ctx.texture((source.width, source.height), 4, source.rgba.tobytes())
        self.texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.texture.repeat_x = False
        self.texture.repeat_y = False

    def release(self) -> None:
        self.texture.release()


class _GpuMesh:
    def __init__(self, ctx: moderngl.Context, mesh, texture: _GpuTexture) -> None:
        self.mesh = mesh
        self.texture = texture
        self.triangles = np.asarray(mesh.triangles, np.int32)
        self.vertex_count = int(self.triangles.size)
        self.position_buffer = ctx.buffer(reserve=max(1, mesh.point_count) * 2 * 4, dynamic=True)
        self.uv_buffer = ctx.buffer(np.asarray(mesh.uvs, np.float32).tobytes())
        self.index_buffer = ctx.buffer(self.triangles.tobytes())

    def release(self) -> None:
        for buffer in (self.position_buffer, self.uv_buffer, self.index_buffer):
            buffer.release()


class GpuRenderer:
    """Draws posed meshes with OpenGL; interface-compatible with ``Renderer``."""

    def __init__(self, ctx: moderngl.Context, target=None, *, owns_target: bool = False) -> None:
        self.ctx = ctx
        #: ``None`` means the context's default framebuffer.
        self.target = target
        #: True when this renderer created ``target`` and may resize it.
        self._owns_target = owns_target
        self.canvas_size: tuple[int, int] = (256, 320)
        if owns_target and target is None:
            width, height = self.canvas_size
            self.target = ctx.framebuffer(
                color_attachments=[ctx.texture((width, height), 4)]
            )
        self.program = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
        self.program["u_tex"].value = 0
        self.opacities: dict[str, float] = {}
        self.show_white = False
        self._items: list[_GpuMesh] = []
        self._vaos: list[moderngl.VertexArray] = []
        self._texture_cache: dict[tuple[str, int, int], _GpuTexture] = {}

    # -- setup ------------------------------------------------------------
    def set_canvas(self, size: tuple[int, int]) -> None:
        width, height = max(1, int(size[0])), max(1, int(size[1]))
        if (width, height) == self.canvas_size:
            return
        self.canvas_size = (width, height)
        # A renderer owns its offscreen target, so it has to follow the canvas;
        # otherwise read_pixels would reshape a buffer of the wrong size.
        if self._owns_target:
            if self.target is not None:
                self.target.release()
            self.target = self.ctx.framebuffer(
                color_attachments=[self.ctx.texture((width, height), 4)]
            )

    def set_view_size(self, width: int, height: int) -> None:
        """Accepted for interface parity; a GPU renderer's viewport is its target."""
        del width, height

    def load(self, meshes, textures: dict[str, LayerTexture]) -> None:
        """Upload geometry and textures; replaces anything already loaded."""
        self.clear()
        for mesh in meshes:
            source = textures.get(mesh.layer_name)
            if source is None:
                continue
            texture = _GpuTexture(self.ctx, source)
            item = _GpuMesh(self.ctx, mesh, texture)
            vao = self.ctx.vertex_array(
                self.program,
                [
                    (item.position_buffer, "2f", "in_pos"),
                    (item.uv_buffer, "2f", "in_uv"),
                ],
                index_buffer=item.index_buffer,
                index_element_size=4,
            )
            self._items.append(item)
            self._vaos.append(vao)

    def clear(self) -> None:
        for vao in self._vaos:
            vao.release()
        for item in self._items:
            item.release()
            # The texture was created for this load, so release it too.
            item.texture.release()
        self._vaos.clear()
        self._items.clear()

    def release(self) -> None:
        self.clear()
        self.program.release()

    @property
    def items(self):
        return list(self._items)

    @property
    def layer_count(self) -> int:
        return len(self._items)

    # -- coordinates ------------------------------------------------------
    def _project(self, points: np.ndarray) -> np.ndarray:
        """Document pixels -> clip space, ``y`` flipped (document ``+y`` is down)."""
        width, height = self.canvas_size
        out = np.empty_like(points, dtype=np.float32)
        out[:, 0] = points[:, 0] / width * 2.0 - 1.0
        out[:, 1] = 1.0 - points[:, 1] / height * 2.0
        return out

    # -- drawing ----------------------------------------------------------
    def draw(self) -> int:
        """Draw every mesh bottom-first; returns the number of layers drawn."""
        ctx = self.ctx
        target = self.target if self.target is not None else ctx.screen
        target.use()
        ctx.viewport = (0, 0, self.canvas_size[0], self.canvas_size[1])
        target.clear(0.0, 0.0, 0.0, 0.0)
        ctx.enable(moderngl.BLEND)
        # The shader outputs premultiplied alpha, so blend with ONE as the source
        # factor. Using SRC_ALPHA here halved every alpha (see the shader note).
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        self.program["u_white"].value = self.show_white

        drawn = 0
        for item, vao in zip(self._items, self._vaos):
            points = np.ascontiguousarray(self._project(np.asarray(item.mesh.points, np.float32)))
            if points.shape[0] != item.mesh.point_count:
                continue
            item.position_buffer.write(points.tobytes())
            self.program["u_opacity"].value = float(self.opacities.get(item.mesh.layer_name, 1.0))
            item.texture.texture.use(0)
            vao.render(moderngl.TRIANGLES, vertices=item.vertex_count)
            drawn += 1
        return drawn

    def read_pixels(self) -> np.ndarray:
        """Canvas-sized RGBA, top-down rows."""
        target = self.target if self.target is not None else self.ctx.screen
        width, height = self.canvas_size
        data = target.read(components=4, alignment=1)
        image = np.frombuffer(data, np.uint8).reshape(height, width, 4)
        return np.ascontiguousarray(image[::-1])


def make_renderer(backend: str = "auto", target=None):
    """Build the best available renderer.

    ``auto`` prefers the GPU and falls back to software, reporting which was
    chosen so the UI can say so. The software renderer is always available; the
    GPU one needs a working OpenGL 3.3 context.
    """
    from .software_render import Renderer as SoftwareRenderer

    if backend == "software":
        return SoftwareRenderer()
    try:
        ctx = moderngl.create_standalone_context(require=330)
        if ctx.screen is None and target is None:
            # A standalone context has no default framebuffer, so give it one
            # that this renderer owns (and resizes with the canvas).
            return GpuRenderer(ctx, target=None, owns_target=True)
        return GpuRenderer(ctx, target=target)
    except Exception:
        if backend == "gpu":
            raise
        return SoftwareRenderer()


__all__ = ["GpuRenderer", "make_renderer", "VERTEX_SHADER", "FRAGMENT_SHADER"]
