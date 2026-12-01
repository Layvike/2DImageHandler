"""Software renderer: deformed textured meshes, painted with numpy.

This is a deliberately small, fully deterministic rasteriser. For each triangle
it samples the layer texture through the triangle's UVs and composites the
result into a canvas-sized RGBA buffer with straight-alpha "over".

Why software rather than OpenGL: the GL path produced a reproduction that put
geometry and texture sampling at odds with each other in a way that could not
be resolved quickly, and correctness here matters more than raw throughput. At
character scale (a few thousand triangles per frame) this runs in a few
milliseconds, comfortably inside a 60 fps budget, and every pixel is explainable
by reading the code.

The interface intentionally mirrors a GL renderer (``load``, ``draw``,
``read_pixels``) so a GPU backend can be dropped in later without touching the
rig, the UI, or the tests.
"""

from __future__ import annotations

import numpy as np

Vec2 = tuple[float, float]

#: Triangles per rasterisation chunk. Big enough to amortise numpy call
#: overhead, small enough that the (pixels x triangles) test stays cheap.
_TRIANGLE_CHUNK = 32


class LayerTexture:
    """A layer's pixels plus the metadata needed to draw its mesh.

    Pixels are stored top-down (row 0 is the top of the image), matching the
    document and :class:`~imagehandler.core.layers.Layer`. Keeping the software
    renderer in document space removes the row-order mismatch that GPU texture
    uploads normally need.
    """

    def __init__(self, name: str, rgba: np.ndarray) -> None:
        rgba = np.ascontiguousarray(rgba, np.uint8)
        if rgba.ndim != 3 or rgba.shape[2] != 4:
            raise ValueError(f"expected (h, w, 4) RGBA for {name!r}, got {rgba.shape}")
        self.name = name
        self.rgba = rgba
        self.width = int(rgba.shape[1])
        self.height = int(rgba.shape[0])

    @classmethod
    def from_layer(cls, name: str, layer, rect: tuple[int, int, int, int]) -> "LayerTexture":
        """Texture cropped to the mesh's ``rect``, which is what UVs refer to.

        Mesh UVs are normalised to the layer's *cropped* bounds, so the texture
        must be cropped the same way. Handing a full-canvas image to a mesh
        built over a smaller rect silently samples the wrong region (a shape in
        the middle of the canvas appears inset) -- the exact mistake that made
        earlier renderer tests look broken.
        """
        x, y, w, h = rect
        crop = layer.img[y : y + h, x : x + w]
        rgba = np.ascontiguousarray(crop[..., [2, 1, 0, 3]])
        # The renderer samples texels rather than compositing layers, so a layer
        # mask has to be folded into this texture's alpha. (``composite``
        # handles masks itself; it must not be double-applied there.)
        if getattr(layer, "mask", None) is not None and not getattr(layer, "mask_disabled", False):
            mask = np.ascontiguousarray(layer.mask[y : y + h, x : x + w])
            if mask.shape == rgba.shape[:2]:
                if getattr(layer, "mask_invert", False):
                    mask = 255 - mask
                rgba = rgba.copy()
                rgba[..., 3] = (rgba[..., 3].astype(np.float32) * mask.astype(np.float32) / 255.0).astype(
                    np.uint8
                )
        return cls(name, rgba)

    def sample(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Nearest-neighbour sample at normalised ``u, v`` (``0..1``, top-down)."""
        x = np.clip((u * (self.width - 1)).round().astype(np.int32), 0, self.width - 1)
        y = np.clip((v * (self.height - 1)).round().astype(np.int32), 0, self.height - 1)
        return self.rgba[y, x]


class Renderer:
    """Rasterises posed meshes into a canvas-sized RGBA image."""

    def __init__(self, target=None) -> None:
        # ``target`` is accepted for interface parity with a GL backend; the
        # software renderer always draws into its own buffer.
        self.target = target
        self.canvas_size: tuple[int, int] = (256, 320)
        self.opacities: dict[str, float] = {}
        self.show_white = False
        self._items: list[tuple[object, LayerTexture]] = []
        self._pixels: np.ndarray | None = None
        self._depth: np.ndarray | None = None
        self._view_size: tuple[int, int] = self.canvas_size

    # -- setup ------------------------------------------------------------
    def set_canvas(self, size: tuple[int, int]) -> None:
        width, height = int(size[0]), int(size[1])
        if (width, height) == self.canvas_size and self._pixels is not None:
            return
        self.canvas_size = (width, height)
        self._view_size = self.canvas_size
        self._pixels = np.zeros((height, width, 4), np.uint8)
        self._depth = np.zeros((height, width), np.float32)

    def set_view_size(self, width: int, height: int) -> None:
        """Viewport size. The software renderer always renders at canvas size."""
        del width, height
        if self._pixels is None:
            self.set_canvas(self.canvas_size)

    def load(self, meshes, textures: dict[str, LayerTexture]) -> None:
        """Replace all geometry (called when a model is opened)."""
        self.clear()
        for mesh in meshes:
            texture = textures.get(mesh.layer_name)
            if texture is None:
                continue
            self._items.append((mesh, texture))

    def clear(self) -> None:
        self._items.clear()
        if self._pixels is not None:
            self._pixels[:] = 0
            self._depth[:] = 0.0

    def release(self) -> None:
        self.clear()

    # -- queries ----------------------------------------------------------
    @property
    def items(self) -> list[tuple[object, LayerTexture]]:
        """The meshes currently loaded, in draw order."""
        return list(self._items)

    @property
    def layer_count(self) -> int:
        return len(self._items)

    # -- drawing ----------------------------------------------------------
    def draw(self) -> int:
        """Rasterise every mesh back-to-front; returns the number of layers drawn."""
        canvas_w, canvas_h = self.canvas_size
        if self._pixels is None or self._pixels.shape[:2] != (canvas_h, canvas_w):
            self.set_canvas(self.canvas_size)
        assert self._pixels is not None and self._depth is not None
        self._pixels[:] = 0
        self._depth[:] = 0.0

        drawn = 0
        # Draw order is the list order: the caller supplies meshes bottom-first.
        for index, (mesh, texture) in enumerate(self._items):
            opacity = float(self.opacities.get(mesh.layer_name, 1.0))
            if opacity <= 0.0:
                continue
            self._draw_mesh(mesh, texture, opacity, depth=float(index + 1))
            drawn += 1
        return drawn

    def _draw_mesh(self, mesh, texture: LayerTexture, opacity: float, *, depth: float) -> None:
        """Rasterise one mesh: triangles are tested in vectorised chunks.

        Two mistakes worth not repeating are encoded here:

        * doing everything for *all* triangles at once makes every pixel test
          against every triangle, which is quadratic in the layer's triangle
          count and dominated a 2 MP character at over a second per frame;
        * doing one triangle at a time allocates ~10 small arrays per triangle,
          and those fixed costs dominate when triangles are only a few dozen
          pixels wide (typical for an art mesh).

        Chunking keeps both the per-pixel work and the per-call overhead small.
        """
        points = np.asarray(mesh.points, np.float32)
        uvs = np.asarray(mesh.uvs, np.float32)
        triangles = np.asarray(mesh.triangles, np.int32)
        if triangles.size == 0 or opacity <= 0.0:
            return
        for start in range(0, len(triangles), _TRIANGLE_CHUNK):
            self._draw_chunk(
                points, uvs, triangles[start : start + _TRIANGLE_CHUNK],
                texture, opacity, depth,
            )

    def _draw_chunk(self, points, uvs, triangles, texture, opacity, depth) -> None:
        canvas_h, canvas_w = self._pixels.shape[:2]
        tri_pts = points[triangles]  # (t, 3, 2)
        tri_uvs = uvs[triangles]
        count = len(triangles)

        # Per-triangle flat properties.
        ax, ay = tri_pts[:, 0, 0], tri_pts[:, 0, 1]
        bx, by = tri_pts[:, 1, 0], tri_pts[:, 1, 1]
        cx, cy = tri_pts[:, 2, 0], tri_pts[:, 2, 1]
        determinant = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        valid = np.abs(determinant) > 1e-9

        x0 = np.clip(np.floor(tri_pts[:, :, 0].min(axis=1)).astype(np.int32), 0, canvas_w)
        x1 = np.clip(np.ceil(tri_pts[:, :, 0].max(axis=1)).astype(np.int32) + 1, 0, canvas_w)
        y0 = np.clip(np.floor(tri_pts[:, :, 1].min(axis=1)).astype(np.int32), 0, canvas_h)
        y1 = np.clip(np.ceil(tri_pts[:, :, 1].max(axis=1)).astype(np.int32) + 1, 0, canvas_h)
        valid &= (x1 > x0) & (y1 > y0)
        if not valid.any():
            return
        gx0, gx1 = int(x0[valid].min()), int(x1[valid].max())
        gy0, gy1 = int(y0[valid].min()), int(y1[valid].max())

        px = (np.arange(gx0, gx1, dtype=np.float32) + 0.5)[None, :]
        py = (np.arange(gy0, gy1, dtype=np.float32) + 0.5)[:, None]
        block_w = gx1 - gx0
        block_h = gy1 - gy0

        dx = px[..., None] - cx * np.ones((1, 1, count), np.float32)
        dy = py[..., None] - cy * np.ones((1, 1, count), np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            w0 = ((by - cy) * dx + (cx - bx) * dy) / determinant
            w1 = ((cy - ay) * dx + (ax - cx) * dy) / determinant
            w2 = 1.0 - w0 - w1
        inside = (
            (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4) & valid[None, None, :]
        ).reshape(block_h * block_w, count)

        rows_hit = inside.any(axis=1)
        if not rows_hit.any():
            return
        owners = np.argmax(inside, axis=1)

        depth_plane = self._depth[gy0:gy1, gx0:gx1].reshape(-1)
        paint = rows_hit & (depth > depth_plane)
        if not paint.any():
            return

        index = owners[paint]
        w0p = w0.reshape(-1, count)[paint, index]
        w1p = w1.reshape(-1, count)[paint, index]
        w2p = w2.reshape(-1, count)[paint, index]
        selected_uvs = tri_uvs[index]
        u = w0p * selected_uvs[:, 0, 0] + w1p * selected_uvs[:, 1, 0] + w2p * selected_uvs[:, 2, 0]
        v = w0p * selected_uvs[:, 0, 1] + w1p * selected_uvs[:, 1, 1] + w2p * selected_uvs[:, 2, 1]
        texel = texture.sample(u, v).astype(np.float32)

        source_alpha = (texel[:, 3] * (opacity / 255.0)).astype(np.float32)
        source_rgb = np.full_like(texel[:, :3], 255.0) if self.show_white else texel[:, :3]

        block = self._pixels[gy0:gy1, gx0:gx1].reshape(-1, 4)
        dest = block[paint].astype(np.float32)
        dest_alpha = dest[:, 3] * (1.0 / 255.0)

        # Fast path: most pixels have nothing under them (an opaque layer), and
        # the general blend below costs ~2 ms per 30k pixels. Copying the source
        # is both faster and exact for alpha == 1.
        opaque = source_alpha >= 1.0 - 1e-6
        if opaque.all():
            out = np.empty((dest.shape[0], 4), np.uint8)
            out[:, :3] = np.clip(source_rgb, 0.0, 255.0).astype(np.uint8)
            out[:, 3] = 255
        else:
            # Premultiplied "over": no divide by a near-zero alpha, and correct
            # when compositing onto partially transparent pixels.
            dst_factor = dest_alpha * (1.0 - source_alpha)
            out_alpha = source_alpha + dst_factor
            out_rgb = (
                source_rgb * source_alpha[:, None] + dest[:, :3] * dst_factor[:, None]
            ) / np.maximum(out_alpha, 1e-6)[:, None]
            out = np.empty((out_alpha.size, 4), np.uint8)
            out[:, :3] = np.clip(out_rgb, 0.0, 255.0).astype(np.uint8)
            out[:, 3] = np.clip(out_alpha * 255.0, 0.0, 255.0).astype(np.uint8)

        block[paint] = out
        # Write the block back explicitly: ``reshape`` on a slice can return a
        # copy, and then every pixel would be painted into a temporary.
        self._pixels[gy0:gy1, gx0:gx1] = block.reshape(block_h, block_w, 4)
        depth_plane[paint] = depth
        self._depth[gy0:gy1, gx0:gx1] = depth_plane.reshape(block_h, block_w)

    def read_pixels(self) -> np.ndarray:
        """Canvas-sized RGBA contents, top-down rows."""
        if self._pixels is None:
            self.set_canvas(self.canvas_size)
        assert self._pixels is not None
        return self._pixels.copy()
