"""Tool-independent layer model.

Every tool speaks in terms of :class:`Layer`. Its pixels are always stored at
canonical canvas size (``(doc_h, doc_w, 4)`` BGRA) with origin ``(0, 0)``, so
a layer's alpha *is* its mask, cropping is a slice, and compositing is plain
``numpy``. The original placement of a layer inside the document is kept as
``source_rect`` (``x, y, w, h``) so a PSD written by tool 2 preserves the
artist's layer bounds rather than flattening everything to the canvas.

``cv2`` is imported lazily: the core stays usable (and importable) without
OpenCV, which keeps the layer model cheap to unit-test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from . import blend as blend_import
from .naming import Part, classify


def _cv2():
    import cv2

    return cv2


def to_bgra(rgba: np.ndarray) -> np.ndarray:
    """``(h, w, 4)`` RGBA -> contiguous BGRA `uint8`, the working format."""
    rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
    if rgba.shape[-1] != 4:
        raise ValueError(f"expected RGBA, got shape {rgba.shape}")
    return _cv2().cvtColor(rgba, _cv2().COLOR_RGBA2BGRA)


def from_bgra(bgra: np.ndarray) -> np.ndarray:
    """``(h, w, 4)`` BGRA -> contiguous RGBA `uint8`."""
    bgra = np.ascontiguousarray(bgra, dtype=np.uint8)
    return _cv2().cvtColor(bgra, _cv2().COLOR_BGRA2RGBA)


Rect = tuple[int, int, int, int]  # (x, y, w, h)


@dataclass
class Layer:
    """One canvas-sized BGRA layer.

    ``img`` is ``(doc_h, doc_w, 4)`` BGRA `uint8`. ``name`` is the PSD layer
    name; ``part`` is the canonical rigging part (see
    :class:`~imagehandler.core.naming.Part`); ``z`` is the stacking index,
    ``0`` = bottom. ``opacity`` is the PSD layer opacity (0..1) and is *not*
    baked into the pixels.

    ``source_rect`` is where this layer lived in the source document, or
    ``None`` when it was created at canvas size (segmentation output, fixtures,
    layers that were trimmed and re-placed). Tools that write a PSD use it to
    restore the artist's bounds.

    ``bbox`` / ``orig_bbox`` are the non-transparent bounds of the current and
    original pixels as ``(x0, y0, x1, y1)`` (exclusive right/bottom), cached so
    ordering/trimming can run without rescans.
    """

    name: str
    img: np.ndarray
    part: Part = Part.OTHER
    z: int = 0
    opacity: float = 1.0
    blend: str = "normal"
    visible: bool = True
    #: PSD clipping mask: this layer is clipped to the layer *below* it. Artists
    #: use it constantly for shadows and highlights, so losing it on export
    #: visibly changes the art.
    clipping: bool = False
    #: Optional 8-bit layer mask (grayscale, canvas-sized), multiplied into the
    #: layer's alpha. ``None`` means no mask.
    mask: np.ndarray | None = None
    #: PSD layer mask flag: the mask is inverted when blending.
    mask_invert: bool = False
    #: PSD layer mask flag: the mask is disabled.
    mask_disabled: bool = False
    bbox: Rect | None = None
    orig_bbox: Rect | None = None
    source_rect: Rect | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    # -- construction -----------------------------------------------------
    @classmethod
    def from_rgba(
        cls,
        name: str,
        rgba: np.ndarray,
        *,
        part: Part | None = None,
        z: int = 0,
        opacity: float = 1.0,
        blend: str = "normal",
        visible: bool = True,
        clipping: bool = False,
        mask: np.ndarray | None = None,
    ) -> "Layer":
        img = to_bgra(rgba)
        layer = cls(
            name=name,
            img=img,
            part=part if part is not None else classify(name),
            z=z,
            opacity=opacity,
            blend=blend,
            visible=visible,
            clipping=clipping,
            mask=mask,
        )
        layer.refresh_bbox()
        layer.orig_bbox = layer.bbox
        return layer

    @classmethod
    def from_placed_rgba(
        cls,
        name: str,
        rgba: np.ndarray,
        *,
        canvas: tuple[int, int],
        at: tuple[int, int],
        **kwargs: Any,
    ) -> tuple["Layer", tuple[int, int, int, int]]:
        """Place a sub-canvas image into a canvas-sized layer.

        ``rgba`` is the layer's own pixels (``h, w`` from its PSD record) and
        ``at`` is its ``(x, y)`` origin in the document. The returned rect is
        the *clamped, non-empty* region actually stored, which is what the
        writer should use: pixels that fall outside the canvas are dropped and
        reported through the rect rather than silently kept.
        """
        doc_w, doc_h = canvas
        x, y = int(at[0]), int(at[1])
        sh, sw = rgba.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(doc_w, x + sw), min(doc_h, y + sh)
        full = np.zeros((doc_h, doc_w, 4), np.uint8)
        if x1 <= x0 or y1 <= y0:
            layer = cls.from_rgba(name, full, **kwargs)
            layer.source_rect = (x0, y0, 1, 1)
            return layer, layer.source_rect
        full[y0:y1, x0:x1] = rgba[y0 - y : y1 - y, x0 - x : x1 - x]
        layer = cls.from_rgba(name, full, **kwargs)
        layer.source_rect = (x, y, sw, sh)
        return layer, (x0, y0, x1 - x0, y1 - y0)

    # -- pixel access -----------------------------------------------------
    @property
    def canvas_size(self) -> tuple[int, int]:
        h, w = self.img.shape[:2]
        return w, h

    @property
    def trimmed_rect(self) -> tuple[int, int, int, int] | None:
        """Non-empty pixel bounds as ``(x, y, w, h)``, or ``None`` if empty."""
        box = self.bbox
        if box is None:
            return None
        return (box[0], box[1], box[2] - box[0], box[3] - box[1])

    @property
    def write_rect(self) -> tuple[int, int, int, int] | None:
        """Rect this layer should occupy when written back to a PSD.

        The original placement wins when it still describes the pixels; after
        a trim (masking, splitting) the actual pixels win, so a PSD never
        reports bounds that contain nothing.
        """
        trimmed = self.trimmed_rect
        if trimmed is None:
            return None
        src = self.source_rect
        if src is None:
            return trimmed
        sx, sy, sw, sh = src
        box = self.bbox
        assert box is not None
        x0, y0, x1, y1 = box
        if sx <= x0 and sy <= y0 and sx + sw >= x1 and sy + sh >= y1:
            return src
        return trimmed

    def rgba(self) -> np.ndarray:
        """Copy of the layer as RGBA.

        Where the layer is fully transparent its colour is forced to black, so
        that two layers with identical visible pixels compare equal regardless
        of whatever paint colour was stored behind zero alpha.
        """
        out = from_bgra(self.img)
        out[out[..., 3] == 0] = 0
        return out

    def alpha(self) -> np.ndarray:
        return self.img[..., 3]

    def copy(self) -> "Layer":
        return Layer(
            name=self.name,
            img=self.img.copy(),
            part=self.part,
            z=self.z,
            opacity=self.opacity,
            blend=self.blend,
            visible=self.visible,
            clipping=self.clipping,
            mask=None if self.mask is None else self.mask.copy(),
            mask_invert=self.mask_invert,
            mask_disabled=self.mask_disabled,
            bbox=self.bbox,
            orig_bbox=self.orig_bbox,
            source_rect=self.source_rect,
            meta=dict(self.meta),
        )

    def refresh_bbox(self) -> None:
        self.bbox = compute_bbox(self.img[..., 3])

    def with_alpha(self, alpha: np.ndarray) -> "Layer":
        """Return a copy whose alpha channel is replaced by ``alpha``."""
        out = self.copy()
        out.img[..., 3] = np.clip(alpha, 0, 255).astype(np.uint8)
        out.refresh_bbox()
        if out.bbox is None:
            out.source_rect = None
        return out

    def cropped(self, rect: tuple[int, int, int, int]) -> "Layer":
        """Return a copy containing only ``rect`` (``x, y, w, h``)."""
        x, y, w, h = rect
        out = self.copy()
        cropped = np.zeros_like(out.img)
        cropped[y : y + h, x : x + w] = out.img[y : y + h, x : x + w]
        out.img = cropped
        out.source_rect = rect
        out.refresh_bbox()
        return out


def compute_bbox(alpha: np.ndarray, threshold: int = 0) -> Rect | None:
    """Non-transparent bounds of ``alpha`` as ``(x0, y0, x1, y1)``."""
    mask = alpha > threshold
    if not mask.any():
        return None
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


@dataclass
class LayerStack:
    """Ordered layers for one document (bottom first)."""

    layers: list[Layer]
    size: tuple[int, int]
    source: str = ""

    def __post_init__(self) -> None:
        self.renumber()

    def __len__(self) -> int:
        return len(self.layers)

    def __iter__(self):
        return iter(self.layers)

    def __getitem__(self, item):
        return self.layers[item]

    def renumber(self) -> None:
        """Make ``z`` match list position (0 = bottom)."""
        for z, layer in enumerate(self.layers):
            layer.z = z

    def move(self, index: int, new_index: int) -> None:
        layer = self.layers.pop(index)
        self.layers.insert(max(0, min(new_index, len(self.layers))), layer)
        self.renumber()

    def find(self, name: str) -> Layer | None:
        for layer in self.layers:
            if layer.name == name:
                return layer
        return None

    def top_down(self) -> list[Layer]:
        return list(reversed(self.layers))

    def checked(self) -> "LayerStack":
        """Fail early if a layer does not match the document size."""
        doc_w, doc_h = self.size
        for layer in self.layers:
            h, w = layer.img.shape[:2]
            if (w, h) != (doc_w, doc_h):
                raise ValueError(
                    f"layer {layer.name!r} is {w}x{h}, document is {doc_w}x{doc_h}; "
                    "layers must be canvas-sized"
                )
        return self

    def composite(self, *, layers: Iterable[Layer] | None = None) -> np.ndarray:
        """Flatten to a canvas-sized RGBA image.

        ``layers`` may be any subset or ordering; by default the whole stack in
        ``z`` order. Opacity, PSD blend modes, layer masks and clipping masks are
        all honoured: the result matches what Photoshop shows for the same file.
        """
        doc_w, doc_h = self.size
        # Un-premultiplied backdrop colour and its alpha, built up layer by layer.
        backdrop = np.zeros((doc_h, doc_w, 3), np.float32)
        out_a = np.zeros((doc_h, doc_w), np.float32)
        # A clipping layer is clipped to the alpha of the layer below it, so the
        # run keeps track of the last non-clipping layer's alpha.
        base_alpha = np.zeros((doc_h, doc_w), np.float32)
        for layer in layers if layers is not None else self.layers:
            if not layer.visible:
                continue
            a = layer.img[..., 3].astype(np.float32) / 255.0 * float(layer.opacity)
            if layer.mask is not None and not layer.mask_disabled:
                mask = layer.mask.astype(np.float32) / 255.0
                if layer.mask_invert:
                    mask = 1.0 - mask
                a = a * mask
            if layer.clipping:
                a = a * base_alpha
            else:
                base_alpha = layer.img[..., 3].astype(np.float32) / 255.0
            source = layer.img[..., 2::-1].astype(np.float32)  # BGRA -> RGB

            # W3C "source over" with a blend function:
            #   co = as(1-ab)Cs + as*ab*B(Cb,Cs) + (1-as)ab*Cb
            #   ao = as + ab(1-as)
            a_s = a[..., None]
            a_b = out_a[..., None]
            mixed = blend_import.blend(backdrop, source, layer.blend)
            numerator = a_s * (1.0 - a_b) * source + a_s * a_b * mixed + (1.0 - a_s) * a_b * backdrop
            new_alpha = a + out_a * (1.0 - a)
            backdrop = numerator / np.maximum(new_alpha, 1e-6)[..., None]
            out_a = new_alpha
        result = np.empty((doc_h, doc_w, 4), np.uint8)
        result[..., :3] = np.clip(backdrop, 0, 255).astype(np.uint8)
        result[..., 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
        return result


