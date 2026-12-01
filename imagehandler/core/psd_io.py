"""PSD read/write.

Reading uses ``psd-tools``. Writing uses the small in-house writer in
:mod:`imagehandler.core.psd_writer`, because pytoshop cannot round-trip here
(see that module's docstring). Both go through the canvas-sized :class:`Layer`,
so a written PSD round trips to the same layer names, order and pixels *and
the artist's original per-layer bounds* (kept in ``Layer.source_rect``).

Scope: RGB 8-bit, normal blend, with or without alpha, per-layer opacity and
visibility. Files using other colour modes/depths raise :class:`UnsupportedPSD`
with a message the UI can show verbatim.

Nested groups are flattened: a group's layers are collected in document order
(so stacked contents survive). Layer *masks* and *vector masks* are applied to
the pixels while reading rather than dropped, because masking is a common way
to paint expression variants in anime art exports.
"""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any

import numpy as np

from .layers import Layer, LayerStack
from .naming import Part


class UnsupportedPSD(ValueError):
    """The file is not an RGB 8-bit PSD this app can rig."""


# --- reading ---------------------------------------------------------------


def _iter_leaf_layers(psd) -> list[Any]:
    """Flatten groups, bottom layer first, so ``z`` matches paint order."""
    leaves: list[Any] = []

    def walk(group) -> None:
        for layer in group:
            if layer.is_group():
                walk(layer)
            else:
                leaves.append(layer)

    walk(psd)
    return leaves


def _layer_mask(layer, canvas: tuple[int, int]) -> np.ndarray | None:
    """The layer's mask as a canvas-sized 8-bit array, or ``None``."""
    if not layer.has_mask():
        return None
    try:
        mask_img = layer.mask.topil()
    except Exception:
        return None
    if mask_img is None:
        return None
    values = np.array(mask_img.convert("L"), dtype=np.uint8)
    full = np.full((canvas[1], canvas[0]), 255, np.uint8)
    left, top = int(layer.mask.left), int(layer.mask.top)
    mh, mw = values.shape[:2]
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(canvas[0], left + mw), min(canvas[1], top + mh)
    if x1 > x0 and y1 > y0:
        full[y0:y1, x0:x1] = values[y0 - top : y1 - top, x0 - left : x1 - left]
    return full


def _layer_rgba(layer, *, apply_mask: bool) -> np.ndarray | None:
    """The layer's own pixels as RGBA.

    The layer mask is deliberately **not** folded into alpha here. Alpha is the
    layer's own transparency; the mask is a separate channel. Multiplying them
    together on read and then writing both back applies the mask again on the
    next save -- each round trip would darken a masked edge further (measured:
    40 -> 6 -> ...). ``apply_masks`` is kept for callers that want a flattened
    preview but is off by default for editing.
    """
    try:
        img = layer.topil()
    except Exception as exc:  # psd-tools raises assorted internals
        raise UnsupportedPSD(f"could not decode layer {layer.name!r}: {exc}") from exc
    if img is None:
        return None
    rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
    if apply_mask and layer.has_mask():
        try:
            mask_img = layer.mask.topil()
        except Exception:
            mask_img = None
        if mask_img is not None:
            mask = np.array(mask_img.convert("L"), dtype=np.float32) / 255.0
            if mask.shape == rgba.shape[:2]:
                rgba[..., 3] = (rgba[..., 3].astype(np.float32) * mask).astype(np.uint8)
    # Do not leak paint stored behind transparent pixels: the writer trims to
    # the opaque bounds, so keeping colour under alpha=0 would lose it.
    rgba[rgba[..., 3] == 0] = 0
    return rgba


def load_psd(path: str | Path | IO[bytes], *, apply_masks: bool = False) -> LayerStack:
    """Read a PSD into a :class:`LayerStack` (bottom layer first).

    Each layer is placed at its true offset in the document; ``source_rect``
    remembers that placement so :func:`save_psd` can restore it exactly. Layer
    masks are kept on ``Layer.mask`` as a separate channel.
    """
    from psd_tools import PSDImage
    from psd_tools.constants import ColorMode

    psd = PSDImage.open(path)
    try:
        if psd.color_mode != ColorMode.RGB:
            raise UnsupportedPSD(
                f"{psd.color_mode.name} PSDs are not supported; save as RGB 8-bit."
            )
        if int(psd.depth) != 8:
            raise UnsupportedPSD(
                f"{psd.depth}-bit PSDs are not supported; save as RGB 8-bit."
            )
        canvas = (int(psd.width), int(psd.height))
        leaves = _iter_leaf_layers(psd)
        layers: list[Layer] = []
        for index, leaf in enumerate(leaves):
            rgba = _layer_rgba(leaf, apply_mask=apply_masks)
            if rgba is None:
                continue
            name = leaf.name or f"Layer {index + 1}"
            blend = str(getattr(leaf.blend_mode, "name", leaf.blend_mode)).lower()
            layer, _ = Layer.from_placed_rgba(
                name,
                rgba,
                canvas=canvas,
                at=(int(leaf.left), int(leaf.top)),
                part=Part.from_name(name),
                z=0,
                opacity=float(leaf.opacity) / 255.0,
                blend=blend,
                visible=bool(leaf.visible),
                clipping=bool(getattr(leaf, "clipping", False)),
            )
            # Keep the mask on the layer so it can be written back out, but note
            # it has *already* been folded into the alpha above; the export path
            # re-applies it deliberately (see psd_writer).
            layer.mask = _layer_mask(leaf, canvas)
            layers.append(layer)
        return LayerStack(layers, canvas, source=str(path))
    finally:
        del psd


# --- writing ---------------------------------------------------------------

_NUM_CHANNELS = 4  # RGBA


def save_psd(stack: LayerStack, path: str | Path, *, rle: bool = True) -> Path:
    """Write ``stack`` to ``path`` as an RGB 8-bit PSD, bottom layer first.

    Each layer is written at its :attr:`Layer.write_rect`, so a PSD read and
    written again keeps the artist's original layer bounds.
    """
    from .psd_writer import write_psd

    del rle  # the writer always emits raw channels
    return write_psd(stack, path)
