"""Layer assembly for tool 2: re-order, re-label and trim a layer stack.

Tool 2 turns whatever the artist drew into the stack the rig assumes:

1. **label** every layer with a canonical part (by name, or by hand),
2. **order** those layers into the natural visual stack,
3. **trim** the pixels each layer hides, so a layer does not carry a copy of
   whatever is painted over it. Double-painted pixels are not merely wasteful:
   at rig time they slide out from under the covering layer and smudge.

Trimming is the same occlusion arithmetic as ordering, run top-down over the
final order, and it is *reversible* — the original pixels stay in
``Layer.orig_*`` so the user can undo.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .layers import Layer, LayerStack
from .naming import Part
from .ordering import OrderResult, order_by_labels, infer_visual_order, visual_rank


@dataclass
class TrimReport:
    """Per-layer result of :func:`trim_hidden_pixels`."""

    layer: Layer
    before: int  # non-transparent pixels before
    after: int  # non-transparent pixels after
    removed: int

    @property
    def removed_fraction(self) -> float:
        return self.removed / self.before if self.before else 0.0


def trim_hidden_pixels(layers_bottom_up: list[Layer]) -> list[TrimReport]:
    """Remove pixels each layer hides behind the layers above it, in place.

    ``layers_bottom_up`` must already be in final stacking order. A layer keeps
    only pixels that are *not* fully covered by some visible layer above it.

    Anti-aliased edges are preserved: lower pixels are removed only where an
    *opaque interior pixel* sits directly above them. Using each upper layer's
    own alpha per-pixel would also work, but this is stricter and far simpler to
    reason about: a soft rim never eats the layer beneath it, and the remaining
    duplicate pixels under a rim are harmless (a rim is exactly where two
    layers are supposed to blend).

    Fully transparent result keeps the layer (it is still named and valid) but
    it has no bounds, so export skips it.
    """
    doc_h, doc_w = layers_bottom_up[0].img.shape[:2] if layers_bottom_up else (0, 0)
    covered = np.zeros((doc_h, doc_w), np.float32)
    reports: list[TrimReport] = []

    for layer in reversed(layers_bottom_up):  # top-down
        alpha = layer.img[..., 3]
        before = int((alpha > 0).sum())
        if layer.visible and covered.any():
            keep = covered < 1.0
            alpha_new = np.where(keep, alpha, 0).astype(np.uint8)
            layer.img[..., 3] = alpha_new
            layer.img[alpha_new == 0] = 0
            layer.refresh_bbox()
        after = int((layer.img[..., 3] > 0).sum())
        reports.append(TrimReport(layer, before, after, before - after))
        if layer.visible:
            covered = np.maximum(covered, (alpha == 255).astype(np.float32))

    reports.reverse()
    return reports


@dataclass
class Assembly:
    """A tool 2 document: the layers plus the ordering evidence."""

    size: tuple[int, int]
    layers: list[Layer]  # bottom-up
    source: str = ""
    order_result: OrderResult | None = None
    last_trim: list[TrimReport] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def from_stack(cls, stack: LayerStack) -> "Assembly":
        return cls(stack.size, list(stack.layers), stack.source)

    # -- queries ----------------------------------------------------------
    @property
    def stack(self) -> LayerStack:
        return LayerStack(list(self.layers), self.size, source=self.source)

    def top_down(self) -> list[Layer]:
        return list(reversed(self.layers))

    def composite(self) -> np.ndarray:
        """Current flattened result (RGBA), used for the preview and checks."""
        return self.stack.composite()

    def labelled_fraction(self) -> float:
        if not self.layers:
            return 1.0
        known = sum(1 for layer in self.layers if layer.part is not Part.OTHER)
        return known / len(self.layers)

    def duplicates(self) -> dict[Part, list[Layer]]:
        """Parts that appear on more than one layer (usually a mistake)."""
        seen: dict[Part, list[Layer]] = {}
        for layer in self.layers:
            if layer.part is Part.OTHER:
                continue
            seen.setdefault(layer.part, []).append(layer)
        return {part: group for part, group in seen.items() if len(group) > 1}

    # -- edits ------------------------------------------------------------
    def set_part(self, layer: Layer, part: Part) -> None:
        layer.part = part

    def move(self, index: int, new_index: int) -> None:
        layer = self.layers.pop(index)
        self.layers.insert(max(0, min(new_index, len(self.layers))), layer)
        self._renumber()

    def remove(self, layer: Layer) -> None:
        self.layers = [item for item in self.layers if item is not layer]
        self._renumber()

    def reorder(self, method: str = "labels") -> OrderResult:
        """Re-stack the layers; returns the evidence (warnings included)."""
        if method == "labels":
            result = order_by_labels(list(self.layers))
        elif method == "ink":
            result = infer_visual_order(list(self.layers))
        else:
            raise ValueError(f"unknown ordering method {method!r}")
        self.layers = list(result.order)
        self.order_result = result
        self._renumber()
        return result

    def trim(self) -> list[TrimReport]:
        self.last_trim = trim_hidden_pixels(self.layers)
        return self.last_trim

    def _renumber(self) -> None:
        for z, layer in enumerate(self.layers):
            layer.z = z

    # -- diagnostics ------------------------------------------------------
    def check(self) -> list[str]:
        """Problems that would make the export or rig wrong, in plain language."""
        problems: list[str] = []
        if not self.layers:
            problems.append("there are no layers")
            return problems
        if not any(layer.part is Part.HEAD_BASE for layer in self.layers):
            problems.append(
                "no Head_Base layer: the rig needs one layer to attach the face to "
                "(rename your face layer to Head_Base)"
            )
        for part, group in self.duplicates().items():
            names = ", ".join(layer.name for layer in group)
            problems.append(f"{part.value} is used by {len(group)} layers ({names})")
        rank_order = [visual_rank(layer.part) for layer in self.layers]
        if rank_order != sorted(rank_order, reverse=True):
            # Bottom-up list: rank must decrease toward the top of the list.
            problems.append(
                "layers are not in visual order yet - press 'Apply natural order'"
            )
        empty = [layer.name for layer in self.layers if layer.bbox is None]
        if empty:
            problems.append(f"empty layers: {', '.join(empty)}")
        return problems


def split_letters_by_connected_component(layer: Layer, *, min_area: int = 8) -> list[Layer]:
    """Split a layer into one layer per connected blob ("left"/"right" parts).

    Useful when a single ``Eye`` layer on a flat image contains both eyes: the
    two blobs become separate layers the user can label ``Eye_L_*`` and
    ``Eye_R_*``. Blobs are ordered left-to-right and named ``<name> 1..N``.
    """
    import cv2

    alpha = layer.img[..., 3]
    count, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 0).astype(np.uint8), connectivity=8)
    blobs = []
    for idx in range(1, count):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        left = int(stats[idx, cv2.CC_STAT_LEFT])
        blobs.append((left, idx))
    if len(blobs) < 2:
        return [layer]
    blobs.sort()
    out: list[Layer] = []
    for number, (_left, idx) in enumerate(blobs, start=1):
        piece = layer.copy()
        piece.name = f"{layer.name} {number}"
        piece.meta["split_from"] = layer.name
        mask = (labels == idx).astype(np.uint8) * 255
        piece.img[..., 3] = np.where(mask > 0, piece.img[..., 3], 0).astype(np.uint8)
        piece.img[piece.img[..., 3] == 0] = 0
        piece.source_rect = None  # trimmed: bounds must describe the real pixels
        piece.refresh_bbox()
        out.append(piece)
    return out


def bbox_of(layer: Layer) -> str:
    """Human-readable bounds for the layer list."""
    if layer.bbox is None:
        return "empty"
    x0, y0, x1, y1 = layer.bbox
    return f"{x1 - x0}x{y1 - y0} @ {x0},{y0}"


__all__ = [
    "Assembly",
    "TrimReport",
    "trim_hidden_pixels",
    "split_letters_by_connected_component",
    "bbox_of",
]
