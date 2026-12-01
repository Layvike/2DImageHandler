"""Stacking order: the natural visual order, and inference when art lacks it.

Two independent pieces of knowledge live here:

1. :data:`VISUAL_RANK` — "if layers are labelled, this is the top-to-bottom
   stack that makes anime characters look correct". This is the order tool 2
   applies and tool 3 assumes.
2. :func:`infer_visual_order` — for flat, opaque anime art authored in
   "ink order" (background painted first, hair painted last), stacking order
   *equals* occlusion order. Working bottom-up, each layer's visible pixels are
   its own alpha minus everything already painted over it; the fraction that
   remains is how much of the layer the artist actually intended us to see.

Inference never reorders destructively on its own: tool 2 shows the derived
order for review, and every result carries the evidence used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # ``layers`` imports ``naming``, so avoid a runtime cycle
    from .layers import Layer

# Top -> bottom. Keep in sync with naming.VISUAL_ORDER (asserted in tests).
TOP_TO_BOTTOM: tuple[str, ...] = (
    "Hair_Front_Accent",
    "Hair_Front",
    "Eyebrow_L",
    "Eyebrow_R",
    "Eye_L_Lid",
    "Eye_R_Lid",
    "Eye_L_Pupil",
    "Eye_R_Pupil",
    "Eye_L_White",
    "Eye_R_White",
    "Mouth_Top",
    "Mouth_Bottom",
    "Beard",
    "Head_Base",
    "Nose",
    "Mouth_Inside",
    "Body",
    "Hair_Back",
)

# ``Other`` has no natural home; it is rendered directly on top of the master
# mesh (Head_Base) so unclassified details are not hidden behind it.
_RANK: dict[str, int] = {name: i for i, name in enumerate(TOP_TO_BOTTOM)}


def _part_name(part) -> str:
    return getattr(part, "value", str(part))


def visual_rank(part) -> int:
    """Rank in :data:`TOP_TO_BOTTOM` (lower = nearer the viewer)."""
    name = _part_name(part)
    if name == "Other":
        # Unclassified layers are drawn directly above the master mesh.
        return _RANK["Head_Base"] - 1
    return _RANK.get(name, len(TOP_TO_BOTTOM))


# --- occlusion / ink-order inference ---------------------------------------


@dataclass
class OrderEntry:
    """Ordering evidence for one layer."""

    layer: Layer
    #: fraction of the layer's own pixels that remain visible.
    visibility: float
    #: fraction of the layer's pixels hidden by layers painted above it.
    covered: float


@dataclass
class OrderResult:
    """A proposed bottom-to-top order plus the evidence behind it."""

    order: list[Layer]
    entries: list[OrderEntry]
    method: str  # "labels" | "ink"
    warnings: list[str]

    def completeness(self) -> float:
        """How much of each layer's visible pixels the order determines.

        ``1.0`` means every layer's visible pixels sit where the order says
        they can be seen, i.e. the occlusion model is self-consistent. It does
        not mean the flattened image matches (see :meth:`reproduces`).
        """
        if not self.entries:
            return 1.0
        return sum(min(1.0, max(0.0, e.visibility)) for e in self.entries) / len(self.entries)


def _alpha(layer: Layer) -> np.ndarray:
    return layer.img[..., 3]


def infer_visual_order(
    layers: list[Layer],
    *,
    background: Layer | None = None,
    min_visibility: float = 0.01,
) -> OrderResult:
    """Derive a bottom-to-top stack from occlusion alone.

    This is model inference: it answers "which layer is painted over which?"
    from coverage. It assumes art authored in ink order, where a fully visible
    layer was painted last (on top) and a covered layer was painted earlier.

    Algorithm (top-down sweep): ``painted`` tracks everything already covered
    from above. Each pass places the layer with the largest visible fraction
    of its own pixels, then paints it. Layers that differ in extent give
    decisive 1.0 / ~0.0 evidence and sort correctly. Layers with similar
    extents (a face and body that overlap almost entirely) give near-equal
    evidence; they then resolve in discovery order.

    Evidence is *not* symmetric: an outer eye white peeking out from behind a
    lid is mostly hidden and correctly placed behind it, while a lid with a
    narrow visible band is fully visible and correctly placed in front.

    What this cannot recover is art that was not painted in ink order: if two
    layers overlap but neither is ever hidden, there is no evidence and
    discovery order wins. The warnings list stays empty for such ties, so
    tool 2 can leave the original order instead of pretending to know better.

    Layers that are substantially hidden emit a warning rather than silently
    guessing.
    """
    warnings: list[str] = []
    active = [layer for layer in layers if layer.visible]

    painted: np.ndarray | None = None
    if background is not None:
        painted = (_alpha(background) > 0).astype(np.float32)

    entries: dict[int, OrderEntry] = {}
    placed: list[Layer] = []

    def visibility(layer: Layer) -> float:
        a = _alpha(layer).astype(np.float32) / 255.0
        total = float(a.sum())
        if total <= 0:
            return -1.0
        if painted is None:
            return 1.0
        if painted.shape != a.shape:
            raise ValueError("all layers must share one canvas size")
        return float((a * (1.0 - painted)).sum()) / total

    while active:
        for layer in [layer for layer in active if not _alpha(layer).any()]:
            entries[id(layer)] = OrderEntry(layer, 0.0, 0.0)
            active.remove(layer)
        if not active:
            break

        best_idx = -1
        best_vis = -1.0
        for idx, layer in enumerate(active):
            vis = visibility(layer)
            if best_idx < 0 or vis > best_vis:
                best_idx, best_vis = idx, vis
                if vis >= 0.995:
                    break  # decisive: nothing painted over it

        layer = active.pop(best_idx)
        a = _alpha(layer).astype(np.float32) / 255.0
        covered = 1.0 - best_vis
        entries[id(layer)] = OrderEntry(layer, best_vis, covered)
        if covered > 0.5:
            warnings.append(
                f"{layer.name!r} is {covered:.0%} hidden by layers painted above it; "
                "check this is intended (outer whites behind lids is normal)."
            )
        placed.append(layer)
        painted = (a > 0).astype(np.float32) if painted is None else np.maximum(painted, a)

    ordered = list(reversed(placed))  # sweep was top-first; store bottom-first
    result_entries = [entries[id(layer)] for layer in placed]
    for entry in result_entries:
        if entry.visibility < min_visibility:
            warnings.append(f"{entry.layer.name!r} is almost entirely hidden.")
    return OrderResult(ordered, result_entries, "ink", warnings)


def order_by_labels(layers: list[Layer]) -> OrderResult:
    """Re-stack labelled layers by natural visual order (stable within a rank).

    Layers are returned bottom-first with ``z`` renumbered to match, so callers
    can build a :class:`LayerStack` or render straight from the result.
    """
    # ``visual_rank`` is 0 at the *front* of the stack, and a bottom-up list
    # needs the backmost layer first, so the order is by descending rank.
    ranked = sorted(
        enumerate(layers), key=lambda pair: (-visual_rank(pair[1].part), pair[0])
    )
    ordered = [layer for _, layer in ranked]
    for z, layer in enumerate(ordered):
        layer.z = z
    entries = [OrderEntry(layer, 1.0, 0.0) for layer in ordered]
    warnings: list[str] = []
    unknown = [layer.name for layer in layers if _part_name(layer.part) == "Other"]
    if unknown:
        warnings.append(f"Unlabelled layers kept above the head base: {', '.join(unknown)}")
    return OrderResult(ordered, entries, "labels", warnings)


def order_layers(layers: list[Layer], method: str = "labels") -> OrderResult:
    """Public entry point used by both tool 2 and tool 3."""
    if method == "labels":
        return order_by_labels(layers)
    if method == "ink":
        return infer_visual_order(layers)
    raise ValueError(f"unknown ordering method {method!r}; use 'labels' or 'ink'")
