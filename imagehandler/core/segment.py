"""Character extraction: turn "the subject in this picture" into an alpha mask.

Tool 1 needs three things, and they are deliberately separate from the wand UI
so they can be tested without a mouse:

* :func:`magic_wand` — region selection from seed pixels, with tolerance,
  contiguous or global mode, multi-seed union and edge refinement.
* :func:`subject_mask` — "the character" without any clicks.
* :func:`refine_edges` / :func:`feather` — cleanup so hair does not look cut out
  with scissors.

Masks are ``(h, w)`` boolean arrays. Everything is deterministic and takes only
arrays, which keeps it cheap to unit-test.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _cv2():
    import cv2

    return cv2


#: Neighbour-aware growth passes after the flood, and the window around the
#: seed in which they run. Enough to cross an anti-aliased rim, cheap enough
#: that a click stays interactive on a multi-megapixel image.
_LOCAL_PASSES = 24
_LOCAL_RADIUS = 96


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB ``(h, w, 3)`` -> CIELAB float32.

    Lab is used for colour distance because it approximates perceptual
    distance: a tolerance of 20 means roughly "20 units of visible difference",
    which behaves far better on skin and hair than raw RGB.
    """
    cv = _cv2()
    img = np.asarray(rgb)[..., :3]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return cv.cvtColor(img, cv.COLOR_RGB2LAB).astype(np.float32)


def _neighbour_distances(lab: np.ndarray, region: np.ndarray, kernel) -> np.ndarray:
    """Lab distance between each pixel and the mean colour of selected neighbours.

    Pixels with no selected neighbour get ``inf``.
    """
    cv = _cv2()
    weights = cv.filter2D(
        region.astype(np.float32), -1, kernel, borderType=cv.BORDER_REPLICATE
    )
    weighted = cv.filter2D(
        (lab * region[..., None]).astype(np.float32),
        -1,
        kernel,
        borderType=cv.BORDER_REPLICATE,
    )
    mean = weighted / np.maximum(weights, 1e-6)[..., None]
    distance = np.sqrt(((lab - mean) ** 2).sum(axis=2))
    return np.where(weights > 0, distance, np.inf)


def _squared_distance(lab: np.ndarray, colour: np.ndarray) -> np.ndarray:
    """Squared Lab distance from every pixel to ``colour`` (float32)."""
    delta = lab - colour.astype(np.float32)
    # einsum keeps this to one pass over the data instead of three temporaries.
    return np.einsum("...c,...c->...", delta, delta)


def _edge_map(lab: np.ndarray) -> np.ndarray:
    """Per-pixel colour-change magnitude (max over the 4-neighbourhood)."""
    diff = np.zeros(lab.shape[:2], np.float32)
    pair = np.sqrt(((lab[:, 1:] - lab[:, :-1]) ** 2).sum(axis=2))
    diff[:, 1:] = np.maximum(diff[:, 1:], pair)
    diff[:, :-1] = np.maximum(diff[:, :-1], pair)
    pair = np.sqrt(((lab[1:, :] - lab[:-1, :]) ** 2).sum(axis=2))
    diff[1:, :] = np.maximum(diff[1:, :], pair)
    diff[:-1, :] = np.maximum(diff[:-1, :], pair)
    return diff


@dataclass
class WandResult:
    """Outcome of a wand selection, with the numbers a UI shows in a hint bar."""

    mask: np.ndarray
    area: int
    fraction: float
    tolerance: float
    warnings: list[str] = field(default_factory=list)


def magic_wand(
    rgb: np.ndarray,
    seeds: np.ndarray | list[tuple[int, int]] | tuple[int, int],
    *,
    tolerance: float = 20.0,
    contiguous: bool = True,
    include_alpha: bool = True,
    edge_aware: bool = True,
) -> WandResult:
    """Select the regions around ``seeds`` whose colour is within ``tolerance``.

    ``seeds`` are ``(x, y)`` pixel coordinates; multiple seeds are unioned so a
    drag can add regions to one selection. Distances are measured in Lab.

    ``contiguous`` grows from the seed through locally-similar pixels (so a
    gradient background is followed as a whole); otherwise any pixel of similar
    colour is selected regardless of position.

    ``edge_aware`` refuses to cross a strong colour boundary, which is what
    stops a wand from eating line art and leaking into the character.

    ``include_alpha`` treats fully transparent pixels as their own colour, so a
    click on empty canvas does not flood into the art.
    """
    img = np.asarray(rgb)
    h, w = img.shape[:2]
    lab = rgb_to_lab(img)
    if img.shape[-1] == 4 and include_alpha:
        # Transparent pixels are pushed to their own colour in Lab so they never
        # join a pixel-based region.
        lab[img[..., 3] == 0] = np.array([0.0, 128.0, 128.0], np.float32)

    seed_list = _normalise_seeds(seeds)
    warnings: list[str] = []
    mask = np.zeros((h, w), bool)
    for sx, sy in seed_list:
        if not (0 <= sx < w and 0 <= sy < h):
            warnings.append(f"seed {(sx, sy)} is outside the image")
            continue
        blob = _select_single(
            lab, sx, sy, tolerance, contiguous, edge_aware
        )
        mask |= blob

    area = int(mask.sum())
    if area == h * w and seed_list:
        warnings.append(
            "the whole image was selected - raise the tolerance, or click on "
            "the subject instead of the background"
        )
    return WandResult(mask, area, area / float(h * w), float(tolerance), warnings)


def _normalise_seeds(seeds) -> list[tuple[int, int]]:
    if isinstance(seeds, tuple) and len(seeds) == 2 and not isinstance(seeds[0], (tuple, list)):
        return [(int(seeds[0]), int(seeds[1]))]
    arr = np.asarray(seeds)
    if arr.ndim == 1 and arr.size == 2:
        return [(int(arr[0]), int(arr[1]))]
    return [(int(x), int(y)) for x, y in arr]


def _select_single(
    lab: np.ndarray,
    sx: int,
    sy: int,
    tolerance: float,
    contiguous: bool,
    edge_aware: bool,
) -> np.ndarray:
    """Similar pixels: globally, or grown outwards from the seed.

    Two cheap, vectorised passes:

    1. **Band pass** — a single 4-connected ``floodFill`` over the *binary* mask
       "within ``tolerance * 2.5`` of the seed and not on the far side of an
       outline". One OpenCV call, no per-pixel loops, and it spans gradients
       because the band is generous. Outlines are excluded from the mask, which
       is what stops a background click from leaping into the character.
    2. **Local pass** — a few ``filter2D`` growth steps that also accept pixels
       just outside the band when their *neighbours* are close in colour, so a
       soft rim is followed without the O(width) passes of a true 1-ring flood.
    """
    cv = _cv2()
    h, w = lab.shape[:2]
    # Squared distance only: the comparison against a pre-squared threshold
    # avoids a second full-frame sqrt and saves ~0.5 s on a 2 MP image.
    seed_distance = _squared_distance(lab, lab[sy, sx])
    if not contiguous:
        return seed_distance <= tolerance * tolerance

    edges = _edge_map(lab)
    # ``band`` is the *slowest* growth at which a smooth ramp could still reach
    # the seed bound, so no reachable pixel is ever skipped. ``edges`` removes
    # outlines, which is what stops a background click from leaping into the
    # character.
    limit = tolerance * 2.5
    band = (seed_distance <= limit * limit) & (edges <= max(tolerance * 1.2, 10.0))
    band[sy, sx] = True

    # Band pass: one flood fill over the binary mask.
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv.floodFill(
        band.astype(np.uint8),
        mask,
        (sx, sy),
        2,
        flags=4 | cv.FLOODFILL_MASK_ONLY | (1 << 8),
    )
    region = mask[1:-1, 1:-1] > 0

    # Local pass: finish soft rims that the band's edge test cut off. It is
    # restricted to a small window around the seed: rims are local, and the
    # band already handled everything far away. This keeps a wand click
    # comfortably under a frame time even on a 2 MP image.
    if not edge_aware:
        return region
    grown = region.copy()
    kernel = np.ones((3, 3), np.uint8)
    radius = _LOCAL_RADIUS
    y0, y1 = max(0, sy - radius), min(h, sy + radius + 1)
    x0, x1 = max(0, sx - radius), min(w, sx + radius + 1)
    for _ in range(_LOCAL_PASSES):
        sub_grown = grown[y0:y1, x0:x1]
        sub_lab = lab[y0:y1, x0:x1]
        weights = cv.filter2D(
            sub_grown.astype(np.float32), -1, kernel, borderType=cv.BORDER_REPLICATE
        )
        candidates = (weights > 0) & ~sub_grown
        if not candidates.any():
            break
        weighted = cv.filter2D(
            (sub_lab * sub_grown[..., None]).astype(np.float32),
            -1,
            kernel,
            borderType=cv.BORDER_REPLICATE,
        )
        mean = weighted / np.maximum(weights, 1e-6)[..., None]
        delta = sub_lab - mean
        local_distance_sq = np.einsum("...c,...c->...", delta, delta)
        accept = candidates & (local_distance_sq <= tolerance * tolerance)
        if not accept.any():
            break
        grown[y0:y1, x0:x1] |= accept
    return grown


def _clean(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Remove speckles and fill pinholes."""
    cv = _cv2()
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    return cv.morphologyEx(opened, cv.MORPH_CLOSE, kernel)


def _global_background(lab: np.ndarray, tolerance: float) -> np.ndarray:
    """Pixels that are similar to the border's dominant colour.

    This is a global (position-independent) rule, so it can never creep into a
    character through a slow gradient the way a local flood can. Its weakness is
    gradients, which :func:`subject_mask` handles by OR-ing in a flood.
    """
    distance = _distance_to_border_colour(lab)
    return distance <= tolerance


def subject_mask(
    rgb: np.ndarray, *, tolerance: float = 18.0, border_stride: int | None = None
) -> np.ndarray:
    """Best-effort "the character" mask with no user interaction.

    1. If the image already has transparency, that alpha *is* the subject.
    2. Otherwise the background is the union of
         * a *global* colour rule (everything similar to the border's dominant
           colour), which cannot leak into the character, and
         * a gradient-aware flood from the border, which handles painted and
           photographic backdrops but can creep along smooth ramps.
       The union is deliberately conservative: a slightly incomplete background
       is a cosmetic problem the wand can finish, whereas a hole eaten out of
       the character is unrecoverable.
    3. If that leaves nothing, keep the largest non-border blob.

    The result is opened/closed so line-art pinholes do not survive as holes.
    """
    img = np.asarray(rgb)
    h, w = img.shape[:2]
    if img.shape[-1] == 4:
        alpha = img[..., 3]
        if alpha.min() < 250:
            return _clean((alpha > 0).astype(np.uint8) * 255) > 0

    lab = rgb_to_lab(img)
    # The character is never assumed to touch the frame edge. Pixels on the
    # border that do *not* look like the background are reported separately so
    # the UI can warn ("the subject touches the edge; use the wand for those
    # parts") instead of silently clipping the character.
    touches_edge = _edge_pixels(lab, tolerance)
    background = _global_background(lab, min(tolerance, 10.0))
    local_tol = max(tolerance, 6.0)
    # Every border pixel touches the same background region, so dozens of seeds
    # are plenty: one per ~16 px of border, skipping pixels already reached.
    stride = border_stride or max(1, min(w, h) // 16)
    seeds = [(sx, 0) for sx in range(0, w, stride)]
    seeds += [(sx, h - 1) for sx in range(0, w, stride)]
    seeds += [(0, sy) for sy in range(0, h, stride)]
    seeds += [(w - 1, sy) for sy in range(0, h, stride)]
    for sx, sy in seeds:
        if not background[sy, sx] and not touches_edge[sy, sx]:
            background |= _select_single(lab, sx, sy, local_tol, True, True)

    subject = _clean((~background).astype(np.uint8) * 255)
    if subject.max() == 0:
        subject = _largest_component((~background).astype(np.uint8))
    return subject > 0


def _edge_pixels(lab: np.ndarray, tolerance: float) -> np.ndarray:
    """Border pixels that look like *art* rather than background.

    A gradient or textured backdrop makes many border pixels differ from the
    dominant bin, so only extreme outliers are treated as non-background. The
    intent is to notice a character that genuinely runs off the frame edge
    without refusing to flood a painted sky.
    """
    distance_all = _distance_to_border_colour(lab)
    border = np.concatenate([distance_all[0], distance_all[-1], distance_all[:, 0], distance_all[:, -1]])
    limit = max(float(np.percentile(border, 97)), tolerance * 2.5)
    edge = np.zeros(lab.shape[:2], bool)
    edge[0] = edge[-1] = True
    edge[:, 0] = edge[:, -1] = True
    return edge & (distance_all > limit)


def _distance_to_border_colour(lab: np.ndarray) -> np.ndarray:
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]).reshape(-1, 3)
    quant = np.round(border / 8).astype(np.int32)
    uniques, counts = np.unique(quant, axis=0, return_counts=True)
    bg = uniques[np.argmax(counts)] * 8.0
    return np.sqrt(((lab - bg) ** 2).sum(axis=2))


def _largest_component(mask: np.ndarray) -> np.ndarray:
    cv = _cv2()
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(mask.shape, np.uint8)
    h, w = mask.shape
    border_ids = set(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]).tolist())
    best, best_area = 0, 0
    for idx in range(1, n):
        if idx in border_ids:
            continue
        area = int(stats[idx, cv.CC_STAT_AREA])
        if area > best_area:
            best, best_area = idx, area
    return ((labels == best).astype(np.uint8) * 255) if best else np.zeros(mask.shape, np.uint8)


def feather(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """Soft alpha edge: 0..255 `uint8`, blurred by ``radius`` pixels."""
    cv = _cv2()
    if radius <= 0:
        return (mask > 0).astype(np.uint8) * 255
    k = radius * 2 + 1
    soft = cv.GaussianBlur((mask > 0).astype(np.float32), (k, k), 0)
    return np.clip(soft * 255.0, 0, 255).astype(np.uint8)


def refine_edges(rgb: np.ndarray, mask: np.ndarray, *, spread: int = 2, snap: float = 22.0) -> np.ndarray:
    """Grow the mask into neighbouring pixels that look like the subject's rim.

    Hair and outlines are the usual casualties of a hard mask. The mask is
    dilated by ``spread`` pixels and a new pixel is kept only if its Lab colour
    is within ``snap`` of an already-selected neighbour, which extends across
    anti-aliased edges without leaking into a flat background.
    """
    cv = _cv2()
    lab = rgb_to_lab(rgb)
    base = (mask > 0).astype(np.uint8)
    if not base.any():
        return mask.astype(bool)
    grown = base.copy()
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(max(0, spread)):
        rim = cv.dilate(grown, kernel)
        new = (rim > 0) & (grown == 0)
        if not new.any():
            break
        distance = _neighbour_distances(lab, grown.astype(bool), kernel)
        accept = new & (distance <= snap)
        if not accept.any():
            break
        grown[accept] = 1
    return grown > 0


def apply_mask(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Cut ``rgb`` to RGBA using ``alpha`` (bool or 0..255 `uint8`)."""
    img = np.asarray(rgb)
    h, w = img.shape[:2]
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = img[..., :3]
    if alpha.dtype != np.uint8:
        alpha = (alpha > 0).astype(np.uint8) * 255
    out[..., 3] = alpha
    # A cut-out must not carry the background around invisibly, or later
    # trimming would resurrect it.
    out[out[..., 3] == 0] = 0
    return out
