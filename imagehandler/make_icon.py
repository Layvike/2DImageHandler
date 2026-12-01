"""Generate the application icon from the app's own palette.

Deliberately not a hand-drawn asset: the icon is built from the same parts the
fixture character uses, so it stays in sync with the art and needs no binary to
be committed or reviewed.

    python -m imagehandler.make_icon
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

#: Sizes Windows asks for; 16 and 32 are the ones actually seen in the taskbar.
SIZES = (16, 24, 32, 48, 64, 128, 256)


def _rounded_mask(size: int, radius: float) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    # Distance to the rounded rectangle's edge, in pixels.
    dx = np.abs(xx - (size - 1) / 2) - (size / 2 - radius)
    dy = np.abs(yy - (size - 1) / 2) - (size / 2 - radius)
    outside = np.sqrt(np.clip(dx, 0, None) ** 2 + np.clip(dy, 0, None) ** 2)
    inside = np.clip(-np.maximum(dx, dy), 0, None)
    distance = outside - inside
    return np.clip(radius - distance + 0.5, 0.0, 1.0)


def _ellipse(size: int, cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    return np.clip((1.0 - d) * min(rx, ry) + 0.5, 0.0, 1.0)


def render(size: int) -> np.ndarray:
    """One icon frame as RGBA `uint8`.

    Small sizes get a *simplified* design: below ~24 px the fringe, eyes and
    mouth collapse into a solid blob, so the face is dropped to two eyes on a
    bare head. Rendering the detailed design at every size looked fine at 256
    and was illegible at 16, which is the size actually shown in the taskbar.
    """
    if size <= 24:
        return _render_simple(size)
    return _render_detailed(size)


def _render_simple(size: int) -> np.ndarray:
    s = float(size)
    canvas = np.zeros((size, size, 4), np.float32)
    corner = _rounded_mask(size, s * 0.22)
    canvas[..., :3] = np.array([34, 34, 38], np.float32)
    canvas[..., 3] = corner * 255.0

    head = _ellipse(size, s * 0.5, s * 0.52, s * 0.34, s * 0.36)
    _over(canvas, head * corner, np.array([232, 190, 160], np.float32))

    # Eyes big enough to survive: a dark rounded block each, no pupil or white.
    for side in (-1, 1):
        eye = _ellipse(size, s * (0.5 + side * 0.15), s * 0.54, s * 0.075, s * 0.11)
        _over(canvas, eye * corner, np.array([45, 45, 80], np.float32))
    return np.clip(canvas, 0, 255).astype(np.uint8)


def _render_detailed(size: int) -> np.ndarray:
    s = float(size)
    canvas = np.zeros((size, size, 4), np.float32)

    # Background: the app's dark canvas colour, rounded.
    bg = np.array([34, 34, 38], np.float32)
    corner = _rounded_mask(size, s * 0.22)
    canvas[..., :3] = bg
    canvas[..., 3] = corner * 255.0

    # Hair_Back behind, in the palette's violet.
    back = _ellipse(size, s * 0.5, s * 0.46, s * 0.36, s * 0.38)
    _over(canvas, back * corner, np.array([86, 60, 160], np.float32))

    # Head_Base: the skin tone the fixture uses.
    head = _ellipse(size, s * 0.5, s * 0.55, s * 0.26, s * 0.30)
    _over(canvas, head * corner, np.array([232, 190, 160], np.float32))

    # Two eyes with pupils, the app's most recognisable feature.
    for side in (-1, 1):
        cx = s * (0.5 + side * 0.105)
        white = _ellipse(size, cx, s * 0.56, s * 0.075, s * 0.085)
        _over(canvas, white * corner, np.array([250, 250, 252], np.float32))
        pupil = _ellipse(size, cx, s * 0.575, s * 0.038, s * 0.052)
        _over(canvas, pupil * corner, np.array([40, 40, 90], np.float32))

    # Hair_Front: a fringe across the top of the head.
    fringe = _ellipse(size, s * 0.5, s * 0.34, s * 0.29, s * 0.15)
    _over(canvas, fringe * corner, np.array([120, 84, 200], np.float32))

    # Mouth: a small warm curve, kept to one pixel at 16px so it does not mush.
    mouth = _ellipse(size, s * 0.5, s * 0.71, s * 0.055, max(0.5, s * 0.022))
    _over(canvas, mouth * corner, np.array([170, 70, 80], np.float32))

    return np.clip(canvas, 0, 255).astype(np.uint8)


def _over(canvas: np.ndarray, alpha: np.ndarray, colour: np.ndarray) -> None:
    """Composite ``colour`` onto ``canvas`` with the given coverage."""
    a = alpha[..., None]
    canvas[..., :3] = colour * a + canvas[..., :3] * (1.0 - a)
    canvas[..., 3] = np.clip(alpha * 255.0 + canvas[..., 3] * (1.0 - a[..., 0]), 0, 255)


def save_icon(path: str | Path) -> Path:
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    largest = Image.fromarray(render(256), "RGBA")
    # Pillow picks the largest frame and re-samples the rest; passing explicit
    # sizes keeps small sizes crisp instead of blurring a downscaled 256.
    frames = [Image.fromarray(render(size), "RGBA") for size in SIZES]
    largest.save(path, format="ICO", sizes=[(s, s) for s in SIZES], append_images=frames[1:])
    return path


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[1]
    target = Path(argv[0]) if argv else root / "assets" / "icon.ico"
    path = save_icon(target)
    print(f"wrote {path} ({path.stat().st_size:,} bytes, {len(SIZES)} sizes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
