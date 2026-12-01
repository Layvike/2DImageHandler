"""Segmentation tests against synthetic images with known ground truth."""

from __future__ import annotations

import numpy as np
import pytest

from imagehandler.core.segment import (
    apply_mask,
    feather,
    magic_wand,
    refine_edges,
    rgb_to_lab,
    subject_mask,
)


def _scene(size=(64, 64), bg=(240, 240, 240), fg=(60, 60, 160)):
    """Flat background with a filled rectangle of foreground in the middle."""
    h, w = size
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :] = bg
    img[16:48, 16:48] = fg
    return img


def test_lab_conversion_is_reasonable():
    lab = rgb_to_lab(np.array([[[255, 255, 255], [0, 0, 0]]], np.uint8))
    # White is near L=100, black near L=0 in CIELAB (OpenCV's 8-bit encoding is
    # L*255/100, so values scale accordingly).
    assert lab[0, 0, 0] > lab[0, 1, 0]
    assert abs(lab[0, 1, 0]) < 5


def test_magic_wand_selects_the_flat_region_only():
    img = _scene()
    result = magic_wand(img, (2, 2), tolerance=10)
    assert result.mask[0, 0]
    assert not result.mask[32, 32]  # centre is the other colour
    # Background is everything except the 32x32 square.
    assert result.area == 64 * 64 - 32 * 32


def test_magic_wand_on_foreground_selects_the_square():
    img = _scene()
    result = magic_wand(img, (32, 32), tolerance=10)
    assert result.mask[32, 32]
    assert not result.mask[0, 0]
    assert result.area == 32 * 32


def test_global_mode_does_not_leak_across_disconnected_regions():
    img = _scene()
    # Two separate blue islands and one background.
    img[2:8, 2:8] = (60, 60, 160)
    img[56:62, 56:62] = (60, 60, 160)
    contiguous = magic_wand(img, (4, 4), tolerance=10, contiguous=True)
    assert not contiguous.mask[58, 58]
    global_mode = magic_wand(img, (4, 4), tolerance=10, contiguous=False)
    assert global_mode.mask[58, 58]


def test_wand_follows_a_gradient_background():
    # A wand that only compares with the seed colour would stop after the first
    # few rows of a gradient. A gentle ramp (a sky, a vignette) must be followed
    # all the way across.
    h = w = 96
    ramp = np.linspace(0, 1, h)[:, None, None] * np.array([0, 0, 40])
    img = np.clip(np.full((h, w, 3), 60) + ramp, 0, 255).astype(np.uint8)
    result = magic_wand(img, (4, 4), tolerance=10)
    assert result.mask[4, 4]
    assert result.mask[h - 1, 4], "wand stopped early in the gradient"
    assert result.mask.mean() > 0.99


def test_wand_stops_at_a_strong_edge():
    img = _scene()
    result = magic_wand(img, (2, 2), tolerance=40)
    assert result.mask[0, 0]
    assert not result.mask[32, 32], "wand crossed the character outline"


def test_wand_on_large_images_stays_interactive():
    # A wand click is a mouse gesture: it must not take seconds.
    import time

    h, w = 900, 700
    img = np.full((h, w, 3), 205, np.uint8)
    img[200:700, 200:500] = (30, 60, 120)
    start = time.perf_counter()
    result = magic_wand(img, (2, 2), tolerance=18)
    elapsed = time.perf_counter() - start
    assert not result.mask[400, 350]
    assert elapsed < 2.0, f"wand took {elapsed:.1f}s"


def test_multiple_seeds_are_unioned():
    img = _scene()
    img[2:6, 2:6] = (200, 40, 40)
    res = magic_wand(img, [(3, 3), (32, 32)], tolerance=10)
    assert res.mask[3, 3]
    assert res.mask[32, 32]


def test_seed_outside_image_is_reported_not_crashing():
    img = _scene()
    res = magic_wand(img, (999, 999), tolerance=10)
    assert res.area == 0
    assert any("outside" in w for w in res.warnings)


def test_wand_does_not_treat_empty_canvas_as_the_art():
    img = np.zeros((32, 32, 4), np.uint8)
    img[8:24, 8:24] = (10, 20, 30, 255)
    res = magic_wand(img, (0, 0), tolerance=10)
    assert res.mask[0, 0]
    assert not res.mask[16, 16]


def test_feather_produces_soft_edges():
    mask = np.zeros((32, 32), bool)
    mask[8:24, 8:24] = True
    soft = feather(mask, radius=3)
    assert soft.dtype == np.uint8
    assert soft[16, 16] == 255
    assert soft[0, 0] == 0
    assert 0 < soft[7, 16] < 255  # the pixel just outside the hard edge


def test_refine_edges_grows_into_antialiased_rim_only():
    img = np.zeros((32, 32, 3), np.uint8)
    img[:, :] = (250, 250, 250)
    img[8:24, 8:24] = (20, 40, 80)
    mask = np.zeros((32, 32), bool)
    # Mask one pixel narrower than the shape, simulating a hard cut.
    mask[9:23, 9:23] = True
    refined = refine_edges(img, mask, spread=1, snap=30)
    assert refined[8, 16]  # grown into the dark rim
    assert not refined[0, 0]  # did not leak into the background


def test_subject_mask_uses_existing_alpha():
    img = np.zeros((32, 32, 4), np.uint8)
    img[4:12, 4:12] = (1, 2, 3, 255)
    mask = subject_mask(img)
    assert mask[6, 6]
    assert not mask[20, 20]


def test_subject_mask_finds_the_character_on_a_flat_background():
    img = _scene()
    mask = subject_mask(img, tolerance=12)
    assert mask[32, 32]
    assert not mask[0, 0]
    # The whole square, allowing the cleanup pass to nibble the corners.
    assert mask[16:48, 16:48].mean() > 0.9


def test_subject_mask_keeps_the_whole_character_inset_on_a_background():
    """The realistic case: art with a margin, on a camera-ish background."""
    from imagehandler.core.fixtures import build_character_layers

    art = build_character_layers()  # 256x320, drawn flush to its own bottom
    comp = art[0].composite()
    h, w = 400, 340
    scene = np.full((h, w, 3), 205, np.uint8)
    y0, x0 = 40, 42
    alpha = comp[..., 3:4] / 255.0
    scene[y0 : y0 + 320, x0 : x0 + 256] = (
        comp[..., :3] * alpha + 205 * (1 - alpha)
    ).astype(np.uint8)
    truth = np.zeros((h, w), bool)
    truth[y0 : y0 + 320, x0 : x0 + 256] = comp[..., 3] > 0

    mask = subject_mask(scene, tolerance=18)
    kept = (mask & truth).sum() / max(1, truth.sum())
    leak = int((mask & ~truth).sum())
    assert kept > 0.99, f"lost {1 - kept:.1%} of the character"
    assert leak < 0.01 * h * w, f"kept {leak} background pixels"


def test_apply_mask_zeroes_outside_pixels():
    img = _scene()
    mask = magic_wand(img, (32, 32), tolerance=10).mask
    cut = apply_mask(img, mask)
    assert cut[32, 32, 3] == 255
    assert cut[0, 0, 3] == 0
    # Invisible pixels must not carry the background colour.
    assert cut[0, 0, :3].tolist() == [0, 0, 0]


def test_wand_is_deterministic():
    img = _scene()
    a = magic_wand(img, (32, 32), tolerance=15).mask
    b = magic_wand(img, (32, 32), tolerance=15).mask
    np.testing.assert_array_equal(a, b)
