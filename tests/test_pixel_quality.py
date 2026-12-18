"""Tests for `tglc.pixel_quality`: the per-cadence mask of pixels that fits leave out."""

from hypothesis import given, settings, strategies as st
import numpy as np
from scipy.ndimage import binary_dilation

from tglc.pixel_quality import (
    FIT_SATURATION_DILATION,
    get_fit_saturation_level,
    get_unusable_pixel_mask,
)


def test_get_fit_saturation_level_is_upstream_rate_times_exposure():
    assert FIT_SATURATION_DILATION == 1
    assert get_fit_saturation_level(1.0) == 80_000
    assert get_fit_saturation_level(158.4) == 80_000 * 158.4


def _upstream_pixel_mask(flux, saturation_limit, saturation_dilation=1):
    """`build_pixel_mask` of the original TGLC package, for one image and no base mask."""
    mask = ~np.isfinite(flux) | (flux == 0)
    saturated = np.isfinite(flux) & (flux >= saturation_limit)
    if saturation_dilation:
        saturated = binary_dilation(saturated, iterations=int(saturation_dilation))
    return mask | saturated


def test_get_unusable_pixel_mask_flags_saturated_pixels_and_their_neighbours():
    raw_images = np.full((3, 5, 5), 100.0)
    raw_images[1, 2, 2] = 150.0  # a pixel at the level is saturated
    raw_images[2, 0, 4] = 500.0
    nothing = np.zeros((5, 5), dtype=bool)
    cross = nothing.copy()
    cross[2, 1:4] = cross[1:4, 2] = True
    corner = nothing.copy()
    corner[0, 3:] = corner[1, 4] = True

    unusable = get_unusable_pixel_mask(raw_images, 150.0)

    # Each cadence has its own mask: saturation doesn't spread to the cadences around it
    np.testing.assert_array_equal(unusable, np.stack([nothing, cross, corner]))
    np.testing.assert_array_equal(
        get_unusable_pixel_mask(raw_images, 150.1), np.stack([nothing, nothing, corner])
    )


def test_get_unusable_pixel_mask_flags_non_finite_and_zero_pixels_without_spreading():
    raw_images = np.full((1, 5, 5), 100.0)
    raw_images[0, 0, 0] = np.nan
    raw_images[0, 2, 2] = np.inf
    raw_images[0, 4, 4] = 0.0
    raw_images[0, 3, 0] = -10.0  # negative flux is usable
    expected = np.zeros((1, 5, 5), dtype=bool)
    expected[0, 0, 0] = expected[0, 2, 2] = expected[0, 4, 4] = True

    np.testing.assert_array_equal(get_unusable_pixel_mask(raw_images, 1e9), expected)
    np.testing.assert_array_equal(get_unusable_pixel_mask(raw_images, None), expected)


def test_get_unusable_pixel_mask_dilation_steps():
    raw_images = np.full((1, 7, 7), 1.0)
    raw_images[0, 3, 3] = 9.0

    assert get_unusable_pixel_mask(raw_images, 5.0, saturation_dilation=0).sum() == 1
    assert get_unusable_pixel_mask(raw_images, 5.0).sum() == 5
    assert get_unusable_pixel_mask(raw_images, 5.0, saturation_dilation=2).sum() == 13
    assert get_unusable_pixel_mask(raw_images, None).sum() == 0


@settings(deadline=None)
@given(st.integers(0, 2**32 - 1), st.integers(0, 2), st.floats(0.0, 0.3))
def test_get_unusable_pixel_mask_matches_upstream_rule_cadence_by_cadence(
    seed, dilation, bad_share
):
    rng = np.random.default_rng(seed)
    raw_images = rng.uniform(1.0, 100.0, size=(4, 9, 8))
    raw_images[rng.random(raw_images.shape) < bad_share] = rng.choice([np.nan, 0.0, 150.0])
    raw_images[rng.random(raw_images.shape) < 0.05] = 150.0

    unusable = get_unusable_pixel_mask(raw_images, 120.0, dilation)

    for cadence_mask, image in zip(unusable, raw_images, strict=True):
        np.testing.assert_array_equal(cadence_mask, _upstream_pixel_mask(image, 120.0, dilation))


def test_get_unusable_pixel_mask_accepts_single_image():
    raw_images = np.full((3, 6, 5), 100.0)
    raw_images[1, 2, 2] = 150.0
    raw_images[2, 0, 0] = np.nan

    unusable = get_unusable_pixel_mask(raw_images, 150.0, 2)

    for cadence_mask, image in zip(unusable, raw_images, strict=True):
        np.testing.assert_array_equal(get_unusable_pixel_mask(image, 150.0, 2), cadence_mask)


def test_get_unusable_pixel_mask_does_not_modify_input():
    raw_images = np.full((2, 5, 5), 100.0)
    raw_images[0, 2, 2] = 150.0
    original = raw_images.copy()

    get_unusable_pixel_mask(raw_images, 150.0)

    np.testing.assert_array_equal(raw_images, original)
