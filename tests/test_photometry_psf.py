"""Tests for `tglc.photometry.psf`: the per-cadence PSF flux fit and its normalization."""

import astropy.units as u
from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from tglc.photometry.aperture import get_expected_total_flux
from tglc.photometry.psf import (
    fit_psf_flux,
    get_background_plane_basis,
    get_normalized_psf_photometry,
    get_ring_outlier_mask,
    get_saturated_cadence_mask,
    get_template_total,
)
from tglc.utils.constants import convert_tess_flux_to_tess_magnitude


SHAPE = (5, 5)


def _gaussian_templates(
    centers: np.ndarray, amplitudes: np.ndarray, shape=SHAPE, width=0.9
) -> np.ndarray:
    """`(t, height, width)` Gaussian star images, one center and amplitude per cadence."""
    y, x = np.mgrid[: shape[0], : shape[1]].astype(float)
    return np.array(
        [
            amplitude * np.exp(-0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / width**2)
            for (cx, cy), amplitude in zip(centers, amplitudes, strict=True)
        ]
    )


def _planes(coefficients: np.ndarray, shape=SHAPE) -> np.ndarray:
    """`(t, height, width)` background planes from per-cadence (x slope, y slope, constant)."""
    return (coefficients @ get_background_plane_basis(shape).T).reshape(-1, *shape)


@st.composite
def _fit_problems(draw, max_masked: int = 12):
    """Templates, fluxes, planes and a pixel mask for a few cadences of a 5x5 cutout."""
    n_cadences = draw(st.integers(1, 4))
    finite = {"allow_nan": False, "allow_infinity": False}
    centers = np.array(
        draw(
            st.lists(
                st.tuples(st.floats(1.2, 2.8, **finite), st.floats(1.2, 2.8, **finite)),
                min_size=n_cadences,
                max_size=n_cadences,
            )
        )
    )

    def per_cadence(low, high, width=1):
        values = draw(
            st.lists(
                st.floats(low, high, **finite),
                min_size=n_cadences * width,
                max_size=n_cadences * width,
            )
        )
        return np.array(values).reshape(n_cadences, width)

    templates = _gaussian_templates(centers, per_cadence(0.5, 2.0)[:, 0])
    flux = per_cadence(-1e4, 1e6)[:, 0]
    planes = _planes(per_cadence(-100.0, 100.0, width=3))
    masked = draw(st.lists(st.integers(0, 24), max_size=max_masked, unique=True))
    pixel_mask = np.zeros(25, dtype=bool)
    pixel_mask[masked] = True
    return templates, flux, planes, pixel_mask.reshape(SHAPE)


def _oracle_fit(images, templates, pixel_mask):
    """Four-parameter least-squares fit of each cadence with `np.linalg.lstsq`."""
    used = ~pixel_mask.ravel()
    plane = get_background_plane_basis(images.shape[1:])[used]
    flux, flux_error = [], []
    for image, template in zip(images, templates, strict=True):
        design = np.column_stack((template.ravel()[used], plane))
        solution, *_ = np.linalg.lstsq(design, image.ravel()[used], rcond=None)
        residual = image.ravel()[used] - design @ solution
        variance = residual @ residual / (used.sum() - 4)
        flux.append(solution[0])
        flux_error.append(np.sqrt(variance * np.linalg.inv(design.T @ design)[0, 0]))
    return np.array(flux), np.array(flux_error)


#######################################################################
#### fit_psf_flux #####################################################
#######################################################################


@settings(deadline=None)
@given(_fit_problems())
def test_fit_psf_flux_recovers_flux_under_any_background_plane(problem):
    templates, flux, planes, pixel_mask = problem
    images = flux[:, None, None] * templates + planes

    fitted_flux, fitted_error = fit_psf_flux(images, templates, pixel_mask)

    np.testing.assert_allclose(fitted_flux, flux, rtol=1e-7, atol=1e-5)
    # The model is exact, so the residuals and with them the formal error are rounding error.
    assert np.all(fitted_error < 1e-6 * (1 + np.abs(flux)))


@settings(deadline=None)
@given(_fit_problems(), st.integers(0, 2**32 - 1))
def test_fit_psf_flux_matches_least_squares_oracle(problem, seed):
    templates, flux, planes, pixel_mask = problem
    noise = np.random.default_rng(seed).normal(0, 50.0, size=templates.shape)
    images = flux[:, None, None] * templates + planes + noise

    fitted_flux, fitted_error = fit_psf_flux(images, templates, pixel_mask)
    oracle_flux, oracle_error = _oracle_fit(images, templates, pixel_mask)

    np.testing.assert_allclose(fitted_flux, oracle_flux, rtol=1e-7, atol=1e-6)
    np.testing.assert_allclose(fitted_error, oracle_error, rtol=1e-6)


@settings(deadline=None)
@given(_fit_problems(), st.floats(0.1, 10.0))
def test_fit_psf_flux_is_inverse_to_template_scale(problem, scale):
    templates, flux, planes, pixel_mask = problem
    images = flux[:, None, None] * templates + planes + np.sin(np.arange(25)).reshape(SHAPE)

    fitted_flux, fitted_error = fit_psf_flux(images, templates, pixel_mask)
    scaled_flux, scaled_error = fit_psf_flux(images, scale * templates, pixel_mask)

    np.testing.assert_allclose(scaled_flux * scale, fitted_flux, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(scaled_error * scale, fitted_error, rtol=1e-7)


def test_fit_psf_flux_without_mask_uses_all_pixels():
    templates = _gaussian_templates(np.array([[2.1, 1.9]]), np.array([1.0]))
    images = 3.0 * templates + np.cos(np.arange(25)).reshape(1, *SHAPE)

    np.testing.assert_array_equal(
        fit_psf_flux(images, templates), fit_psf_flux(images, templates, np.zeros(SHAPE, bool))
    )


def test_fit_psf_flux_divides_out_template_total_variations():
    """A star whose image scales with the template's sum has a constant fitted flux.

    This is the frame of the PSF flux: with the templates normalized by one number (the median of
    their sums) rather than cadence by cadence, the fit returns `F * median(S) / S(t)` for a star
    delivering `F`.
    """
    response = np.array([0.7, 0.8, 0.9, 1.0, 0.75])
    centers = np.full((len(response), 2), [2.2, 1.9])
    shape = _gaussian_templates(centers, np.ones(len(response)))
    shape /= shape.sum(axis=(1, 2), keepdims=True)
    templates = response[:, None, None] * shape  # sums to the response
    template_total = get_template_total(templates.sum(axis=(1, 2)))
    catalog_flux = 5e4

    following, _ = fit_psf_flux(catalog_flux * templates, templates / template_total)
    np.testing.assert_allclose(following, catalog_flux * np.median(response), rtol=1e-12)

    steady, _ = fit_psf_flux(
        np.broadcast_to(catalog_flux * shape[0], templates.shape), templates / template_total
    )
    np.testing.assert_allclose(steady, catalog_flux * np.median(response) / response, rtol=1e-12)


def test_fit_psf_flux_non_finite_pixel_only_affects_its_cadence():
    templates = _gaussian_templates(np.full((3, 2), 2.0), np.ones(3))
    images = 10.0 * templates
    images[1, 2, 2] = np.nan

    flux, flux_error = fit_psf_flux(images, templates)

    assert np.isnan(flux[1]) and np.isnan(flux_error[1])
    np.testing.assert_allclose(flux[[0, 2]], 10.0)
    assert np.isfinite(flux_error[[0, 2]]).all()


def test_fit_psf_flux_masked_non_finite_pixel_is_ignored():
    templates = _gaussian_templates(np.full((2, 2), 2.0), np.ones(2))
    images = 10.0 * templates
    images[:, 0, 4] = np.nan
    pixel_mask = np.zeros(SHAPE, dtype=bool)
    pixel_mask[0, 4] = True

    flux, _ = fit_psf_flux(images, templates, pixel_mask)

    np.testing.assert_allclose(flux, 10.0)


def test_fit_psf_flux_nan_template_cadence_is_nan():
    templates = _gaussian_templates(np.full((2, 2), 2.0), np.ones(2))
    images = 10.0 * templates
    templates[0] = np.nan  # a failed ePSF fit

    flux, flux_error = fit_psf_flux(images, templates)

    assert np.isnan(flux[0]) and np.isnan(flux_error[0])
    np.testing.assert_allclose(flux[1], 10.0)


@pytest.mark.parametrize("n_used", [0, 3, 4])
def test_fit_psf_flux_needs_more_pixels_than_parameters(n_used):
    templates = _gaussian_templates(np.full((2, 2), 2.0), np.ones(2))
    pixel_mask = np.ones(25, dtype=bool)
    pixel_mask[:n_used] = False

    flux, flux_error = fit_psf_flux(10.0 * templates, templates, pixel_mask.reshape(SHAPE))

    assert np.isnan(flux).all() and np.isnan(flux_error).all()


@pytest.mark.parametrize("coefficients", [(0.0, 0.0, 2.0), (1.5, -0.5, 3.0), (0.0, 0.0, 0.0)])
def test_fit_psf_flux_template_inside_the_plane_is_unconstrained(coefficients):
    templates = _planes(np.array([coefficients]))
    images = _gaussian_templates(np.array([[2.0, 2.0]]), np.array([100.0]))

    flux, flux_error = fit_psf_flux(images, templates)

    assert np.isnan(flux).all() and np.isnan(flux_error).all()


def test_fit_psf_flux_accepts_float32_images():
    templates = _gaussian_templates(np.full((2, 2), 2.0), np.ones(2))
    images = (1234.5 * templates + 7.0).astype(np.float32)

    flux, _ = fit_psf_flux(images, templates)

    assert flux.dtype == np.float64
    np.testing.assert_allclose(flux, 1234.5, rtol=1e-6)


#######################################################################
#### Masks and the template total #####################################
#######################################################################


def test_get_background_plane_basis_is_centered_and_row_major():
    basis = get_background_plane_basis((2, 3))

    np.testing.assert_array_equal(basis[:, 0], [-1, 0, 1, -1, 0, 1])
    np.testing.assert_array_equal(basis[:, 1], [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5])
    np.testing.assert_array_equal(basis[:, 2], 1)


def test_get_ring_outlier_mask_flags_only_deviant_ring_pixels():
    images = np.zeros((3, 5, 5))
    images[:, 2, 2] = 1e6  # the target itself is not on the ring
    images[:, 0, 1] = 50.0
    images[:, 4, 4] = -50.0
    images[:, 3, 0] = [0.0, 1.0, 2.0]  # median 1: well inside the ring's scatter

    expected = np.zeros((5, 5), dtype=bool)
    expected[0, 1] = expected[4, 4] = True
    np.testing.assert_array_equal(get_ring_outlier_mask(images), expected)


def test_get_ring_outlier_mask_matches_upstream_one_sigma_rule():
    rng = np.random.default_rng(5)
    images = rng.normal(0.0, 1.0, size=(7, 5, 5))
    median_image = np.median(images, axis=0).flatten()
    ring_pixels = np.array([0, 1, 2, 3, 4, 5, 9, 10, 14, 15, 19, 20, 21, 22, 23, 24])
    ring_flux = median_image[ring_pixels]
    expected = np.zeros(25, dtype=bool)
    expected[ring_pixels] = np.abs(ring_flux - np.median(ring_flux)) > np.std(ring_flux)

    np.testing.assert_array_equal(get_ring_outlier_mask(images).flatten(), expected)
    assert expected.any()


def test_get_ring_outlier_mask_flat_ring_flags_nothing():
    assert not get_ring_outlier_mask(np.full((2, 5, 5), 3.0)).any()


def test_get_ring_outlier_mask_ignores_nan():
    images = np.zeros((3, 5, 5))
    images[1] = np.nan  # a failed cadence
    images[:, 0, 0] = np.nan  # a pixel with no data at all
    images[:, 0, 3] = 9.0

    expected = np.zeros((5, 5), dtype=bool)
    expected[0, 3] = True
    np.testing.assert_array_equal(get_ring_outlier_mask(images), expected)
    assert not get_ring_outlier_mask(np.full((2, 5, 5), np.nan)).any()


def test_get_template_total_is_median_of_finite_sums():
    assert get_template_total(np.array([3.0, np.nan, 1.0, 2.0])) == 2.0
    assert np.isnan(get_template_total(np.array([np.nan, np.nan])))
    assert np.isnan(get_template_total(np.array([])))


def test_get_saturated_cadence_mask_is_per_pixel():
    # 200,000 e- per 2 s integration is 2e7 e- in a 200 s exposure
    raw_images = np.full((4, 5, 5), 1e6)
    raw_images[1, 0, 4] = 2.1e7
    raw_images[2, 2, 2] = 2.0e7  # at the level, not above it
    raw_images[3, 1, 1] = np.nan

    np.testing.assert_array_equal(
        get_saturated_cadence_mask(raw_images, 200.0), [False, True, False, False]
    )


#######################################################################
#### get_normalized_psf_photometry ####################################
#######################################################################


TMAG = 11.0
EXPOSURE_TIME = 200 * u.second


def _photometry_inputs(relative_flux: np.ndarray, measured_flux: float = 3e5):
    """Cutouts of a star with the given relative fluxes, on a tilted background."""
    n_cadences = len(relative_flux)
    templates = _gaussian_templates(np.full((n_cadences, 2), [2.2, 1.8]), np.ones(n_cadences))
    template_total = get_template_total(templates.sum(axis=(1, 2)))
    images = (measured_flux * relative_flux)[:, None, None] * templates / template_total
    images = images + _planes(np.tile([3.0, -2.0, 40.0], (n_cadences, 1)))
    return images, templates, template_total


def test_get_normalized_psf_photometry_pins_median_to_catalog_flux():
    relative_flux = np.array([1.0, 0.99, 1.01, 1.0, 0.98])
    measured_flux = 3e5
    images, templates, template_total = _photometry_inputs(relative_flux, measured_flux)
    expected_flux = get_expected_total_flux(TMAG, 200.0)

    table = get_normalized_psf_photometry(
        images, templates, template_total, np.zeros(5, dtype=int), TMAG, EXPOSURE_TIME
    )

    assert table.colnames == ["psf_flux", "psf_flux_error", "psf_magnitude", "psf_magnitude_error"]
    local_background = table.meta["psf_local_background"]
    np.testing.assert_allclose(local_background.to_value(u.electron), measured_flux - expected_flux)
    flux = table["psf_flux"].to_value(u.electron)
    # Additive normalization: the variations keep their size in electrons
    np.testing.assert_allclose(flux, expected_flux + measured_flux * (relative_flux - 1))
    np.testing.assert_allclose(np.median(table["psf_magnitude"]), TMAG)
    np.testing.assert_allclose(
        table["psf_magnitude"], convert_tess_flux_to_tess_magnitude(table["psf_flux"] / 200 / u.s)
    )


def test_get_normalized_psf_photometry_magnitude_error_follows_flux_error():
    relative_flux = np.ones(6)
    images, templates, template_total = _photometry_inputs(relative_flux)
    images = images + np.random.default_rng(3).normal(0, 30.0, size=images.shape)

    table = get_normalized_psf_photometry(
        images, templates, template_total, np.zeros(6, dtype=int), TMAG, EXPOSURE_TIME
    )

    flux = table["psf_flux"].to_value(u.electron)
    flux_error = table["psf_flux_error"].to_value(u.electron)
    assert np.all(flux_error > 0)
    _, unnormalized_error = fit_psf_flux(images, templates / template_total)
    np.testing.assert_array_equal(flux_error, unnormalized_error)
    np.testing.assert_allclose(
        table["psf_magnitude_error"], 2.5 / np.log(10) * flux_error / flux, rtol=1e-12
    )
    # The error bars describe the scatter of a constant star (loosely: 6 cadences, 21 dof each)
    assert 0.3 < np.std(flux) / np.median(flux_error) < 3


def test_get_normalized_psf_photometry_normalizes_with_good_cadences_only():
    relative_flux = np.array([1.0, 1.0, 5.0, 5.0, 5.0])
    measured_flux = 3e5
    images, templates, template_total = _photometry_inputs(relative_flux, measured_flux)

    table = get_normalized_psf_photometry(
        images, templates, template_total, np.array([0, 0, 1, 4, 2]), TMAG, EXPOSURE_TIME
    )

    np.testing.assert_allclose(table["psf_magnitude"][:2], TMAG)
    assert np.all(table["psf_magnitude"][2:] < TMAG)


def test_get_normalized_psf_photometry_saturated_cadences_are_nan():
    images, templates, template_total = _photometry_inputs(np.array([1.0, 3.0, 1.0, 1.0]))
    saturated = np.array([False, True, False, False])

    table = get_normalized_psf_photometry(
        images,
        templates,
        template_total,
        np.zeros(4, dtype=int),
        TMAG,
        EXPOSURE_TIME,
        saturated_cadences=saturated,
    )

    for column in table.colnames:
        assert np.isnan(table[column][1]), column
        assert np.isfinite(table[column][[0, 2, 3]]).all(), column


def test_get_normalized_psf_photometry_clips_non_positive_flux():
    # Far below the median: the additive normalization takes this cadence below zero.
    images, templates, template_total = _photometry_inputs(np.array([1.0, 1.0, 0.1]))

    table = get_normalized_psf_photometry(
        images, templates, template_total, np.zeros(3, dtype=int), 16.0, EXPOSURE_TIME
    )

    for column in table.colnames:
        assert np.isnan(table[column][2]), column
        assert np.isfinite(table[column][:2]).all(), column


@pytest.mark.parametrize("template_total", [np.nan, 0.0, -3.0])
def test_get_normalized_psf_photometry_without_template_total_is_all_nan(template_total):
    images, templates, _ = _photometry_inputs(np.ones(3))

    table = get_normalized_psf_photometry(
        images, templates, template_total, np.zeros(3, dtype=int), TMAG, EXPOSURE_TIME
    )

    for column in table.colnames:
        assert np.isnan(table[column]).all(), column
    assert np.isnan(table.meta["psf_local_background"])
    assert table.meta["psf_local_background"].unit == u.electron


def test_get_normalized_psf_photometry_without_good_cadences_is_not_normalized():
    images, templates, template_total = _photometry_inputs(np.ones(3), measured_flux=3e5)

    table = get_normalized_psf_photometry(
        images, templates, template_total, np.ones(3, dtype=int), TMAG, EXPOSURE_TIME
    )

    assert np.isnan(table.meta["psf_local_background"])
    np.testing.assert_allclose(table["psf_flux"].to_value(u.electron), 3e5)


def test_get_normalized_psf_photometry_applies_pixel_mask_and_prefix():
    images, templates, template_total = _photometry_inputs(np.ones(3))
    images[:, 1, 3] += 1e5  # an unmodeled contaminant
    pixel_mask = np.zeros(SHAPE, dtype=bool)
    pixel_mask[1, 3] = True
    args = (np.zeros(3, dtype=int), TMAG, EXPOSURE_TIME)

    masked = get_normalized_psf_photometry(
        images, templates, template_total, *args, pixel_mask=pixel_mask, column_name_prefix="fit_"
    )
    unmasked = get_normalized_psf_photometry(images, templates, template_total, *args)

    assert masked.colnames == ["fit_flux", "fit_flux_error", "fit_magnitude", "fit_magnitude_error"]
    assert list(masked.meta) == ["fit_local_background"]
    assert np.all(masked["fit_flux_error"] < 1e-3 * unmasked["psf_flux_error"])
