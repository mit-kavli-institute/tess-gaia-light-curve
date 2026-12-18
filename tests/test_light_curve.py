"""Tests for `tglc.light_curve`, including characterization tests pinning pre-refactor behavior.

Golden values were generated against 92df5c1 (pre-refactor) with
`np.array2string(..., floatmode="unique")`. Regenerating them defeats the purpose -- they pin
the behavior the explicit-steps refactor must preserve bit-for-bit. One deliberate exception:
the small-aperture values were regenerated after the high-background cadence mask fix
(issue #19), which changed the set of cadences the photometric normalization uses.
"""

from math import ceil, floor
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest

from tglc.epsf import EPSF
from tglc.light_curve import (
    CutoutWindow,
    decontaminate_cutout,
    evaluate_epsf_model,
    generate_light_curves,
    get_background_model,
    get_background_outlier_mask,
    get_cutout_for_light_curve,
    get_cutout_window,
    get_design_matrix_rows_for_window,
    get_high_background_cadence_mask,
    get_psf_portion,
    get_unusable_pixel_mask_for_window,
    make_field_design_matrix,
    make_target_design_matrix,
)
from tglc.photometry.psf import (
    PSF_FIT_SATURATION_RATE,
    fit_psf_flux,
    get_normalized_psf_photometry,
    get_ring_outlier_mask,
    get_template_total,
    get_unusable_pixel_mask,
)

from .synthetic_data import (
    make_synthetic_cutout_and_epsf,
    make_synthetic_cutout_and_peaked_epsf,
    make_synthetic_epsf,
)


SATURATION_LEVEL = 80_000 * 200
"""Level in electrons at which the PSF fit drops a pixel of the 200 s synthetic cutout."""


def _make_full_design_matrix(cutout, epsf):
    star_positions = cutout.star_positions
    design_matrix, _ = epsf.make_design_matrix(
        cutout.flux.shape[1:],
        star_positions,
        cutout.gaia["tess_flux_ratio"].data,
        cutout.mask.data,
    )
    return design_matrix, star_positions


def _legacy_get_cutout_for_light_curve(
    flux, epsf, full_design_matrix, target_x, target_y, target_flux_ratio, cutout_size=5
):
    """Verbatim copy of the pre-refactor implementation (92df5c1).

    Includes the historical design-matrix row stride based on the image height
    (`flux.shape[1]`), which is only equivalent to the row-major stride for square images.
    """
    points_in_oversampled_psf = epsf.n_psf_parameters
    cutout_left = max(0, round(target_x) - floor(cutout_size / 2))
    cutout_right = min(flux.shape[2], round(target_x) + ceil(cutout_size / 2))
    cutout_bottom = max(0, round(target_y) - floor(cutout_size / 2))
    cutout_top = min(flux.shape[1], round(target_y) + ceil(cutout_size / 2))
    cutout_shape = (cutout_top - cutout_bottom, cutout_right - cutout_left)
    target_x_in_cutout = target_x - cutout_left
    target_y_in_cutout = target_y - cutout_bottom
    cutout_flux = flux[:, cutout_bottom:cutout_top, cutout_left:cutout_right]

    cutout_x, cutout_y = np.meshgrid(
        np.arange(cutout_left, cutout_right), np.arange(cutout_bottom, cutout_top)
    )
    cutout_coordinate_rows_in_design_matrix = (cutout_x + cutout_y * flux.shape[1]).flatten()
    full_design_matrix_for_cutout = full_design_matrix[cutout_coordinate_rows_in_design_matrix]

    target_design_matrix_for_cutout, _ = epsf.make_design_matrix(
        cutout_shape,
        np.array([[target_x_in_cutout, target_y_in_cutout]]),
        np.array([target_flux_ratio]),
    )

    field_design_matrix_for_cutout = full_design_matrix_for_cutout.copy()
    field_design_matrix_for_cutout[:, :points_in_oversampled_psf] -= target_design_matrix_for_cutout
    cutout_field_model = np.dot(field_design_matrix_for_cutout, epsf.array.T).T.reshape(
        flux.shape[0], *cutout_shape
    )
    decontaminated_cutout_flux = cutout_flux - cutout_field_model

    cutout_target_psf = np.dot(target_design_matrix_for_cutout, epsf.psf_parameters.T).T.reshape(
        flux.shape[0], *cutout_shape
    )
    psf_portion_in_cutout = np.nansum(cutout_target_psf, axis=0) / np.nansum(cutout_target_psf)

    return decontaminated_cutout_flux, target_x_in_cutout, target_y_in_cutout, psf_portion_in_cutout


@pytest.mark.parametrize("star_index", [0, 3], ids=["interior_star", "edge_clamped_star"])
def test_get_cutout_for_light_curve_characterization(star_index):
    cutout, epsf = make_synthetic_cutout_and_epsf()
    design_matrix, star_positions = _make_full_design_matrix(cutout, epsf)
    args = (
        cutout.flux,
        epsf,
        design_matrix,
        star_positions[star_index][0],
        star_positions[star_index][1],
        cutout.gaia["tess_flux_ratio"].data[star_index],
    )

    result = get_cutout_for_light_curve(*args)
    legacy_result = _legacy_get_cutout_for_light_curve(*args)

    for new_value, legacy_value in zip(result, legacy_result, strict=True):
        np.testing.assert_array_equal(new_value, legacy_value)
    # psf_portion contract required by get_normalized_aperture_photometry
    psf_portion = result[3]
    assert psf_portion.shape == result[0].shape[1:]
    np.testing.assert_allclose(np.nansum(psf_portion), 1.0)


@pytest.mark.parametrize("star_index", [0, 3], ids=["interior_star", "edge_clamped_star"])
def test_decontaminate_cutout_adds_target_model_and_window(star_index):
    cutout, epsf = make_synthetic_cutout_and_epsf()
    design_matrix, star_positions = _make_full_design_matrix(cutout, epsf)
    x, y = star_positions[star_index]
    flux_ratio = cutout.gaia["tess_flux_ratio"].data[star_index]
    args = (cutout.flux, epsf, design_matrix, x, y, flux_ratio)

    result = decontaminate_cutout(*args)

    for value, legacy_value in zip(result[:4], get_cutout_for_light_curve(*args), strict=True):
        np.testing.assert_array_equal(value, legacy_value)
    assert result.window == get_cutout_window(x, y, cutout.flux.shape[1:])
    assert result.flux.shape[1:] == result.window.shape
    np.testing.assert_array_equal(
        result.target_model,
        evaluate_epsf_model(
            make_target_design_matrix(
                epsf, result.window.shape, result.target_x, result.target_y, flux_ratio
            ),
            epsf.psf_parameters,
            result.window.shape,
        ),
    )
    np.testing.assert_array_equal(result.psf_portion, get_psf_portion(result.target_model))


def test_generate_light_curves_psf_photometry(fake_spacecraft_position):
    """The PSF columns are the documented composition of the `tglc.photometry.psf` steps."""
    cutout, epsf = make_synthetic_cutout_and_peaked_epsf()
    design_matrix, star_positions = _make_full_design_matrix(cutout, epsf)

    light_curves = list(generate_light_curves(cutout, epsf, Path("/nonexistent")))

    assert len(light_curves) == 3
    for star_index, light_curve in enumerate(light_curves):
        x, y = star_positions[star_index]
        flux_ratio = cutout.gaia["tess_flux_ratio"].data[star_index]
        decontaminated = decontaminate_cutout(cutout.flux, epsf, design_matrix, x, y, flux_ratio)
        window = decontaminated.window
        assert window.shape == (5, 5)
        bad_pixels = cutout.mask.mask[window.bottom : window.top, window.left : window.right]
        expected = get_normalized_psf_photometry(
            decontaminated.flux,
            decontaminated.target_model,
            get_template_total(flux_ratio * epsf.footprint_flux(x, y)),
            cutout.quality | get_high_background_cadence_mask(epsf),
            cutout.gaia["tess_mag"][star_index],
            cutout.exposure * u.second,
            pixel_mask=get_ring_outlier_mask(decontaminated.flux)
            | bad_pixels
            | get_unusable_pixel_mask_for_window(cutout.flux, window, SATURATION_LEVEL),
        )
        for column in expected.colnames:
            np.testing.assert_array_equal(light_curve[column], expected[column])
            assert np.isfinite(light_curve[column]).all()
        assert light_curve.meta["psf_local_background"] == expected.meta["psf_local_background"]
    # The first star's window holds one of the cutout's bad pixels
    assert cutout.mask.mask[1:6, 0:5].any()


def test_generate_light_curves_psf_photometry_fits_around_saturated_pixels(
    fake_spacecraft_position,
):
    """A saturated pixel and its neighbours are left out of the fit in that cadence only."""
    cutout, epsf = make_synthetic_cutout_and_peaked_epsf()
    reference, *_ = generate_light_curves(cutout, epsf, Path("/nonexistent"))
    assert (PSF_FIT_SATURATION_RATE * cutout.exposure * u.second).to_value(u.electron) == (
        SATURATION_LEVEL
    )
    # In cadence 2, the pixel at the first star's position (2.5, 3.5) and the one just outside
    # the right edge of its window (columns 0-4, rows 2-6)
    cutout.flux[2, 4, 2] = SATURATION_LEVEL
    cutout.flux[2, 5, 5] = 2 * SATURATION_LEVEL

    first, second, _ = generate_light_curves(cutout, epsf, Path("/nonexistent"))

    psf_columns = ["psf_flux", "psf_flux_error", "psf_magnitude", "psf_magnitude_error"]
    for column in psf_columns:
        assert np.isfinite(first[column]).all()
        assert np.isfinite(second[column]).all()
    # The aperture sums the saturated pixel
    assert first["large_aperture_flux"][2] > 2 * reference["large_aperture_flux"][2]

    # The fit of that cadence is the fit without the five pixels around (2, 4) and the window's
    # pixel next to (5, 5); the garbage they hold doesn't reach it
    design_matrix, star_positions = _make_full_design_matrix(cutout, epsf)
    decontaminated = decontaminate_cutout(cutout.flux, epsf, design_matrix, *star_positions[0], 1.0)
    window = decontaminated.window
    assert (window.left, window.right, window.bottom, window.top) == (0, 5, 2, 7)
    dropped = np.zeros((5, 5), dtype=bool)
    dropped[2, 1:4] = dropped[1:4, 2] = True  # window rows are cutout rows minus 2
    dropped[3, 4] = True
    per_cadence_mask = get_unusable_pixel_mask_for_window(cutout.flux, window, SATURATION_LEVEL)
    np.testing.assert_array_equal(per_cadence_mask[2], dropped)
    assert not per_cadence_mask[[0, 1, 3, 4]].any()
    static_mask = get_ring_outlier_mask(decontaminated.flux) | cutout.mask.mask[2:7, 0:5]
    template_total = get_template_total(epsf.footprint_flux(*star_positions[0]))
    templates = decontaminated.target_model / template_total
    local_background = first.meta["psf_local_background"].to_value(u.electron)
    unnormalized_flux = first["psf_flux"].to_value(u.electron) + local_background
    expected_flux, expected_error = fit_psf_flux(
        decontaminated.flux, templates, static_mask | dropped
    )
    np.testing.assert_allclose(unnormalized_flux[2], expected_flux[2], rtol=1e-12)
    np.testing.assert_allclose(first["psf_flux_error"][2].value, expected_error[2], rtol=1e-12)
    unmasked_flux, _ = fit_psf_flux(decontaminated.flux, templates, static_mask)
    np.testing.assert_allclose(unnormalized_flux[[0, 1, 3, 4]], unmasked_flux[[0, 1, 3, 4]])
    assert not np.isclose(unmasked_flux[2], expected_flux[2], rtol=0.5)


@pytest.mark.parametrize(
    "window",
    [CutoutWindow(3, 8, 4, 9), CutoutWindow(0, 5, 0, 5), CutoutWindow(7, 12, 5, 10)],
    ids=["interior", "bottom_left_corner", "right_edge"],
)
def test_get_unusable_pixel_mask_for_window_is_cropped_full_image_mask(window):
    rng = np.random.default_rng(11)
    flux = rng.uniform(1.0, 100.0, size=(6, 10, 12))
    flux[rng.random(flux.shape) < 0.05] = 150.0
    flux[rng.random(flux.shape) < 0.02] = np.nan

    mask = get_unusable_pixel_mask_for_window(flux, window, 120.0)

    full_image_mask = get_unusable_pixel_mask(flux, 120.0)
    np.testing.assert_array_equal(
        mask, full_image_mask[:, window.bottom : window.top, window.left : window.right]
    )
    assert mask.any() and not mask.all()
    # Without the margin, saturated pixels next to the window would be missed
    assert not np.array_equal(
        mask,
        get_unusable_pixel_mask(
            flux[:, window.bottom : window.top, window.left : window.right], 120.0
        ),
    )


def test_generate_light_curves_psf_photometry_is_nan_for_failed_epsf_cadences(
    fake_spacecraft_position,
):
    cutout, epsf = make_synthetic_cutout_and_peaked_epsf()
    epsf.array[1] = np.nan

    light_curve = next(generate_light_curves(cutout, epsf, Path("/nonexistent")))

    for column in ["psf_flux", "psf_flux_error", "psf_magnitude", "psf_magnitude_error"]:
        np.testing.assert_array_equal(
            np.isnan(light_curve[column]), [False, True, False, False, False]
        )


def test_generate_light_curves_psf_photometry_is_nan_for_planar_psf(fake_spacecraft_position):
    """A PSF that is a plane in the cutout can't be told from the fit's background plane."""
    cutout, epsf = make_synthetic_cutout_and_epsf()  # the PSF is a linear ramp

    light_curve = next(generate_light_curves(cutout, epsf, Path("/nonexistent")))

    for column in ["psf_flux", "psf_flux_error", "psf_magnitude", "psf_magnitude_error"]:
        assert np.isnan(light_curve[column]).all()
    assert np.isnan(light_curve.meta["psf_local_background"])
    assert np.isfinite(light_curve["primary_aperture_magnitude"]).all()


def test_generate_light_curves_characterization(fake_spacecraft_position):
    cutout, epsf = make_synthetic_cutout_and_epsf()

    light_curves = list(generate_light_curves(cutout, epsf, Path("/nonexistent")))

    # Star 4 at x=10.5 rounds to 10, outside the size - 2.5 = 9.5 bound
    assert [light_curve.meta["tic_id"] for light_curve in light_curves] == [500001, 500002, 500003]

    light_curve = light_curves[0]
    np.testing.assert_array_equal(light_curve["time"].value, cutout.time)
    np.testing.assert_array_equal(light_curve["cadence"], cutout.cadence)
    np.testing.assert_array_equal(light_curve["quality_flag"], [0, 0, 0, 0, 0])
    np.testing.assert_array_equal(
        light_curve["background_flux"],
        [
            -1.6148926257507605,
            -3.2431652242556024,
            -4.871437822760444,
            -6.499710421265286,
            -8.127983019770129,
        ],
    )
    np.testing.assert_array_equal(
        light_curve["primary_aperture_flux"].value,
        [
            1130853.4208847038,
            1130856.8277028569,
            1130898.8318949724,
            1130904.391262869,
            1130901.4221197183,
        ],
    )
    np.testing.assert_array_equal(
        light_curve["primary_aperture_magnitude"],
        [9.950043598389602, 9.950040327496865, 9.95, 9.949994662659474, 9.949997513219143],
    )
    np.testing.assert_array_equal(
        light_curve["primary_aperture_centroid_x"].value,
        [
            45.51360489522273,
            45.4803138107138,
            45.48642484931261,
            45.490718298902465,
            45.49650680393563,
        ],
    )
    np.testing.assert_array_equal(
        light_curve["primary_aperture_centroid_y"].value,
        [
            4.505145996637938,
            4.478288482170659,
            4.511170455683255,
            4.500872892719402,
            4.495941784997689,
        ],
    )
    # Small-aperture golden values regenerated after the issue #19 mask fix: the corrected
    # mask flags no cadences here, so the normalization median is taken over all five.
    np.testing.assert_array_equal(
        light_curve["small_aperture_magnitude"],
        [9.950024273670133, 9.950070957038596, 9.949959578033074, 9.94999189914662, 9.95],
    )
    np.testing.assert_array_equal(
        light_curve["large_aperture_magnitude"],
        [9.950031176713066, 9.950022034783288, 9.95, 9.949989191407335, 9.949978838176177],
    )
    assert light_curve.meta["primary_aperture_local_background"] == -1129937.174836132 * u.electron
    assert light_curve.meta["small_aperture_local_background"] == -125549.56932326572 * u.electron
    assert light_curve.meta["large_aperture_local_background"] == -3138756.963741101 * u.electron


def test_generate_light_curves_tic_ids_filter(fake_spacecraft_position):
    cutout, epsf = make_synthetic_cutout_and_epsf()

    light_curves = list(generate_light_curves(cutout, epsf, Path("/nonexistent"), tic_ids=[500002]))

    assert len(light_curves) == 1
    assert light_curves[0].meta["tic_id"] == 500002


def test_generate_light_curves_max_magnitude_filter(fake_spacecraft_position):
    cutout, epsf = make_synthetic_cutout_and_epsf()

    # Synthetic Gaia magnitudes are 9.95, 11.45, 12.25, 12.95; star 4 is outside the pixel bounds
    light_curves = list(
        generate_light_curves(cutout, epsf, Path("/nonexistent"), max_magnitude=12.25)
    )

    assert [light_curve.meta["tic_id"] for light_curve in light_curves] == [500001, 500002]


def test_generate_light_curves_tic_ids_add_to_max_magnitude_selection(fake_spacecraft_position):
    cutout, epsf = make_synthetic_cutout_and_epsf()

    # TIC 500003 (12.25 mag) is fainter than the limit, but is requested explicitly
    light_curves = list(
        generate_light_curves(
            cutout, epsf, Path("/nonexistent"), tic_ids=[500003], max_magnitude=12.0
        )
    )

    assert [light_curve.meta["tic_id"] for light_curve in light_curves] == [
        500001,
        500002,
        500003,
    ]


def test_generate_light_curves_ignores_tic_ids_absent_from_cutout(fake_spacecraft_position):
    cutout, epsf = make_synthetic_cutout_and_epsf()

    light_curves = list(
        generate_light_curves(cutout, epsf, Path("/nonexistent"), tic_ids=[500002, 999999])
    )

    assert [light_curve.meta["tic_id"] for light_curve in light_curves] == [500002]


def test_generate_light_curves_max_magnitude_filter_excludes_all_targets(fake_spacecraft_position):
    cutout, epsf = make_synthetic_cutout_and_epsf()

    light_curves = list(
        generate_light_curves(cutout, epsf, Path("/nonexistent"), max_magnitude=5.0)
    )

    assert light_curves == []


def test_generate_light_curves_rejects_mismatched_epsf():
    cutout, _ = make_synthetic_cutout_and_epsf()
    mismatched_epsf = EPSF(
        make_synthetic_epsf(n_cadences=5),
        psf_size=11,
        oversample=2,
        orbit=186,
        sector=89,
        camera=1,
        ccd=1,
        cutout_x=0,
        cutout_y=0,
    )

    with pytest.raises(ValueError, match="does not match"):
        next(generate_light_curves(cutout, mismatched_epsf, Path("/nonexistent")))


# ---------------------------------------------------------------------
# Cutout step-function unit tests
# ---------------------------------------------------------------------


def test_get_cutout_window_interior():
    window = get_cutout_window(5.5, 6.5, (12, 12))

    # Banker's rounding: round(5.5) == 6, round(6.5) == 6
    assert window == CutoutWindow(left=4, right=9, bottom=4, top=9)
    assert window.shape == (5, 5)


def test_get_cutout_window_edge_clamped():
    window = get_cutout_window(10.5, 9.5, (12, 12))

    # round(10.5) == 10: right edge clamps to the image width
    assert window == CutoutWindow(left=8, right=12, bottom=8, top=12)
    assert window.shape == (4, 4)

    low_window = get_cutout_window(0.5, 0.5, (12, 12))
    # round(0.5) == 0: left/bottom clamp to 0
    assert low_window == CutoutWindow(left=0, right=3, bottom=0, top=3)


def test_get_design_matrix_rows_for_window():
    window = CutoutWindow(left=1, right=3, bottom=2, top=4)

    rows = get_design_matrix_rows_for_window(window, 12)

    np.testing.assert_array_equal(rows, [25, 26, 37, 38])


def test_get_design_matrix_rows_for_window_matches_legacy_height_stride_formula():
    """On square images, the correct width stride equals the historical height-based formula."""
    image_shape = (12, 12)
    window = CutoutWindow(left=4, right=9, bottom=4, top=9)
    cutout_x, cutout_y = np.meshgrid(
        np.arange(window.left, window.right), np.arange(window.bottom, window.top)
    )
    legacy_rows = (cutout_x + cutout_y * image_shape[0]).flatten()  # height used as stride

    np.testing.assert_array_equal(
        get_design_matrix_rows_for_window(window, image_shape[1]), legacy_rows
    )


def test_make_target_design_matrix_matches_direct_call():
    _, epsf = make_synthetic_cutout_and_epsf()

    target_design_matrix = make_target_design_matrix(epsf, (5, 5), 2.5, 2.5, 1.0)

    direct, _ = epsf.make_design_matrix((5, 5), np.array([[2.5, 2.5]]), np.array([1.0]))
    np.testing.assert_array_equal(target_design_matrix, direct)
    assert target_design_matrix.shape == (25, epsf.n_psf_parameters)


def test_make_field_design_matrix_subtracts_psf_columns_only():
    full = np.arange(12.0).reshape(3, 4)  # 2 PSF columns + 2 background columns
    target = np.ones((3, 2))

    field = make_field_design_matrix(full, target)

    np.testing.assert_array_equal(field[:, :2], full[:, :2] - 1.0)
    np.testing.assert_array_equal(field[:, 2:], full[:, 2:])  # background columns untouched
    np.testing.assert_array_equal(full, np.arange(12.0).reshape(3, 4))  # input not mutated


def test_evaluate_epsf_model():
    design_matrix = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
    parameters = np.array([[1.0, 2.0], [3.0, 4.0]])  # 2 cadences

    model = evaluate_epsf_model(design_matrix, parameters, (2, 2))

    np.testing.assert_array_equal(
        model,
        np.dot(design_matrix, parameters.T).T.reshape(2, 2, 2),
    )
    assert model.shape == (2, 2, 2)


def test_get_psf_portion_collapses_time_and_normalizes():
    model = np.zeros((2, 2, 2))
    model[0] = [[1.0, 1.0], [1.0, 1.0]]
    model[1] = [[3.0, 1.0], [np.nan, 1.0]]

    portion = get_psf_portion(model)

    assert portion.shape == (2, 2)
    np.testing.assert_allclose(np.nansum(portion), 1.0)
    np.testing.assert_array_equal(portion, [[4 / 9, 2 / 9], [1 / 9, 2 / 9]])


# ---------------------------------------------------------------------
# Background step-function unit tests
# ---------------------------------------------------------------------


def test_get_high_background_cadence_mask_uses_flat_column():
    """The mask is driven by the flat background column, not y_strap (issue #19)."""
    _, epsf = make_synthetic_cutout_and_epsf()
    epsf.array[:, :] = 1.0
    # y_strap (column -6) outlier on cadence 1; flat (column -1) outlier on cadence 3
    epsf.array[:, -6] = [1.05, 100.0, 1.0, 1.0, 1.1]
    epsf.array[:, -1] = [1.0, 1.1, 0.9, 100.0, 1.0]

    mask = get_high_background_cadence_mask(epsf)

    np.testing.assert_array_equal(mask, [False, False, False, True, False])


def test_get_high_background_cadence_mask_three_sigma_threshold():
    """Ordinary background scatter stays unflagged at the 3-sigma threshold (issue #19).

    A linear ramp has deviations of up to 2x the MAD-standard-deviation from its median; the
    mistranscribed 1-sigma threshold flagged its first and last cadences.
    """
    _, epsf = make_synthetic_cutout_and_epsf()
    epsf.array[:, -1] = [0.0, 1.0, 2.0, 3.0, 4.0]

    mask = get_high_background_cadence_mask(epsf)

    np.testing.assert_array_equal(mask, [False, False, False, False, False])


def test_get_high_background_cadence_mask_constant_background():
    """A constant background yields a zero MAD; the >= comparison must not flag everything."""
    _, epsf = make_synthetic_cutout_and_epsf()
    epsf.array[:, -1] = 1.0

    mask = get_high_background_cadence_mask(epsf)

    np.testing.assert_array_equal(mask, [False, False, False, False, False])


def test_get_high_background_cadence_mask_constant_background_with_outlier():
    """With a zero MAD, only cadences actually deviating from the median are flagged."""
    _, epsf = make_synthetic_cutout_and_epsf()
    epsf.array[:, -1] = [1.0, 1.0, 1.0, 100.0, 1.0]

    mask = get_high_background_cadence_mask(epsf)

    np.testing.assert_array_equal(mask, [False, False, False, True, False])


def test_get_background_model_matches_legacy_expression():
    cutout, epsf = make_synthetic_cutout_and_epsf()
    design_matrix, _ = _make_full_design_matrix(cutout, epsf)

    model = get_background_model(epsf, design_matrix, cutout.flux.shape[1:])

    legacy = np.dot(design_matrix[:, -epsf.n_background :], epsf.background_parameters.T).T.reshape(
        cutout.flux.shape
    )
    np.testing.assert_array_equal(model, legacy)


def test_get_background_outlier_mask():
    background = np.array([10.0, 10.1, 9.9, 500.0, 10.0])

    np.testing.assert_array_equal(
        get_background_outlier_mask(background), [False, False, False, True, False]
    )


def test_get_background_outlier_mask_nan_disables_all_flags():
    """Quirk pin for issue #20: one NaN cadence makes mad_std NaN and every flag False."""
    background = np.array([10.0, 10.1, 9.9, 500.0, np.nan])

    np.testing.assert_array_equal(get_background_outlier_mask(background), [False] * 5)
