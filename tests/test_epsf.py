import functools
import warnings

from hypothesis import given, strategies as st
import numpy as np
import pytest

from tglc.epsf import (
    EPSF,
    EPSF_BACKGROUND_COLUMNS,
    EPSF_FIT_RANK_TOLERANCE,
    fit_epsf,
    fit_epsf_for_source,
    get_default_epsf_flux_mask,
    get_xy_coordinates_centered_at_zero,
    make_tglc_design_matrix,
    solve_least_squares,
)
from tglc.utils._optional_deps import HAS_CUPY

from .synthetic_data import make_synthetic_cutout, make_synthetic_epsf


@pytest.mark.parametrize("shape", [(11, 11), (150, 150), (20, 10), (10, 20)])
def test_get_xy_coordinates_centered_at_zero(shape: tuple[int, int]):
    # get_xy_coordinates_centered_at_zero basically reimplements np.meshgrid for compatibility with
    # numba, so we test that it matches np.meshgrid for a few different shapes.
    meshgrid_x, meshgrid_y = np.meshgrid(
        np.arange(shape[1]) - (shape[1] - 1) / 2, np.arange(shape[0]) - (shape[0] - 1) / 2
    )

    test_x, test_y = get_xy_coordinates_centered_at_zero(shape)

    np.testing.assert_array_equal(test_x, meshgrid_x)
    np.testing.assert_array_equal(test_y, meshgrid_y)


def test_make_tglc_design_matrix():
    # Actual expected values
    image_shape = (150, 150)
    psf_shape_pixels = (11, 11)
    oversample_factor = 2
    star_positions = np.array([[10, 10]])
    star_flux_ratios = np.array([1])

    design_matrix, regularization_extension_size = make_tglc_design_matrix(
        image_shape, psf_shape_pixels, oversample_factor, star_positions, star_flux_ratios
    )

    assert design_matrix.shape == (150 * 150, 23 * 23)
    assert regularization_extension_size == 0
    np.testing.assert_equal(design_matrix[:, -6:], 0)


def test_make_tglc_design_matrix_with_background():
    # Actual expected values
    image_shape = (150, 150)
    psf_shape_pixels = (11, 11)
    oversample_factor = 2
    star_positions = np.array([[10, 10]])
    star_flux_ratios = np.array([1])
    background_strap_mask = np.zeros(image_shape)

    design_matrix, regularization_extension_size = make_tglc_design_matrix(
        image_shape,
        psf_shape_pixels,
        oversample_factor,
        star_positions,
        star_flux_ratios,
        background_strap_mask,
    )

    assert design_matrix.shape == (150 * 150, 23 * 23 + 6)
    assert regularization_extension_size == 0


def test_make_tglc_design_matrix_with_edge_compression():
    # Actual expected values
    image_shape = (150, 150)
    psf_shape_pixels = (11, 11)
    oversample_factor = 2
    star_positions = np.array([[10, 10]])
    star_flux_ratios = np.array([1])
    background_strap_mask = np.zeros(image_shape)
    edge_compression_scale_factor = 1e-4

    design_matrix, regularization_extension_size = make_tglc_design_matrix(
        image_shape,
        psf_shape_pixels,
        oversample_factor,
        star_positions,
        star_flux_ratios,
        background_strap_mask,
        edge_compression_scale_factor,
    )

    assert design_matrix.shape == (150 * 150 + 23 * 23, 23 * 23 + 6)
    assert regularization_extension_size == 23 * 23


def test_make_tglc_design_matrix_models_image():
    # Actual expected values
    image_shape = (150, 150)
    psf_shape_pixels = (11, 11)
    oversample_factor = 2
    star_positions = np.array([[10, 10]])
    star_flux_ratios = np.array([1])

    design_matrix, _ = make_tglc_design_matrix(
        image_shape, psf_shape_pixels, oversample_factor, star_positions, star_flux_ratios
    )

    simple_psf = np.ones((23, 23))
    no_background_model = simple_psf.reshape(-1)
    ones_around_star = np.zeros((150, 150))
    for i in range(-5, 6):
        for j in range(-5, 6):
            ones_around_star[10 + i, 10 + j] = 1
    modeled_image = np.dot(design_matrix, no_background_model).reshape(150, 150)
    np.testing.assert_equal(modeled_image, ones_around_star)


def _strap_mask(image_shape: tuple[int, int]) -> np.ndarray:
    """Background strap weights that vary from column to column, as the real ones do.

    A constant (or zero) mask would make the strap background columns copies of the plain
    background columns (or empty), and the fit rank deficient.
    """
    profile = 1 + 0.02 * np.sin(1.7 * np.arange(image_shape[1])) ** 2
    return np.tile(profile, (image_shape[0], 1))


def test_fit_epsf():
    # Actual expected values
    image_shape = (150, 150)
    psf_shape_pixels = (11, 11)
    oversample_factor = 2
    star_positions = np.array([[10, 10]])
    star_flux_ratios = np.array([1])
    star_flux_ratios = 1 - np.arange(len(star_positions)) / (len(star_positions) * 0.9)
    background_strap_mask = _strap_mask(image_shape)
    edge_compression_scale_factor = 1e-4

    design_matrix, regularization_extension_size = make_tglc_design_matrix(
        image_shape,
        psf_shape_pixels,
        oversample_factor,
        star_positions,
        star_flux_ratios,
        background_strap_mask,
        edge_compression_scale_factor,
    )

    # Can't use zeros because we do 1/(flux ** uncertainty_power) during the fit
    observed_flux = np.ones((150, 150))
    for i in range(-5, 6):
        for j in range(-5, 6):
            observed_flux[10 + i, 10 + j] += 1

    base_flux_mask = np.zeros((150, 150), dtype=bool)

    epsf = fit_epsf(
        design_matrix,
        observed_flux,
        base_flux_mask,
        flux_uncertainty_power=1.4,
        regularization_dimensions=regularization_extension_size,
    )
    # ePSF should be all zeros and ones
    np.testing.assert_allclose(
        np.where(~np.isclose(epsf[:-6], 0, atol=1e-6), epsf[:-6] - 1, epsf[:-6]), 0.0, atol=1e-6
    )
    np.testing.assert_allclose(epsf[-6:-1], 0.0, atol=1e-6)
    np.testing.assert_allclose(epsf[-1], 1.0, atol=1e-6)
    np.testing.assert_allclose(
        np.dot(design_matrix, epsf)[: 150 * 150].reshape(150, 150), observed_flux, atol=1e-6
    )


@pytest.mark.skipif(not HAS_CUPY, reason="cupy is required")
def test_fit_epsf_with_cupy_design_matrix():
    import cupy as cp

    # Actual expected values
    image_shape = (150, 150)
    psf_shape_pixels = (11, 11)
    oversample_factor = 2
    star_positions = np.array([[10, 10]])
    star_flux_ratios = np.array([1])
    star_flux_ratios = 1 - np.arange(len(star_positions)) / (len(star_positions) * 0.9)
    background_strap_mask = _strap_mask(image_shape)
    edge_compression_scale_factor = 1e-4

    design_matrix, regularization_extension_size = make_tglc_design_matrix(
        image_shape,
        psf_shape_pixels,
        oversample_factor,
        star_positions,
        star_flux_ratios,
        background_strap_mask,
        edge_compression_scale_factor,
    )
    design_matrix = cp.asarray(design_matrix)

    # Can't use zeros because we do 1/(flux ** uncertainty_power) during the fit
    observed_flux = np.ones((150, 150))
    for i in range(-5, 6):
        for j in range(-5, 6):
            observed_flux[10 + i, 10 + j] += 1

    base_flux_mask = np.zeros((150, 150), dtype=bool)

    epsf = fit_epsf(
        design_matrix,
        observed_flux,
        base_flux_mask,
        flux_uncertainty_power=1.4,
        regularization_dimensions=regularization_extension_size,
    )
    # ePSF should be all zeros and ones
    np.testing.assert_allclose(
        np.where(~np.isclose(epsf[:-6], 0, atol=1e-6), epsf[:-6] - 1, epsf[:-6]), 0.0, atol=1e-6
    )
    np.testing.assert_allclose(epsf[-6:-1], 0.0, atol=1e-6)
    np.testing.assert_allclose(epsf[-1], 1.0, atol=1e-6)
    np.testing.assert_allclose(
        np.dot(design_matrix, epsf)[: 150 * 150].reshape(150, 150), observed_flux, atol=1e-6
    )


# ---------------------------------------------------------------------
# EPSF class
# ---------------------------------------------------------------------


def _epsf_metadata(**overrides) -> dict:
    metadata = {
        "psf_size": 11,
        "oversample": 2,
        "orbit": 185,
        "sector": 89,
        "camera": 1,
        "ccd": 1,
        "cutout_x": 0,
        "cutout_y": 0,
    }
    metadata.update(overrides)
    return metadata


def test_epsf_parameter_count():
    assert EPSF.parameter_count(11, 2) == 23 * 23 + 6
    assert EPSF.parameter_count(3, 1) == 4 * 4 + 6
    assert EPSF.parameter_count(11, 2, n_background=0) == 23 * 23


def test_epsf_constructor_validates_shape():
    with pytest.raises(ValueError, match=r"expected \(n_cadences, 535\).*psf_size=11"):
        EPSF(np.zeros((3, 100)), **_epsf_metadata())
    with pytest.raises(ValueError, match="expected"):
        EPSF(np.zeros(535), **_epsf_metadata())  # 1D array rejected


def test_epsf_constructor_coerces_types():
    epsf = EPSF(make_synthetic_epsf().astype(np.float32), **_epsf_metadata(orbit=np.int64(185)))
    assert epsf.array.dtype == np.float64
    assert isinstance(epsf.orbit, int)


def test_epsf_repr():
    epsf = EPSF(make_synthetic_epsf(), **_epsf_metadata())
    assert repr(epsf) == (
        "<EPSF orbit-185 cam1-ccd1 cutout (0, 0) psf_size=11 oversample=2 cadences=3>"
    )


def test_epsf_shape_properties():
    epsf = EPSF(make_synthetic_epsf(), **_epsf_metadata())
    assert epsf.n_cadences == 3
    assert epsf.n_parameters == 535
    assert epsf.n_psf_parameters == 23 * 23
    assert epsf.oversampled_psf_shape == (23, 23)
    assert epsf.n_background == 6
    assert epsf.background_columns == EPSF_BACKGROUND_COLUMNS


def test_epsf_parameter_views_share_memory():
    epsf = EPSF(make_synthetic_epsf(), **_epsf_metadata())
    assert epsf.psf_parameters.shape == (3, 23 * 23)
    assert epsf.background_parameters.shape == (3, 6)
    assert np.shares_memory(epsf.psf_parameters, epsf.array)
    assert np.shares_memory(epsf.background_parameters, epsf.array)
    np.testing.assert_array_equal(
        np.hstack((epsf.psf_parameters, epsf.background_parameters)), epsf.array
    )


def test_epsf_background_parameter_by_name():
    epsf = EPSF(make_synthetic_epsf(), **_epsf_metadata())
    np.testing.assert_array_equal(epsf.background_parameter("y_strap"), epsf.array[:, -6])
    np.testing.assert_array_equal(epsf.background_parameter("flat"), epsf.array[:, -1])
    with pytest.raises(ValueError, match="y_strap.*flat"):
        epsf.background_parameter("not_a_column")


def test_epsf_failed_cadence_mask():
    array = make_synthetic_epsf()
    array[1] = np.nan
    epsf = EPSF(array, **_epsf_metadata())
    np.testing.assert_array_equal(epsf.failed_cadence_mask, [False, True, False])


def test_epsf_make_design_matrix_matches_direct_call():
    image_shape = (12, 12)
    star_positions = np.array([[5.0, 5.0]])
    star_flux_ratios = np.array([1.0])
    strap_mask = np.zeros(image_shape)
    epsf = EPSF(
        np.zeros((2, EPSF.parameter_count(3, 1))), **_epsf_metadata(psf_size=3, oversample=1)
    )

    for mask, edge_compression in [(None, None), (strap_mask, None), (strap_mask, 1e-4)]:
        method_matrix, method_extension = epsf.make_design_matrix(
            image_shape, star_positions, star_flux_ratios, mask, edge_compression
        )
        direct_matrix, direct_extension = make_tglc_design_matrix(
            image_shape, (3, 3), 1, star_positions, star_flux_ratios, mask, edge_compression
        )
        np.testing.assert_array_equal(method_matrix, direct_matrix)
        assert method_extension == direct_extension


def test_epsf_matches_cutout():
    cutout = make_synthetic_cutout()  # orbit=185, sector=89, camera=1, ccd=1, 5 cadences
    array = make_synthetic_epsf(n_cadences=5)

    assert EPSF(array, **_epsf_metadata()).matches_cutout(cutout)
    # -1 is the legacy "not set" sentinel and should not fail the match
    assert EPSF(array, **_epsf_metadata(cutout_x=-1, cutout_y=-1)).matches_cutout(cutout)
    assert not EPSF(array, **_epsf_metadata(ccd=2)).matches_cutout(cutout)
    assert not EPSF(array, **_epsf_metadata(cutout_x=3)).matches_cutout(cutout)
    # Cadence count mismatch
    assert not EPSF(make_synthetic_epsf(n_cadences=4), **_epsf_metadata()).matches_cutout(cutout)


def test_epsf_from_cutout_fit():
    cutout = make_synthetic_cutout()
    epsf = EPSF.from_cutout_fit(
        cutout,
        psf_size=3,
        oversample=1,
        edge_compression_factor=1e-4,
        flux_uncertainty_power=1.4,
        use_gpu=False,
    )
    assert epsf.array.shape == (cutout.flux.shape[0], EPSF.parameter_count(3, 1))
    assert (epsf.orbit, epsf.sector, epsf.camera, epsf.ccd) == (185, 89, 1, 1)
    assert (epsf.cutout_x, epsf.cutout_y) == (0, 0)
    assert epsf.matches_cutout(cutout)


def _fit_synthetic_cutout(cutout) -> np.ndarray:
    return fit_epsf_for_source(cutout, 3, 1, 1e-4, 1.4, use_gpu=False)


@functools.cache
def _unmodified_synthetic_cutout_fit() -> np.ndarray:
    return _fit_synthetic_cutout(make_synthetic_cutout())


@given(
    cadence_states=st.lists(
        st.sampled_from(["positive", "negative", "zero", "nan"]), min_size=5, max_size=5
    ),
    # Synthetic flux is ~100 +/- 5, so any offset in this range makes the whole frame negative
    negative_offset=st.floats(min_value=200.0, max_value=1e6),
)
def test_fit_epsf_for_source_skips_non_positive_median_cadences(
    cadence_states: list[str], negative_offset: float
):
    """Scattered-light frames (median flux <= 0 or NaN) are rows of NaN; other fits are untouched."""
    cutout = make_synthetic_cutout(n_cadences=len(cadence_states))
    for i, state in enumerate(cadence_states):
        if state == "negative":
            cutout.flux[i] -= negative_offset
            # A few exact zeros among negative pixels, as in real scattered-light frames
            cutout.flux[i, 0, :3] = 0.0
        elif state == "zero":
            cutout.flux[i] = 0.0
        elif state == "nan":
            cutout.flux[i] = np.nan

    with warnings.catch_warnings():
        # The warnings that fitting these frames used to produce
        warnings.filterwarnings("error", message="divide by zero", category=RuntimeWarning)
        warnings.filterwarnings("error", message="invalid value", category=RuntimeWarning)
        # np.nanmedian of an all-NaN frame
        warnings.filterwarnings("ignore", message="All-NaN slice", category=RuntimeWarning)
        epsf = _fit_synthetic_cutout(cutout)

    skipped = np.array([state != "positive" for state in cadence_states])
    assert np.isnan(epsf[skipped]).all()
    np.testing.assert_array_equal(epsf[~skipped], _unmodified_synthetic_cutout_fit()[~skipped])


# ---------------------------------------------------------------------
# Least-squares solver
# ---------------------------------------------------------------------


def _normal_equation_solution(matrix, values):
    """The solve `fit_epsf` used before: LU factorization of the normal equations."""
    return np.linalg.solve(matrix.T @ matrix, matrix.T @ values)


@st.composite
def _least_squares_problems(draw):
    n_parameters = draw(st.integers(1, 6))
    n_rows = draw(st.integers(n_parameters, 12))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    # Columns of very different sizes, like the weighted ePSF and background columns
    matrix = rng.normal(size=(n_rows, n_parameters)) * 10 ** rng.uniform(-3, 3, n_parameters)
    return matrix, rng.normal(size=n_rows)


@given(_least_squares_problems())
def test_solve_least_squares_matches_lstsq(problem):
    matrix, values = problem
    expected, _, rank, singular_values = np.linalg.lstsq(matrix, values, rcond=None)
    if rank < matrix.shape[1] or singular_values[-1] < 1e-8 * singular_values[0]:
        return  # too close to rank deficient for the two to agree to the tolerance below

    solution = solve_least_squares(np.column_stack((matrix, values)))

    np.testing.assert_allclose(solution, expected, rtol=1e-6, atol=1e-9 * np.abs(expected).max())


def test_solve_least_squares_keeps_accuracy_the_normal_equations_lose():
    """With condition number 1e9 the normal equations' is 1e18: beyond double precision."""
    rng = np.random.default_rng(4)
    orthogonal_rows, _ = np.linalg.qr(rng.normal(size=(60, 8)))
    orthogonal_columns, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    matrix = orthogonal_rows * np.logspace(0, -9, 8) @ orthogonal_columns.T
    truth = rng.normal(size=8)
    values = matrix @ truth

    solution = solve_least_squares(np.column_stack((matrix, values)))

    np.testing.assert_allclose(solution, truth, rtol=1e-5)
    assert np.abs(_normal_equation_solution(matrix, values) - truth).max() > 1e-2


@pytest.mark.parametrize("case", ["duplicate_column", "zero_column", "too_few_rows", "nan", "inf"])
def test_solve_least_squares_is_nan_for_rank_deficient_or_non_finite_matrix(case):
    rng = np.random.default_rng(8)
    matrix = rng.normal(size=(20, 5))
    values = rng.normal(size=20)
    if case == "duplicate_column":
        matrix[:, 3] = matrix[:, 1]
    elif case == "zero_column":
        matrix[:, 2] = 0.0
    elif case == "too_few_rows":
        matrix, values = matrix[:4], values[:4]
    elif case == "nan":
        matrix[7, 0] = np.nan
    else:
        values[3] = np.inf

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        solution = solve_least_squares(np.column_stack((matrix, values)))

    assert solution.shape == (5,)
    assert np.isnan(solution).all()


def test_solve_least_squares_rank_tolerance_is_machine_precision():
    assert EPSF_FIT_RANK_TOLERANCE == np.finfo(np.float64).eps
    values = np.ones(3)

    def solve_with_smallest_singular_value(smallest):
        return solve_least_squares(np.column_stack((np.diag([1.0, 0.5, smallest]), values)))

    np.testing.assert_allclose(solve_with_smallest_singular_value(1e-12), [1.0, 2.0, 1e12])
    assert np.isnan(solve_with_smallest_singular_value(1e-17)).all()


def test_solve_least_squares_square_and_exactly_determined():
    matrix = np.array([[2.0, 1.0], [1.0, 3.0]])

    np.testing.assert_allclose(
        solve_least_squares(np.column_stack((matrix, matrix @ [1.5, -2.0]))), [1.5, -2.0]
    )


def test_fit_epsf_with_rank_deficient_design_matrix_is_nan():
    """A strap mask of zeros leaves the three strap background columns empty.

    The normal equations then have no unique solution. As in the original package the cadence
    gets no fit, rather than whichever solution a factorization happens to return.
    """
    image_shape = (12, 12)
    design_matrix, regularization_extension_size = make_tglc_design_matrix(
        image_shape, (3, 3), 1, np.array([[5.0, 5.0]]), np.array([1.0]), np.zeros(image_shape), 1e-4
    )
    flux = np.ones(image_shape)
    flux[4:7, 4:7] += 1.0

    result = fit_epsf(
        design_matrix, flux, np.zeros(image_shape, dtype=bool), 1.4, regularization_extension_size
    )

    assert result.shape == (design_matrix.shape[1],)
    assert np.isnan(result).all()


# ---------------------------------------------------------------------
# fit_epsf masking behavior
# ---------------------------------------------------------------------


def _small_fit_problem():
    image_shape = (12, 12)
    design_matrix, regularization_extension_size = make_tglc_design_matrix(
        image_shape,
        (3, 3),
        1,
        np.array([[5.0, 5.0]]),
        np.array([1.0]),
        _strap_mask(image_shape),
        1e-4,
    )
    flux = np.ones(image_shape)
    flux[4:7, 4:7] += 1.0
    return design_matrix, regularization_extension_size, flux


def test_fit_epsf_implicit_low_flux_mask_matches_manual_mask():
    """Pins the implicit dim-pixel cut inside fit_epsf, at 0.8 times the usable pixels' median.

    Passing the same cut as the base mask must be a no-op, because fit_epsf unions the
    base mask with the implicit cut (and dropping these few pixels leaves the median alone).
    """
    design_matrix, regularization_extension_size, flux = _small_fit_problem()
    flux[0:2, 0:2] = 0.1  # distinctly below 0.8 * median
    manual_mask = flux < 0.8 * np.nanmedian(flux)

    default_result = fit_epsf(
        design_matrix, flux, np.zeros(flux.shape, dtype=bool), 1.4, regularization_extension_size
    )
    manual_result = fit_epsf(design_matrix, flux, manual_mask, 1.4, regularization_extension_size)

    np.testing.assert_array_equal(default_result, manual_result)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 0.0])
def test_fit_epsf_leaves_out_non_finite_and_zero_pixels(value):
    """Such a pixel is dropped from its cadence, as in the original package.

    Before, a NaN pixel made the whole cadence's parameters NaN, and a zero pixel reached the fit
    with infinite weight unless the dim-pixel cut happened to remove it.
    """
    design_matrix, regularization_extension_size, flux = _small_fit_problem()
    flux[5, 5] = value  # the star's brightest pixel: the dim-pixel cut would keep it
    no_base_mask = np.zeros(flux.shape, dtype=bool)
    explicit_mask = no_base_mask.copy()
    explicit_mask[5, 5] = True

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = fit_epsf(design_matrix, flux, no_base_mask, 1.4, regularization_extension_size)

    assert np.isfinite(result).all()
    np.testing.assert_array_equal(
        result,
        fit_epsf(
            design_matrix,
            np.ones_like(flux) + (flux == 2),
            explicit_mask,
            1.4,
            regularization_extension_size,
        ),
    )


def test_fit_epsf_leaves_out_saturated_pixels_and_their_neighbours():
    design_matrix, regularization_extension_size, flux = _small_fit_problem()
    no_base_mask = np.zeros(flux.shape, dtype=bool)
    saturated_flux = flux.copy()
    saturated_flux[5, 5] = 1000.0  # at the level counts
    cross = no_base_mask.copy()
    cross[5, 4:7] = cross[4:7, 5] = True
    args = (1.4, regularization_extension_size)

    result = fit_epsf(design_matrix, saturated_flux, no_base_mask, *args, saturation_level=1000.0)

    # The fit is the one without the five pixels, whatever they hold
    np.testing.assert_array_equal(result, fit_epsf(design_matrix, flux, cross, *args))
    # Without a saturation level, or with the pixel below it, the pixel is fit
    unchecked = fit_epsf(design_matrix, saturated_flux, no_base_mask, *args)
    assert not np.allclose(unchecked, result)
    np.testing.assert_array_equal(
        fit_epsf(design_matrix, saturated_flux, no_base_mask, *args, saturation_level=1000.1),
        unchecked,
    )


def test_fit_epsf_with_no_usable_pixel_is_nan():
    design_matrix, regularization_extension_size, flux = _small_fit_problem()
    no_base_mask = np.zeros(flux.shape, dtype=bool)
    args = (1.4, regularization_extension_size)

    for result in [
        fit_epsf(design_matrix, np.zeros_like(flux), no_base_mask, *args),
        fit_epsf(design_matrix, np.full_like(flux, np.nan), no_base_mask, *args),
        fit_epsf(design_matrix, flux, np.ones(flux.shape, dtype=bool), *args),
        fit_epsf(design_matrix, flux, no_base_mask, *args, saturation_level=0.5),
        fit_epsf(design_matrix, flux, no_base_mask, *args, flux_mask=~no_base_mask),
    ]:
        assert result.shape == (design_matrix.shape[1],)
        assert np.isnan(result).all()


def test_fit_epsf_masked_zero_flux_pixel_does_not_warn():
    """A zero-flux pixel dropped by the mask must not leak its infinite weight into the fit.

    The mask is applied before the uncertainty weights are computed, so the fit is finite and
    raises no divide-by-zero / invalid-value RuntimeWarnings.
    """
    design_matrix, regularization_extension_size, flux = _small_fit_problem()
    flux[0, 0] = 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = fit_epsf(
            design_matrix,
            flux,
            np.zeros(flux.shape, dtype=bool),
            1.4,
            regularization_extension_size,
        )

    assert np.isfinite(result).all()


def test_get_default_epsf_flux_mask():
    flux = np.array([[1.0, 1.0, 0.5], [1.0, np.nan, 1.0], [2.0, 1.0, 0.1]])
    base_flux_mask = np.zeros(flux.shape, dtype=bool)
    base_flux_mask[0, 0] = True

    mask = get_default_epsf_flux_mask(flux, base_flux_mask)

    # The median of the usable pixels is 1.0; pixels < 0.8 are masked, and the base mask and the
    # NaN pixel are unioned in
    np.testing.assert_array_equal(
        mask, [[True, False, True], [False, True, False], [False, False, True]]
    )


def test_get_default_epsf_flux_mask_takes_median_of_usable_pixels_only():
    """Pixels that are masked anyway don't move the dim-pixel cut."""
    flux = np.array([[8.0, 8.0, 8.0, 8.0], [8.0, 9.0, 1.0, 1.0], [0.0, 0.0, 0.9, 0.7]])
    base_flux_mask = np.zeros(flux.shape, dtype=bool)
    base_flux_mask[0] = True  # the four bright pixels are bad in every cadence
    base_flux_mask[1, 0] = True

    mask = get_default_epsf_flux_mask(flux, base_flux_mask, saturation_level=9.0)

    # (1, 1) is saturated and takes (1, 2) with it; the zeros are unusable. That leaves 1.0, 0.9
    # and 0.7 with median 0.9, so only 0.7 < 0.72 is dim. The median of all the pixels would
    # have been 4.5: every pixel left would have been cut.
    np.testing.assert_array_equal(
        mask,
        [[True, True, True, True], [True, True, True, False], [True, True, False, True]],
    )


def test_get_default_epsf_flux_mask_with_no_usable_pixel_masks_everything():
    flux = np.array([[0.0, np.nan], [np.inf, 5.0]])
    base_flux_mask = np.array([[False, False], [False, True]])

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert get_default_epsf_flux_mask(flux, base_flux_mask).all()


def test_fit_epsf_for_source_leaves_out_saturated_pixels_in_their_cadence():
    """A pixel saturated in one cadence changes that cadence's fit only, and not through its value.

    The level is 80,000 e-/s times the cutout's exposure time.
    """
    cutout = make_synthetic_cutout()
    saturation_level = 80_000 * cutout.exposure
    assert not cutout.mask.mask[5:8, 4:7].any()
    cutout.flux[3, 6, 5] = saturation_level
    saturated_fit = _fit_synthetic_cutout(cutout)
    cutout.flux[3, 6, 5] = 7 * saturation_level
    np.testing.assert_array_equal(_fit_synthetic_cutout(cutout), saturated_fit)

    unmodified_fit = _unmodified_synthetic_cutout_fit()
    np.testing.assert_array_equal(saturated_fit[[0, 1, 2, 4]], unmodified_fit[[0, 1, 2, 4]])
    assert np.isfinite(saturated_fit[3]).all()
    assert not np.array_equal(saturated_fit[3], unmodified_fit[3])

    # The same fit as with the pixel and its four neighbours masked by hand
    unsaturated_cutout = make_synthetic_cutout()
    design_matrix, regularization_extension_size = make_tglc_design_matrix(
        unsaturated_cutout.flux.shape[1:],
        (3, 3),
        1,
        unsaturated_cutout.star_positions,
        unsaturated_cutout.gaia["tess_flux_ratio"].data,
        unsaturated_cutout.mask.data,
        1e-4,
    )
    cross = unsaturated_cutout.mask.mask.copy()
    cross[6, 4:7] = cross[5:8, 5] = True
    np.testing.assert_array_equal(
        saturated_fit[3],
        fit_epsf(
            design_matrix, unsaturated_cutout.flux[3], cross, 1.4, regularization_extension_size
        ),
    )


def test_fit_epsf_explicit_flux_mask_matches_default():
    design_matrix, regularization_extension_size, flux = _small_fit_problem()
    base_flux_mask = np.zeros(flux.shape, dtype=bool)

    default_result = fit_epsf(
        design_matrix, flux, base_flux_mask, 1.4, regularization_extension_size
    )
    explicit_result = fit_epsf(
        design_matrix,
        flux,
        base_flux_mask,
        1.4,
        regularization_extension_size,
        flux_mask=get_default_epsf_flux_mask(flux, base_flux_mask),
    )

    np.testing.assert_array_equal(default_result, explicit_result)


def test_fit_epsf_custom_flux_mask_changes_fit():
    design_matrix, regularization_extension_size, flux = _small_fit_problem()
    base_flux_mask = np.zeros(flux.shape, dtype=bool)
    # Mask the star's brightest pixels: the fit must differ from the default
    custom_mask = np.zeros(flux.shape, dtype=bool)
    custom_mask[4:7, 4:7] = True

    default_result = fit_epsf(
        design_matrix, flux, base_flux_mask, 1.4, regularization_extension_size
    )
    custom_result = fit_epsf(
        design_matrix,
        flux,
        base_flux_mask,
        1.4,
        regularization_extension_size,
        flux_mask=custom_mask,
    )

    assert not np.array_equal(default_result, custom_result)
