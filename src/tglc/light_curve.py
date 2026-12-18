"""Light curve extraction functionality."""

from collections.abc import Generator
import logging
from math import ceil, floor
from pathlib import Path
from typing import NamedTuple

from astropy.coordinates import SkyCoord
from astropy.stats import mad_std
from astropy.table import QTable, hstack
from astropy.time import Time
import astropy.units as u
import numpy as np

from tglc.aperture_light_curve import (
    LIGHT_CURVE_APERTURES,
    LightCurve,
    LightCurveMetadata,
)
from tglc.epsf import EPSF
from tglc.ffi import FFICutout
from tglc.photometry.aperture import get_normalized_aperture_photometry
from tglc.photometry.psf import (
    get_normalized_psf_photometry,
    get_ring_outlier_mask,
    get_template_total,
)
from tglc.pixel_quality import (
    FIT_SATURATION_DILATION,
    get_fit_saturation_level,
    get_unusable_pixel_mask,
)
from tglc.utils.constants import (
    TESSJD,  # noqa: F401 imported to register the tjd time format
    apply_barycentric_correction,
    gaia_dr3_designation,
)
from tglc.utils.tess_ephemeris import get_tess_spacecraft_position


logger = logging.getLogger(__name__)

LIGHT_CURVE_CUTOUT_SIZE = 5
"""Side length in pixels of the decontaminated window around each target used for photometry."""


class DecontaminatedCutout(NamedTuple):
    """Decontaminated flux around a target and the models that go with it."""

    flux: np.ndarray
    """`(t, height, width)` observed flux minus the model of everything but the target."""

    target_x: float
    """X coordinate of the target in the cutout."""

    target_y: float
    """Y coordinate of the target in the cutout."""

    psf_portion: np.ndarray
    """`(height, width)` static portion of the target's flux in each pixel; see `get_psf_portion`."""

    target_model: np.ndarray
    """`(t, height, width)` model of the target alone in each cadence."""

    window: "CutoutWindow"
    """Pixels of the image the cutout covers."""


class CutoutWindow(NamedTuple):
    """Edge-clamped pixel window of a cutout within a larger image."""

    left: int
    right: int
    bottom: int
    top: int

    @property
    def shape(self) -> tuple[int, int]:
        """Numpy-order (height, width) shape of the window."""
        return (self.top - self.bottom, self.right - self.left)


def get_cutout_window(
    target_x: float, target_y: float, image_shape: tuple[int, int], cutout_size: int = 5
) -> CutoutWindow:
    """
    Get the pixel window of a square cutout centered on the target's nearest pixel.

    Parameters
    ----------
    target_x, target_y : float
        Coordinates of the target in the image. The window is centered on the nearest pixel
        (builtin `round`, i.e. banker's rounding).
    image_shape : tuple[int, int]
        Numpy-order `(height, width)` shape of the image; the window is clamped to it, so
        cutouts near the image edge may be smaller than `cutout_size`.
    cutout_size : int
        Side length of the square cutout in pixels.

    Returns
    -------
    window : CutoutWindow
        Edge-clamped window bounds.
    """
    left = max(0, round(target_x) - floor(cutout_size / 2))
    right = min(image_shape[1], round(target_x) + ceil(cutout_size / 2))
    bottom = max(0, round(target_y) - floor(cutout_size / 2))
    top = min(image_shape[0], round(target_y) + ceil(cutout_size / 2))
    return CutoutWindow(left=left, right=right, bottom=bottom, top=top)


def get_design_matrix_rows_for_window(window: CutoutWindow, image_width: int) -> np.ndarray:
    """
    Get the rows of a full-image design matrix corresponding to a cutout window's pixels.

    Parameters
    ----------
    window : CutoutWindow
        Cutout window within the image.
    image_width : int
        Width (number of columns) of the image the design matrix was built for, which is the
        stride between rows in the flattened row-major pixel order. (The historical inline
        formula used the image height instead, which is equivalent only because TGLC images
        are square.)

    Returns
    -------
    rows : array
        1D integer array of design-matrix row indices for the window's pixels, in the same
        order as the flattened cutout.
    """
    cutout_x, cutout_y = np.meshgrid(
        np.arange(window.left, window.right), np.arange(window.bottom, window.top)
    )
    return (cutout_x + cutout_y * image_width).flatten()


def make_target_design_matrix(
    epsf: EPSF,
    cutout_shape: tuple[int, int],
    target_x_in_cutout: float,
    target_y_in_cutout: float,
    target_flux_ratio: float,
) -> np.ndarray:
    """
    Make a PSF-only design matrix modeling a single target star in a cutout.

    Delegates to `EPSF.make_design_matrix` with no background strap mask, so the result has
    only the `epsf.n_psf_parameters` PSF columns. Note this is a numba-JIT compiled call
    executed once per target.

    Parameters
    ----------
    epsf : EPSF
        Fitted ePSF whose `psf_size` and `oversample` define the PSF model grid.
    cutout_shape : tuple[int, int]
        Numpy-order `(height, width)` shape of the cutout.
    target_x_in_cutout, target_y_in_cutout : float
        Coordinates of the target in the cutout frame.
    target_flux_ratio : float
        Ratio of flux from the target star to the maximum flux from any star in the image.

    Returns
    -------
    target_design_matrix : array
        Design matrix with shape `(height * width, epsf.n_psf_parameters)`.
    """
    target_design_matrix, _ = epsf.make_design_matrix(
        cutout_shape,
        np.array([[target_x_in_cutout, target_y_in_cutout]]),
        np.array([target_flux_ratio]),
    )
    return target_design_matrix


def make_field_design_matrix(
    full_design_matrix_for_cutout: np.ndarray, target_design_matrix: np.ndarray
) -> np.ndarray:
    """
    Make a design matrix modeling everything in a cutout *except* the target star.

    Subtracts the target's PSF-only design matrix from the leading PSF columns of the full
    matrix. The background columns are untouched, so **when evaluated with the full ePSF
    parameter array the result models the field stars AND the background**, not field stars
    alone.

    Parameters
    ----------
    full_design_matrix_for_cutout : array
        Rows of the full-image design matrix for the cutout's pixels, with shape
        `(n_pixels, k)`. Not modified.
    target_design_matrix : array
        PSF-only design matrix for the target star from :func:`make_target_design_matrix`,
        with shape `(n_pixels, n_psf_parameters)`.

    Returns
    -------
    field_design_matrix : array
        Copy of `full_design_matrix_for_cutout` with the target subtracted from the PSF
        columns.
    """
    field_design_matrix = full_design_matrix_for_cutout.copy()
    field_design_matrix[:, : target_design_matrix.shape[1]] -= target_design_matrix
    return field_design_matrix


def evaluate_epsf_model(
    design_matrix: np.ndarray, parameters: np.ndarray, image_shape: tuple[int, int]
) -> np.ndarray:
    """
    Evaluate a per-cadence forward model of an image from a design matrix and ePSF parameters.

    Parameters
    ----------
    design_matrix : array
        Design matrix with shape `(height * width, n)`.
    parameters : array
        Per-cadence model parameters with shape `(t, n)` — e.g. `epsf.array` (full model),
        `epsf.psf_parameters` (PSF only), or `epsf.background_parameters` (background only,
        with the matching design-matrix columns).
    image_shape : tuple[int, int]
        Numpy-order `(height, width)` shape to reshape each modeled image to.

    Returns
    -------
    model : array
        Modeled image time series with shape `(t, height, width)`.
    """
    return np.dot(design_matrix, parameters.T).T.reshape(parameters.shape[0], *image_shape)


def get_psf_portion(target_psf_model: np.ndarray) -> np.ndarray:
    """
    Get the portion of the target star's flux falling in each pixel of a cutout.

    Note (historical behavior): the time axis is collapsed, giving a single static portion map
    for all cadences, and the map is normalized to the *cutout* total — i.e. it assumes 100% of
    the star's flux falls inside the cutout window.

    Parameters
    ----------
    target_psf_model : array
        Per-cadence forward model of the target star alone, with shape `(t, height, width)`,
        from :func:`evaluate_epsf_model` with `epsf.psf_parameters`.

    Returns
    -------
    psf_portion : array
        2D `(height, width)` array on the cutout grid whose entries sum to 1, as required by
        `tglc.photometry.aperture.get_normalized_aperture_photometry`.
    """
    return np.nansum(target_psf_model, axis=0) / np.nansum(target_psf_model)


def decontaminate_cutout(
    flux: np.ndarray,
    epsf: EPSF,
    full_design_matrix: np.ndarray,
    target_x: float,
    target_y: float,
    target_flux_ratio: float,
    cutout_size: int = 5,
) -> DecontaminatedCutout:
    """
    Make a decontaminated flux cutout suitable for light curve extraction.

    Composes the module's cutout steps: crop a window around the target, forward-model
    everything except the target (field stars **and** background), subtract that model from the
    raw cutout, and compute the target's PSF portion map. Call the step functions directly to
    obtain intermediates such as the raw cutout, the field model, or the per-cadence target PSF
    model.

    Parameters
    ----------
    flux : array
        Time series of images, with shape `(t, n, m)`.
    epsf : EPSF
        Best-fit PSF and background parameters. Its `psf_size` and `oversample` are used to create
        a design matrix specific to the target star.
    full_design_matrix : array
        Design matrix modeling all stars in the image (and background), with shape `(n * m, k)`.
    target_x, target_y : float
        Coordinates of target in images.
    target_flux_ratio : float
        Ratio of flux from target star to max flux from any star in the image, according to Gaia
        catalog data. Used to create a design matrix specifc to the target star.
    cutout_size : int
        Side length of the square cutout in pixels. Cutout may be smaller if target star is near the
        edge of the images.

    Returns
    -------
    cutout : DecontaminatedCutout
        The decontaminated time series of cutout images, with shape
        `(t, cutout_size, cutout_size)` (last two dimensions may differ for cutouts near image
        edges), the coordinates of the target star within the cutout, the portion of the ePSF
        contained in each pixel of the cutout, the per-cadence model of the target, and the
        cutout's window in the images.
    """
    window = get_cutout_window(target_x, target_y, flux.shape[1:], cutout_size)
    target_x_in_cutout = target_x - window.left
    target_y_in_cutout = target_y - window.bottom
    cutout_flux = flux[:, window.bottom : window.top, window.left : window.right]

    # We need a design matrix that models everything in the cutout *except* the target star. To do
    # this, we get the relevant part of the complete design matrix and a design matrix for
    # *just* the target star, and subtract the target design matrix from the complete design matrix.
    # Note: it would be simpler to do this for the entire image and then get the cutout at the end,
    # but that's *much* slower because the matrices involved are huge.
    full_design_matrix_for_cutout = full_design_matrix[
        get_design_matrix_rows_for_window(window, flux.shape[2])
    ]
    target_design_matrix = make_target_design_matrix(
        epsf, window.shape, target_x_in_cutout, target_y_in_cutout, target_flux_ratio
    )
    field_design_matrix = make_field_design_matrix(
        full_design_matrix_for_cutout, target_design_matrix
    )
    # The field model includes the background model, so this subtraction removes both.
    cutout_field_model = evaluate_epsf_model(field_design_matrix, epsf.array, window.shape)
    decontaminated_cutout_flux = cutout_flux - cutout_field_model

    cutout_target_psf = evaluate_epsf_model(target_design_matrix, epsf.psf_parameters, window.shape)
    psf_portion_in_cutout = get_psf_portion(cutout_target_psf)

    return DecontaminatedCutout(
        flux=decontaminated_cutout_flux,
        target_x=target_x_in_cutout,
        target_y=target_y_in_cutout,
        psf_portion=psf_portion_in_cutout,
        target_model=cutout_target_psf,
        window=window,
    )


def get_cutout_for_light_curve(
    flux: np.ndarray,
    epsf: EPSF,
    full_design_matrix: np.ndarray,
    target_x: float,
    target_y: float,
    target_flux_ratio: float,
    cutout_size: int = 5,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """
    Make a decontaminated flux cutout suitable for aperture photometry.

    The first four fields of :func:`decontaminate_cutout`, which see.

    Returns
    -------
    cutout, target_x_cutout, target_y_cutout, psf_portions : tuple[array, float, float, array]
        Tuple containing a time series of cutout images, with shape `(t, cutout_size, cutout_size)`
        (last two dimensions may differ for cutouts near image edges), the coordinates of the target
        star within the cutout, and the portion of the ePSF contained in each pixel of the cutout.
    """
    cutout = decontaminate_cutout(
        flux, epsf, full_design_matrix, target_x, target_y, target_flux_ratio, cutout_size
    )
    return cutout.flux, cutout.target_x, cutout.target_y, cutout.psf_portion


def get_unusable_pixel_mask_for_window(
    flux: np.ndarray, window: CutoutWindow, saturation_level: float | None
) -> np.ndarray:
    """
    Per-cadence mask of the pixels in a window that a PSF fit should leave out.

    `tglc.pixel_quality.get_unusable_pixel_mask` for a window of a larger image. Saturated pixels
    next to the window count: the mask is the one made for the whole image, cropped to the window.

    Parameters
    ----------
    flux : array
        Time series of images as observed, with shape `(t, n, m)`.
    window : CutoutWindow
        Window within the images.
    saturation_level : float | None
        Saturation level in the units of `flux`; `None` turns the saturation check off.

    Returns
    -------
    unusable : array
        Boolean mask with shape `(t, *window.shape)`.
    """
    margin = FIT_SATURATION_DILATION
    bottom, left = max(window.bottom - margin, 0), max(window.left - margin, 0)
    top, right = window.top + margin, window.right + margin
    # Copy the window out of the image cube first: the mask reads it several times, and each pass
    # over a slice of the cube is slow.
    raw_window = np.ascontiguousarray(flux[:, bottom:top, left:right])
    unusable = get_unusable_pixel_mask(raw_window, saturation_level, margin)
    return unusable[
        :,
        window.bottom - bottom : window.top - bottom,
        window.left - left : window.right - left,
    ]


def get_high_background_cadence_mask(epsf: EPSF) -> np.ndarray:
    """
    Flag cadences with an outlying flat-background level in the fitted ePSF.

    Cadences whose flat background level deviates from the median by at least 3
    MAD-standard-deviations are flagged, matching the original TGLC filter. The flagged
    cadences are excluded from the photometric normalization in
    `tglc.photometry.aperture.get_normalized_aperture_photometry`.

    Parameters
    ----------
    epsf : EPSF
        Fitted ePSF whose background parameters are examined.

    Returns
    -------
    high_background_points : array
        1D boolean array with one entry per cadence.
    """
    # Use the model's flat background level to determine points that should be ignored during
    # normalization in photometry (issue #19: an earlier port read the y_strap column with a
    # 1-sigma threshold).
    flat_background = epsf.background_parameter("flat")
    deviation = np.abs(flat_background - np.nanmedian(flat_background))
    threshold = 3 * mad_std(flat_background, ignore_nan=True)
    # A constant background makes the threshold zero; requiring a strictly positive deviation
    # keeps the >= comparison from flagging every cadence in that case.
    return (deviation >= threshold) & (deviation > 0)


def get_background_model(
    epsf: EPSF, full_design_matrix: np.ndarray, image_shape: tuple[int, int]
) -> np.ndarray:
    """
    Forward-model the background for every cadence.

    Parameters
    ----------
    epsf : EPSF
        Fitted ePSF providing the per-cadence background parameters.
    full_design_matrix : array
        Full-image design matrix built with a background strap mask, whose last
        `epsf.n_background` columns are the background contributions.
    image_shape : tuple[int, int]
        Numpy-order `(height, width)` shape of the image.

    Returns
    -------
    model_background : array
        Modeled background with shape `(t, height, width)`.
    """
    return evaluate_epsf_model(
        full_design_matrix[:, -epsf.n_background :], epsf.background_parameters, image_shape
    )


def get_background_outlier_mask(background_light_curve: np.ndarray) -> np.ndarray:
    """
    Flag cadences whose background level is an outlier (at least 5 MAD-standard-deviations).

    Parameters
    ----------
    background_light_curve : array
        1D per-cadence background level at a target's position.

    Returns
    -------
    background_outliers : array
        1D boolean array with one entry per cadence.
    """
    # NOTE: mad_std is deliberately called without ignore_nan=True to preserve historical
    # behavior: any NaN cadence (e.g. from a failed ePSF fit) makes the threshold NaN and the
    # whole mask False. Tracked as a follow-up in issue #20.
    return np.abs(background_light_curve - np.nanmedian(background_light_curve)) >= 5 * mad_std(
        background_light_curve
    )


def generate_light_curves(
    source: FFICutout,
    epsf: EPSF,
    ephemerides_directory: Path,
    tic_ids: list[int] | None = None,
    max_magnitude: float | None = None,
) -> Generator[LightCurve, None, None]:
    """
    Generator function that yields light curves extracted from the source cutout.

    Each light curve has aperture photometry in the three apertures of `LIGHT_CURVE_APERTURES`
    and PSF photometry (`tglc.photometry.psf`). Targets near enough to the cutout's edge for the
    window around them to be clipped get no light curve at all, so every PSF fit has the full
    window.

    Parameters
    ----------
    source : FFICutout
        Cutout including flux data and positions of stars in the flux images.
    epsf : EPSF
        Best-fit PSF and background parameters fit for `source`. Its `psf_size` and `oversample`
        are used to construct design matrices.
    ephemerides_directory : Path
        Directory containing cached TESS spacecraft ephemeris files, used for barycentric time
        corrections.
    tic_ids : list[int] | None
        Optional list of TIC IDs that should have light curves made. Listed IDs that don't appear in
        the source TIC catalog are ignored, so the same list can be given for every cutout. By
        default, all targets in the source TIC catalog have light curves made.
    max_magnitude : float | None
        Optional magnitude limit: only targets strictly brighter than this TESS magnitude have light
        curves made, matching the convention of the TIC query in `tglc catalogs`. The limit is
        applied to the Gaia-derived `tess_mag` of the target's cross-matched Gaia row, which is the
        magnitude recorded in the light curve, not the TIC `tmag` the catalog query filters on. By
        default, targets of all magnitudes have light curves made.

    Notes
    -----
    `tic_ids` and `max_magnitude` are additive: when both are given, a target has a light curve made
    if it is brighter than the limit **or** it is explicitly listed. This makes it possible to
    extract a magnitude-limited sample alongside a list of fainter targets of interest. When only
    one is given, it acts as the sole selection.

    Yields
    ------
    light_curve : LightCurve
        Light curves extracted from the source cutout with the ePSF parameters given.

    Raises
    ------
    ValueError
        If the ePSF's identifying metadata or cadence count doesn't match `source`, indicating a
        mispaired source/ePSF file combination.
    """
    if not epsf.matches_cutout(source):
        raise ValueError(
            "ePSF does not match source cutout: ePSF is for orbit "
            f"{epsf.orbit} {epsf.camera}-{epsf.ccd} cutout ({epsf.cutout_x}, {epsf.cutout_y}) "
            f"with {epsf.n_cadences} cadences, source cutout is orbit "
            f"{source.orbit} {source.camera}-{source.ccd} cutout "
            f"({source.cutout_x}, {source.cutout_y}) with {source.flux.shape[0]} cadences"
        )

    tic_match_table = source.tic
    if tic_ids is not None or max_magnitude is not None:
        # Selecting here rather than in the loop below lets cutouts with no targets left skip the
        # design matrix entirely.
        selected_targets = np.zeros(len(tic_match_table), dtype=bool)
        if max_magnitude is not None:
            # The cutout's TIC table carries only the TIC <-> Gaia crossmatch, so the limit is
            # applied to the Gaia-derived magnitude of the matching Gaia row.
            gaia_designations = np.asarray(source.gaia["designation"])
            bright_designations = set(
                gaia_designations[np.asarray(source.gaia["tess_mag"]) < max_magnitude]
            )
            selected_targets |= np.array(
                [
                    gaia_dr3_designation(gaia3_id) in bright_designations
                    for gaia3_id in tic_match_table["gaia3"]
                ],
                dtype=bool,
            )
        if tic_ids is not None:
            # Explicitly listed targets are included regardless of magnitude.
            selected_targets |= np.isin(tic_match_table["TIC"], tic_ids)
        tic_match_table = tic_match_table[selected_targets]
    if len(tic_match_table) == 0:
        logger.debug("No targets found, skipping light curve generation")
        return
    logger.debug(f"Making light curves for {len(tic_match_table)} targets")

    star_positions = source.star_positions
    design_matrix, _ = epsf.make_design_matrix(
        source.flux.shape[1:],
        star_positions,
        source.gaia["tess_flux_ratio"].data,
        source.mask.data,
    )

    high_background_points = get_high_background_cadence_mask(epsf)
    normalization_quality_flags = np.array(source.quality) | high_background_points
    bad_pixels = np.ma.getmaskarray(source.mask)
    exposure_time = source.exposure * u.second
    psf_fit_saturation_level = get_fit_saturation_level(source.exposure)

    # These are used for all light curves
    model_background = get_background_model(epsf, design_matrix, source.flux.shape[1:])
    time = Time(source.time, format="tjd", scale="tdb")
    tess_spacecraft_position = get_tess_spacecraft_position(
        source.orbit, time, ephemerides_directory
    )

    nearest_pixel_x = np.round(star_positions[:, 0]).astype(int)
    nearest_pixel_y = np.round(star_positions[:, 1]).astype(int)
    # Targets outside these bounds have too little data to make light curves
    pixel_left_bound = 1.5
    pixel_right_bound = source.size - 2.5
    pixel_bottom_bound = 1.5
    pixel_top_bound = source.size - 2.5

    for tic_id, gaia3_id in tic_match_table:
        try:
            i = np.nonzero(source.gaia["designation"] == gaia_dr3_designation(gaia3_id))[0][0]
        except IndexError:
            logger.debug(
                f"No Gaia catalog entry found for TIC {tic_id}/{gaia_dr3_designation(gaia3_id)}"
            )
            continue

        if not (
            (pixel_left_bound <= nearest_pixel_x[i] <= pixel_right_bound)
            and (pixel_bottom_bound <= nearest_pixel_y[i] <= pixel_top_bound)
        ):
            continue

        decontaminated_cutout = decontaminate_cutout(
            source.flux,
            epsf,
            design_matrix,
            star_positions[i][0],
            star_positions[i][1],
            source.gaia["tess_flux_ratio"].data[i],
            cutout_size=LIGHT_CURVE_CUTOUT_SIZE,
        )
        light_curve_cutout = decontaminated_cutout.flux
        star_x, star_y = decontaminated_cutout.target_x, decontaminated_cutout.target_y
        psf_portions = decontaminated_cutout.psf_portion

        sky_coord = SkyCoord(source.gaia["ra"][i], source.gaia["dec"][i], unit="deg")
        time_btjd = apply_barycentric_correction(time, sky_coord, tess_spacecraft_position)
        aperture_photometry_data = [
            get_normalized_aperture_photometry(
                light_curve_cutout,
                normalization_quality_flags,
                aperture_size,
                round(star_x),
                round(star_y),
                source.gaia["tess_mag"][i],
                exposure_time,
                psf_portions,
                column_name_prefix=f"{aperture_name}_aperture_",
            )
            for aperture_name, aperture_size in LIGHT_CURVE_APERTURES
        ]
        # Shift centroids from the cutout frame into CCD coordinates. This re-derives the cutout
        # origin, including the nearest-pixel rounding offset relative to the window edge.
        for (aperture_name, _), table in zip(
            LIGHT_CURVE_APERTURES, aperture_photometry_data, strict=False
        ):
            table[f"{aperture_name}_aperture_centroid_x"] += (
                source.ccd_x + nearest_pixel_x[i] - star_x
            ) * u.pixel
            table[f"{aperture_name}_aperture_centroid_y"] += (
                source.ccd_y + nearest_pixel_y[i] - star_y
            ) * u.pixel

        window = decontaminated_cutout.window
        window_is_complete = window.shape == (LIGHT_CURVE_CUTOUT_SIZE, LIGHT_CURVE_CUTOUT_SIZE)
        psf_photometry_data = get_normalized_psf_photometry(
            light_curve_cutout,
            decontaminated_cutout.target_model,
            # The target model's sum over its whole footprint, not only the cutout around it. No
            # fit is attempted in a clipped window (as in the original TGLC package); the bounds
            # above already keep such targets out.
            get_template_total(
                source.gaia["tess_flux_ratio"].data[i] * epsf.footprint_flux(*star_positions[i])
            )
            if window_is_complete
            else np.nan,
            normalization_quality_flags,
            source.gaia["tess_mag"][i],
            exposure_time,
            # Bad pixels and leftover contamination are left out of every cadence; saturated
            # pixels and their neighbours out of the cadences they are saturated in.
            pixel_mask=get_ring_outlier_mask(light_curve_cutout)
            | bad_pixels[window.bottom : window.top, window.left : window.right]
            | get_unusable_pixel_mask_for_window(source.flux, window, psf_fit_saturation_level),
        )

        # Background light curve is the background level at the star's location
        background_light_curve = model_background[:, nearest_pixel_y[i], nearest_pixel_x[i]]
        background_quality_flags = get_background_outlier_mask(background_light_curve)

        target_ccd_x = star_positions[i][0] + source.ccd_x
        target_ccd_y = star_positions[i][1] + source.ccd_y

        light_curve_meta = LightCurveMetadata(
            tic_id=tic_id,
            orbit=source.orbit,
            sector=source.sector,
            camera=source.camera,
            ccd=source.ccd,
            cutout_x=source.cutout_x,
            cutout_y=source.cutout_y,
            ccd_x=target_ccd_x,
            ccd_y=target_ccd_y,
            sky_coord=sky_coord,
            tess_magnitude=source.gaia["tess_mag"][i],
            exposure_time=exposure_time,
            primary_aperture_local_background=aperture_photometry_data[0].meta[
                "primary_aperture_local_background"
            ],
            small_aperture_local_background=aperture_photometry_data[1].meta[
                "small_aperture_local_background"
            ],
            large_aperture_local_background=aperture_photometry_data[2].meta[
                "large_aperture_local_background"
            ],
            primary_aperture_flux_portion=aperture_photometry_data[0].meta[
                "primary_aperture_flux_portion"
            ],
            small_aperture_flux_portion=aperture_photometry_data[1].meta[
                "small_aperture_flux_portion"
            ],
            large_aperture_flux_portion=aperture_photometry_data[2].meta[
                "large_aperture_flux_portion"
            ],
            psf_local_background=psf_photometry_data.meta["psf_local_background"],
        )

        base_light_curve = QTable(
            {
                "time": time_btjd,
                "cadence": source.cadence,
                # Use 2 for background quality flags to avoid conflicting with QLP quality flags
                "quality_flag": background_quality_flags.astype(int) * 2,
                "background_flux": background_light_curve,
            }
        )

        light_curve = LightCurve(
            hstack([*aperture_photometry_data, psf_photometry_data, base_light_curve]),
            meta=light_curve_meta,
        )
        yield light_curve
