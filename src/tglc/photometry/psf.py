"""PSF photometry for TGLC light curves.

The target's flux is measured by fitting its per-cadence ePSF model to the decontaminated cutout
around it, instead of summing an aperture. For each cadence the cutout is modeled as::

    cutout(t) = flux(t) * template(t) / template_total  +  bx * x  +  by * y  +  c

where `template(t)` is the target-only ePSF model for that cadence, `template_total` is a single
number per target (the time-median of the model's sum over the whole PSF footprint), and the plane
`bx * x + by * y + c` absorbs whatever background the field model left behind. This is the fit of
`fit_lc` in the original TGLC package.

**The PSF flux has the ePSF throughput divided out.** `template(t)` is not renormalized per
cadence: its sum follows the fitted ePSF's integrated response, which changes with time. A constant
star whose image brightens and dims with that response is fit with a constant flux. Writing
`S(t)` for the model's footprint sum, the fit returns `flux(t) = F(t) * template_total / S(t)`
for a star delivering `F(t)` electrons. Aperture fluxes are plain pixel sums and keep the response
in them, so the two are in different frames: `tglc.epsf_throughput.EPSFThroughput` puts aperture
flux into the frame the PSF flux is already in, and must not be applied to PSF flux.

Only the template column of the fit changes with time, so the plane is projected out of the
template and the data once per target and every cadence is then solved by a single dot product.
The result is the ordinary least-squares solution of the four-parameter fit.

As with aperture photometry, the steps are exposed as functions on plain numpy arrays, and
:func:`get_normalized_psf_photometry` composes them into the pipeline's product.
"""

import warnings

from astropy import units as u
from astropy.table import QTable
import numpy as np

from tglc.photometry.aperture import (
    get_expected_total_flux,
    get_local_background,
    normalize_aperture_flux,
)
from tglc.utils.constants import TESS_PIXEL_SATURATION_LEVEL, convert_tess_flux_to_tess_magnitude


N_PSF_FIT_PARAMETERS = 4
"""Parameters of the per-cadence fit: the target flux and a three-parameter background plane."""

UNCONSTRAINED_TEMPLATE_TOLERANCE = 1e-20
"""
Smallest share of a template's squared norm that must lie outside the background plane for the
fit to constrain a flux. Rounding leaves about 1e-32 of a template that lies inside the plane.
"""

MAGNITUDE_PER_RELATIVE_FLUX = 2.5 / np.log(10)
"""Magnitude error per unit of relative flux error."""


def get_background_plane_basis(shape: tuple[int, int]) -> np.ndarray:
    """
    Columns of the background plane fit alongside the target: x slope, y slope, and constant.

    Parameters
    ----------
    shape : tuple[int, int]
        Numpy-order `(height, width)` shape of the cutout.

    Returns
    -------
    basis : array
        `(height * width, 3)` array in the cutout's flattened row-major pixel order. The
        coordinates are centered on the cutout.
    """
    height, width = shape
    x, y = np.meshgrid(np.arange(width) - (width - 1) / 2, np.arange(height) - (height - 1) / 2)
    return np.stack((x.ravel(), y.ravel(), np.ones(height * width)), axis=1)


def get_ring_outlier_mask(images: np.ndarray) -> np.ndarray:
    """
    Flag pixels on the cutout's outer ring that hold flux the model didn't remove.

    The ring of the time-median decontaminated image should hold only the target's faint wings. A
    ring pixel more than one standard deviation of the ring away from the ring's median is taken
    to hold residual contamination and is left out of the fit, as in the original TGLC package.
    A one-sigma cut is deliberate: it typically drops several of the ring's pixels.

    Parameters
    ----------
    images : array
        3D `(t, height, width)` time series of decontaminated cutouts.

    Returns
    -------
    ring_outliers : array
        2D `(height, width)` boolean mask. Only ring pixels are ever flagged; ring pixels that are
        NaN in every cadence are not (they are excluded by the NaN they carry).
    """
    ring = np.ones(images.shape[1:], dtype=bool)
    ring[1:-1, 1:-1] = False
    with warnings.catch_warnings():
        # A pixel that is NaN in every cadence has a NaN median, which is handled below.
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        ring_flux = np.nanmedian(images[:, ring], axis=0)
    finite_ring_flux = ring_flux[np.isfinite(ring_flux)]
    outliers = np.zeros(ring.shape, dtype=bool)
    if finite_ring_flux.size:
        deviation = np.abs(ring_flux - np.median(finite_ring_flux))
        # NaN deviations compare False
        outliers[ring] = deviation > np.std(finite_ring_flux)
    return outliers


def get_template_total(template_footprint_sum: np.ndarray) -> float:
    """
    Time-median of the target model's sum over its whole PSF footprint.

    This is the one number the per-cadence templates are divided by; see the module docstring for
    what that normalization does to the fitted flux.

    The original TGLC package sums the per-pixel time-medians of the model instead. The two agree
    when the PSF's shape is constant and differ at second order in its variations; the median of
    the sums is used here because it costs one matrix-vector product per target.

    Parameters
    ----------
    template_footprint_sum : array
        1D `(t,)` sum of the target-only ePSF model over its full footprint in each cadence. NaN
        for cadences whose ePSF fit failed.

    Returns
    -------
    template_total : float
        NaN if no cadence has a finite sum.
    """
    finite = template_footprint_sum[np.isfinite(template_footprint_sum)]
    return float(np.median(finite)) if finite.size else np.nan


def fit_psf_flux(
    images: np.ndarray, templates: np.ndarray, pixel_mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit a flux-scaled template plus a background plane to each cadence of a cutout.

    Solves, independently for each cadence and by unweighted least squares over the unmasked
    pixels, `images[t] = flux[t] * templates[t] + bx * x + by * y + c`.

    Parameters
    ----------
    images : array
        3D `(t, height, width)` time series of decontaminated cutouts.
    templates : array
        3D `(t, height, width)` model of the target in each cadence, scaled so that the fitted
        coefficient is the flux wanted (see :func:`get_template_total`).
    pixel_mask : array[bool] | None
        2D `(height, width)` mask of pixels to leave out of the fit in every cadence. By default
        all pixels are used.

    Returns
    -------
    flux, flux_error : tuple[array, array]
        1D `(t,)` best-fit flux and its formal error, `sqrt(chi2 / dof / sum(t_perp**2))` with
        `t_perp` the template with the plane projected out, `chi2` the fit's sum of squared
        residuals, and `dof` the number of unmasked pixels minus the 4 fit parameters. The error
        is an estimate from each cadence's own residuals: it includes model misfit as well as
        noise, and with at most 21 degrees of freedom in a 5x5 cutout it scatters by 15-20% from
        cadence to cadence.

        A cadence is NaN in both if any unmasked pixel of its image or template is not finite, or
        if its template has no component outside the plane. Everything is NaN if fewer than 5
        pixels are unmasked.
    """
    n_cadences = images.shape[0]
    used = (
        np.ones(images.shape[1] * images.shape[2], dtype=bool)
        if pixel_mask is None
        else ~np.asarray(pixel_mask, dtype=bool).ravel()
    )
    degrees_of_freedom = np.count_nonzero(used) - N_PSF_FIT_PARAMETERS
    failed = np.full(n_cadences, np.nan)
    if degrees_of_freedom <= 0:
        return failed, failed.copy()

    plane, _ = np.linalg.qr(get_background_plane_basis(images.shape[1:])[used])
    data = images.reshape(n_cadences, -1)[:, used].astype(np.float64)
    template = templates.reshape(n_cadences, -1)[:, used].astype(np.float64)
    full_template_norm = np.einsum("tp,tp->t", template, template)
    data -= (data @ plane) @ plane.T
    template -= (template @ plane) @ plane.T

    template_norm = np.einsum("tp,tp->t", template, template)
    # A template inside the plane's span leaves only rounding error; it can't constrain a flux.
    constrained = template_norm > UNCONSTRAINED_TEMPLATE_TOLERANCE * full_template_norm
    template_norm = np.where(constrained, template_norm, np.nan)
    flux = np.einsum("tp,tp->t", template, data) / template_norm
    residual = data - flux[:, np.newaxis] * template
    chi2 = np.einsum("tp,tp->t", residual, residual)
    flux_error = np.sqrt(chi2 / degrees_of_freedom / template_norm)
    return flux, flux_error


def get_saturated_cadence_mask(raw_images: np.ndarray, exposure_time_seconds: float) -> np.ndarray:
    """
    Flag cadences in which any pixel of the target's cutout is saturated.

    Uses the same criterion as aperture photometry, per pixel: a pixel is saturated if its 2 second
    integrations would have reached the saturation level of 200,000 e- given in the TESS Instrument
    Handbook, p. 37. The original TGLC package instead masks saturated pixels and fits the rest;
    here the whole cadence is dropped, so the PSF flux of a saturated star is NaN.

    Parameters
    ----------
    raw_images : array
        3D `(t, height, width)` time series of cutouts as observed (not decontaminated), in
        electrons.
    exposure_time_seconds : float
        Exposure time per cadence in seconds.

    Returns
    -------
    is_saturated : array
        1D `(t,)` boolean array. NaN pixels are not saturated.
    """
    saturation_level = (
        TESS_PIXEL_SATURATION_LEVEL.to_value(u.electron) * exposure_time_seconds / 2.0
    )
    return (raw_images > saturation_level).any(axis=(1, 2))


def get_normalized_psf_photometry(
    images: np.ndarray,
    templates: np.ndarray,
    template_total: float,
    quality_flags: np.ndarray,
    tmag: float,
    exposure_time: u.Quantity,
    pixel_mask: np.ndarray | None = None,
    saturated_cadences: np.ndarray | None = None,
    column_name_prefix: str = "psf_",
) -> QTable:
    """
    Extract a normalized PSF-fit light curve from a time series of decontaminated cutouts.

    Fits the target's flux in each cadence (:func:`fit_psf_flux`), then normalizes it the way
    aperture photometry is normalized: a single offset is subtracted so that the good-cadence
    median lands on the flux expected from the target's TESS magnitude, and the offset is recorded
    as the local background. The PSF flux counts the whole star, so the expected flux is not
    scaled by a flux portion.

    See the module docstring for the frame the flux is in.

    Parameters
    ----------
    images : array
        3D `(t, height, width)` time series of decontaminated cutouts, in electrons.
    templates : array
        3D `(t, height, width)` target-only ePSF model in the cutout for each cadence.
    template_total : float
        Number the templates are divided by, from :func:`get_template_total`. If it is not
        positive and finite, no flux can be fit and every value is NaN.
    quality_flags : array_like[int]
        Quality flags for the cadences, where 0 indicates a good value.
    tmag : float
        TESS magnitude of target star.
    exposure_time : u.Quantity (time)
        Exposure time for each light curve value.
    pixel_mask : array[bool] | None
        2D `(height, width)` mask of pixels to leave out of the fit.
    saturated_cadences : array[bool] | None
        1D `(t,)` mask of cadences whose values are set to NaN, from
        :func:`get_saturated_cadence_mask`.
    column_name_prefix : str
        Prefix inserted into column names.

    Returns
    -------
    photometry_data : QTable
        Columns:
        - `"{column_name_prefix}flux"`: Normalized PSF flux in electrons
        - `"{column_name_prefix}flux_error"`: Formal error of the fitted flux in electrons
        - `"{column_name_prefix}magnitude"`: TESS magnitude of the normalized flux
        - `"{column_name_prefix}magnitude_error"`: Formal error of the magnitude

        Values are NaN where the fit failed, the cadence is saturated, or the normalized flux is
        not positive.

        Metadata:
        - `"{column_name_prefix}local_background"`: Offset in electrons subtracted during
          normalization. NaN (nothing subtracted) if there are no good cadences.
    """
    exposure_time_seconds = exposure_time.to_value(u.second)
    n_cadences = images.shape[0]

    if np.isfinite(template_total) and template_total > 0:
        flux, flux_error = fit_psf_flux(images, templates / template_total, pixel_mask)
    else:
        flux, flux_error = np.full(n_cadences, np.nan), np.full(n_cadences, np.nan)
    if saturated_cadences is not None:
        flux[saturated_cadences] = np.nan

    if np.isfinite(flux[np.asarray(quality_flags) == 0]).any():
        local_background = get_local_background(
            flux, np.asarray(quality_flags), get_expected_total_flux(tmag, exposure_time_seconds)
        )
    else:
        local_background = np.nan
    flux = normalize_aperture_flux(flux, local_background)
    flux_error[np.isnan(flux)] = np.nan

    return QTable(
        {
            f"{column_name_prefix}flux": flux * u.electron,
            f"{column_name_prefix}flux_error": flux_error * u.electron,
            f"{column_name_prefix}magnitude": convert_tess_flux_to_tess_magnitude(
                flux * u.electron / exposure_time
            ),
            f"{column_name_prefix}magnitude_error": MAGNITUDE_PER_RELATIVE_FLUX * flux_error / flux,
        },
        meta={f"{column_name_prefix}local_background": local_background * u.electron},
    )
