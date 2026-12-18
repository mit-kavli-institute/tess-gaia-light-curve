"""Per-cadence pixel masks for fits to observed images.

Follows `tglc/pixel_quality.py` of the original TGLC package. Both the ePSF fit (`tglc.epsf`) and
PSF photometry (`tglc.photometry.psf`) leave these pixels out, cadence by cadence.
"""

from astropy import units as u
import numpy as np


FIT_SATURATION_RATE = 80_000 * u.electron / u.second
"""
Rate at or above which a pixel is left out of fits as saturated: the default of the original TGLC
package, 80% of the saturation level of 200,000 e- per 2 second integration given in the TESS
Instrument Handbook, p. 37. Multiply by a cutout's exposure time for the level in its images.
"""

FIT_SATURATION_DILATION = 1
"""Pixels around a saturated pixel that are left out of fits with it."""


def get_fit_saturation_level(exposure_time_seconds: float) -> float:
    """Level in electrons at which a pixel of an image with this exposure time is saturated."""
    return FIT_SATURATION_RATE.to_value(u.electron / u.second) * exposure_time_seconds


def _grow_by_one_pixel(mask):
    """Add to a mask the pixels sharing an edge with a masked pixel, within each image."""
    grown = mask.copy()
    grown[..., 1:, :] |= mask[..., :-1, :]
    grown[..., :-1, :] |= mask[..., 1:, :]
    grown[..., :, 1:] |= mask[..., :, :-1]
    grown[..., :, :-1] |= mask[..., :, 1:]
    return grown


def get_unusable_pixel_mask(
    raw_images,
    saturation_level: float | None,
    saturation_dilation: int = FIT_SATURATION_DILATION,
):
    """
    Flag, cadence by cadence, the pixels of observed images that a fit should leave out.

    Follows `build_pixel_mask` of the original TGLC package. A pixel is unusable in a cadence if
    it is not finite, exactly zero, or saturated (finite and at or above `saturation_level`), or
    if it is within `saturation_dilation` steps of a saturated pixel, counting steps between
    pixels that share an edge. Saturation never spreads from one cadence to another.

    Only the immediate neighbours of saturated pixels are dropped by default. Longer bleed trails
    are not: this keeps a fit away from a saturated star's worst pixels, and is not a claim that
    the star's photometry is recovered.

    Works on numpy or cupy arrays.

    Parameters
    ----------
    raw_images : array
        Image `(height, width)` or time series of images `(t, height, width)` as observed (not
        decontaminated). To get the mask of a window of a larger image, include
        `saturation_dilation` more pixels on each side where the image has them and crop the
        result: saturated pixels just outside the window then count.
    saturation_level : float | None
        Saturation level in the units of the images; see :func:`get_fit_saturation_level`. `None`
        turns the saturation check off.
    saturation_dilation : int
        Steps around a saturated pixel to flag with it.

    Returns
    -------
    unusable : array[bool]
        Mask with the shape of `raw_images`.
    """
    finite = np.isfinite(raw_images)
    unusable = ~finite | (raw_images == 0)
    if saturation_level is None:
        return unusable
    # Infinite pixels are unusable but, as in the original package, don't count as saturated.
    saturated = finite & (raw_images >= saturation_level)
    if saturation_dilation and saturated.any():
        for _ in range(saturation_dilation):
            saturated = _grow_by_one_pixel(saturated)
    return unusable | saturated
