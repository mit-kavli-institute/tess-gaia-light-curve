"""Light curve classes.

:class:`LightCurve` holds the time series extracted for one target. Photometry from any method is
optional: the three square apertures of `LIGHT_CURVE_APERTURES` and the PSF fit of
`tglc.photometry.psf` are each written to the HDF5 file when their columns are present.
:class:`ApertureLightCurve` is a light curve that is guaranteed to have all three apertures.
"""

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.stats import mad_std
from astropy.timeseries import TimeSeries
import h5py
import numpy as np

from tglc.utils.constants import TESS_ZERO_POINT_FLUX, TESSJD


LIGHT_CURVE_APERTURES = (("primary", 3), ("small", 1), ("large", 5))
"""(name, side length) of the square apertures extracted for every light curve."""


@dataclass
class LightCurveMetadata:
    """
    Metadata for a light curve.

    The fields describing a photometry method are `None` for a light curve without that method.
    """

    tic_id: int
    """TIC ID of light curve target star."""

    orbit: int
    """Orbit containing light curve data."""

    sector: int
    """Sector containing light curve data."""

    camera: int
    """Camera containing target star."""

    ccd: int
    """CCD containing target star."""

    cutout_x: int
    """Grid index along x of the FFI cutout the light curve was extracted from."""

    cutout_y: int
    """Grid index along y of the FFI cutout the light curve was extracted from."""

    ccd_x: float
    """X coordinate on CCD of target star (projected from Gaia coordinates)."""

    ccd_y: float
    """Y coordinate on CCD of target star (projected from Gaia coordinates)."""

    sky_coord: SkyCoord
    """Sky coordinates of target star from the Gaia."""

    tess_magnitude: float
    """Brightness of target star in TESS magnitude."""

    exposure_time: u.Quantity["time"]  # noqa: F821
    """"Exposure time of light curve data points."""

    primary_aperture_local_background: u.Quantity[u.electron] | None = None
    """Local background level in primary aperture, subtracted to bring flux median to expect level.
    """

    small_aperture_local_background: u.Quantity[u.electron] | None = None
    """Local background level in small aperture, subtracted to bring flux median to expect level."""

    large_aperture_local_background: u.Quantity[u.electron] | None = None
    """Local background level in large aperture, subtracted to bring flux median to expect level."""

    primary_aperture_flux_portion: float | None = None
    """Portion of the target's flux in the primary aperture, used to convert flux to magnitude."""

    small_aperture_flux_portion: float | None = None
    """Portion of the target's flux in the small aperture, used to convert flux to magnitude."""

    large_aperture_flux_portion: float | None = None
    """Portion of the target's flux in the large aperture, used to convert flux to magnitude."""

    psf_local_background: u.Quantity[u.electron] | None = None
    """Offset subtracted from the PSF-fit flux to bring its median to the expected level."""


ApertureLightCurveMetadata = LightCurveMetadata
"""Former name of :class:`LightCurveMetadata`."""

_APERTURE_METADATA = [
    f"{aperture_name}_aperture_{key}"
    for aperture_name, _ in LIGHT_CURVE_APERTURES
    for key in ["local_background", "flux_portion"]
]
_OPTIONAL_METADATA = [*_APERTURE_METADATA, "psf_local_background"]

PSF_PHOTOMETRY_COLUMNS = ("psf_magnitude", "psf_magnitude_error")
"""Columns a light curve needs for its PSF photometry to be written."""


class LightCurve(TimeSeries):
    """
    Light curve of one target, with photometry from any of the available methods.

    Only the `cadence` and `quality_flag` columns (and the `time` column of every `TimeSeries`)
    are required. Aperture photometry is held in `{aperture}_aperture_magnitude`,
    `{aperture}_aperture_centroid_x` and `{aperture}_aperture_centroid_y` columns for the
    apertures of `LIGHT_CURVE_APERTURES`, and PSF photometry in `psf_magnitude` and
    `psf_magnitude_error` columns; see :attr:`aperture_names` and :attr:`has_psf_photometry`.
    """

    _unordered_required_columns = ("cadence", "quality_flag")
    _required_metadata = tuple(
        field.name for field in fields(LightCurveMetadata) if field.name not in _OPTIONAL_METADATA
    )

    def __init__(self, *args, meta: LightCurveMetadata | Any = None, **kwargs):
        if isinstance(meta, LightCurveMetadata):
            # Fields of the methods the light curve doesn't have are left out
            meta = {
                key: value
                for key, value in asdict(meta).items()
                if not (key in _OPTIONAL_METADATA and value is None)
            }
        super().__init__(*args, meta=meta, **kwargs)

        # Astropy makes an empty instance before filling it in when slicing or copying; like
        # `TimeSeries` with its own required columns, don't hold that to the requirements.
        if len(self.colnames) == 0:
            return

        missing_columns = [
            name for name in self._unordered_required_columns if name not in self.colnames
        ]
        if missing_columns:
            raise ValueError(
                f"Missing required columns for {self._description}: {', '.join(missing_columns)}"
            )

        # Astropy also builds instances from columns alone and attaches the metadata afterwards
        # (e.g. when selecting columns), so metadata is checked here only if any was given.
        # `write_hdf5` checks it again.
        if self.meta:
            self._check_required_metadata()

    _description = "light curve"

    def _check_required_metadata(self) -> None:
        missing_metadata = [key for key in self._required_metadata if key not in self.meta]
        if missing_metadata:
            raise ValueError(
                f"Missing required metadata for {self._description}: {', '.join(missing_metadata)}"
            )

    @property
    def aperture_names(self) -> list[str]:
        """Names of the apertures the light curve has photometry for (a magnitude column)."""
        return [
            aperture_name
            for aperture_name, _ in LIGHT_CURVE_APERTURES
            if f"{aperture_name}_aperture_magnitude" in self.colnames
        ]

    @property
    def has_psf_photometry(self) -> bool:
        """Whether the light curve has PSF photometry (a `psf_magnitude` column)."""
        return "psf_magnitude" in self.colnames

    def _require_for_writing(self, method: str, columns: list[str], metadata: list[str]) -> None:
        """Raise `ValueError` if a method's photometry is present but incomplete."""
        missing = [name for name in columns if name not in self.colnames] + [
            key for key in metadata if key not in self.meta
        ]
        if missing:
            raise ValueError(f"Can't write {method} photometry without {', '.join(missing)}")

    def write_hdf5(self, output_file: Path):
        """
        Write the light curve to an HDF5 file in the historical TGLC layout.

        The `LightCurve` group always holds `BJD`, `Cadence`, `X`, `Y` and `QualityFlag`. The rest
        is written for the data the light curve has:

        - `Background` (`Value`, `Error`), for a `background_flux` column.
        - `AperturePhotometry/{Name}Aperture` (`RawMagnitude`, `RawMagnitudeError`, `X`, `Y`), for
          each aperture in :attr:`aperture_names`. `RawMagnitudeError` is a single value repeated
          for every cadence, the scatter of the magnitudes.
        - `PSFPhotometry` (`RawMagnitude`, `RawMagnitudeError`), if the light curve
          :attr:`has_psf_photometry`. Here `RawMagnitudeError` is the per-cadence formal error of
          the fit. There are no centroids: the fit holds the target at its catalog position.

        Normalized magnitudes are stored as `RawMagnitude` (a legacy name). Timeless scalars make
        the additive normalization invertible:

        - `CutoutX`, `CutoutY` (file attributes): grid indices of the FFI cutout the light curve
          was extracted from, identifying the matching ePSF.
        - `ExposureTime` (file attribute): exposure time per cadence in seconds.
        - `ZeroPointFlux` (file attribute): flux in e-/s of a TESS magnitude 10 star used for the
          magnitude conversion.
        - `localbackground` (attribute of each photometry group): additive offset in electrons
          subtracted from the flux during normalization.
        - `fluxportion` (attribute of each photometry group): portion of the target's flux the
          photometry counts; 1 for PSF photometry.

        The un-normalized flux in electrons is then recovered as::

            offset_flux = (
                fluxportion * ExposureTime * ZeroPointFlux * 10 ** (-0.4 * (RawMagnitude - 10))
            )
            raw_flux = offset_flux + localbackground

        except for cadences where the normalized flux was non-positive (stored as NaN). The
        multiplicative ePSF throughput is time-dependent and is not stored; recompute it with
        `tglc.epsf_throughput.EPSFThroughput` for the aperture fluxes. The PSF flux already has
        it divided out (see `tglc.photometry.psf`).

        Raises
        ------
        ValueError
            If the light curve lacks required metadata, or has some but not all of the columns and
            metadata of a photometry method.
        """
        self._check_required_metadata()
        aperture_names = self.aperture_names
        for aperture_name in aperture_names:
            self._require_for_writing(
                f"{aperture_name} aperture",
                [f"{aperture_name}_aperture_centroid_{axis}" for axis in "xy"],
                [f"{aperture_name}_aperture_{key}" for key in ["local_background", "flux_portion"]],
            )
        if self.has_psf_photometry:
            self._require_for_writing("PSF", list(PSF_PHOTOMETRY_COLUMNS), ["psf_local_background"])

        with h5py.File(output_file, "w") as file:
            file.attrs["TIC ID"] = self.meta["tic_id"]
            file.attrs["Orbit"] = self.meta["orbit"]
            file.attrs["Sector"] = self.meta["sector"]
            file.attrs["Camera"] = self.meta["camera"]
            file.attrs["CCD"] = self.meta["ccd"]
            file.attrs["RA"] = self.meta["sky_coord"].ra.deg
            file.attrs["Dec"] = self.meta["sky_coord"].dec.deg
            file.attrs["BJDoffset"] = TESSJD.epoch_val.to(u.day)
            file.attrs["TessMag"] = self.meta["tess_magnitude"]
            file.attrs["CutoutX"] = self.meta["cutout_x"]
            file.attrs["CutoutY"] = self.meta["cutout_y"]
            file.attrs["ExposureTime"] = self.meta["exposure_time"].to_value(u.second)
            file.attrs["ZeroPointFlux"] = TESS_ZERO_POINT_FLUX.to_value(u.electron / u.second)

            lc_group = file.create_group("LightCurve")
            lc_group.create_dataset("BJD", data=self.time.tjd, dtype=np.float64)
            lc_group.create_dataset("Cadence", data=self["cadence"], dtype=np.int64)
            # Constant columns are built with `np.full(n_cadences, ...)` rather than `np.full_like`
            # on a table column: numpy fills a `Time` column one element at a time.
            n_cadences = len(self)
            for name, meta_key in (("X", "ccd_x"), ("Y", "ccd_y")):
                lc_group.create_dataset(
                    name, data=np.full(n_cadences, self.meta[meta_key]), dtype=np.float64
                )
            lc_group.create_dataset("QualityFlag", data=self["quality_flag"], dtype=np.int64)

            if "background_flux" in self.colnames:
                background_group = lc_group.create_group("Background")
                background_group.create_dataset(
                    "Value", data=self["background_flux"], dtype=np.float64
                )
                background_group.create_dataset(
                    "Error",
                    data=np.full(n_cadences, mad_std(self["background_flux"])),
                    dtype=np.float64,
                )

            if aperture_names:
                photometry_group = lc_group.create_group("AperturePhotometry")
            for name, aperture_size in LIGHT_CURVE_APERTURES:
                if name not in aperture_names:
                    continue
                aperture_name = name.capitalize()
                aperture_group = photometry_group.create_group(f"{aperture_name}Aperture")
                aperture_group.attrs["name"] = f"TGLCAperture{aperture_name}"
                aperture_group.attrs["description"] = f"{aperture_size}x{aperture_size} square"
                aperture_group.attrs["localbackground"] = u.Quantity(
                    self.meta[f"{aperture_name.lower()}_aperture_local_background"], u.electron
                ).value
                aperture_group.attrs["fluxportion"] = self.meta[
                    f"{aperture_name.lower()}_aperture_flux_portion"
                ]

                aperture_data = self[f"{aperture_name.lower()}_aperture_magnitude"]
                aperture_group.create_dataset("RawMagnitude", data=aperture_data, dtype=np.float64)
                aperture_group.create_dataset(
                    "RawMagnitudeError",
                    data=np.full(n_cadences, mad_std(aperture_data)),
                    dtype="f",
                )
                aperture_group.create_dataset(
                    "X", data=self[f"{aperture_name.lower()}_aperture_centroid_x"], dtype="f"
                )
                aperture_group.create_dataset(
                    "Y", data=self[f"{aperture_name.lower()}_aperture_centroid_y"], dtype="f"
                )

            if self.has_psf_photometry:
                psf_group = lc_group.create_group("PSFPhotometry")
                psf_group.attrs["name"] = "TGLCPSF"
                psf_group.attrs["description"] = "ePSF fit with a background plane"
                psf_group.attrs["localbackground"] = u.Quantity(
                    self.meta["psf_local_background"], u.electron
                ).value
                # The fitted flux counts the whole star
                psf_group.attrs["fluxportion"] = 1.0
                psf_group.create_dataset(
                    "RawMagnitude", data=self["psf_magnitude"], dtype=np.float64
                )
                psf_group.create_dataset(
                    "RawMagnitudeError", data=self["psf_magnitude_error"], dtype="f"
                )


class ApertureLightCurve(LightCurve):
    """Light curve that is guaranteed to have background flux and all three apertures."""

    _unordered_required_columns = (
        *LightCurve._unordered_required_columns,
        "background_flux",
        *(
            f"{aperture_name}_aperture_{data_name}"
            for aperture_name, _ in LIGHT_CURVE_APERTURES
            for data_name in ["magnitude", "centroid_x", "centroid_y"]
        ),
    )
    _required_metadata = (*LightCurve._required_metadata, *_APERTURE_METADATA)
    _description = "aperture light curve"
