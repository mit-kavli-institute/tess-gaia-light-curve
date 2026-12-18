"""Tests for `tglc.aperture_light_curve`: the light curve classes and the HDF5 layout they write."""

from pathlib import Path

from astropy.stats import mad_std
import astropy.units as u
import h5py
import numpy as np
import pytest

from tglc.aperture_light_curve import ApertureLightCurve, LightCurve, LightCurveMetadata
from tglc.light_curve import generate_light_curves

from .synthetic_data import make_synthetic_cutout_and_peaked_epsf


@pytest.fixture
def written_light_curve(tmp_path: Path, fake_spacecraft_position) -> tuple[LightCurve, Path]:
    """A synthetic light curve and the HDF5 file `write_hdf5` produced for it."""
    cutout, epsf = make_synthetic_cutout_and_peaked_epsf()  # 12x12, 5 cadences, 4 stars
    light_curve = next(generate_light_curves(cutout, epsf, Path("/nonexistent")))
    output_file = tmp_path / "light_curve.h5"
    light_curve.write_hdf5(output_file)
    return light_curve, output_file


def _assert_dataset(dataset: h5py.Dataset, expected: np.ndarray, dtype: type):
    assert dataset.dtype == dtype
    np.testing.assert_array_equal(dataset[:], np.asarray(expected).astype(dtype))


def _assert_attributes_include(attrs: h5py.AttributeManager, expected: dict):
    """Check the expected attributes are present with the expected values, allowing others."""
    assert {name: attrs[name] for name in expected if name in attrs} == expected


def test_write_hdf5_attributes(written_light_curve):
    light_curve, output_file = written_light_curve
    meta = light_curve.meta

    with h5py.File(output_file) as file:
        _assert_attributes_include(
            file.attrs,
            {
                "TIC ID": meta["tic_id"],
                "Orbit": meta["orbit"],
                "Sector": meta["sector"],
                "Camera": meta["camera"],
                "CCD": meta["ccd"],
                "RA": meta["sky_coord"].ra.deg,
                "Dec": meta["sky_coord"].dec.deg,
                "BJDoffset": 2457000.0,
                "TessMag": meta["tess_magnitude"],
            },
        )

        photometry_group = file["LightCurve"]["AperturePhotometry"]
        assert sorted(photometry_group) == ["LargeAperture", "PrimaryAperture", "SmallAperture"]
        for aperture_name, aperture_size in (("Primary", 3), ("Small", 1), ("Large", 5)):
            local_background = meta[f"{aperture_name.lower()}_aperture_local_background"]
            _assert_attributes_include(
                photometry_group[f"{aperture_name}Aperture"].attrs,
                {
                    "name": f"TGLCAperture{aperture_name}",
                    "description": f"{aperture_size}x{aperture_size} square",
                    "localbackground": local_background.to_value(u.electron),
                },
            )


def test_write_hdf5_datasets(written_light_curve):
    light_curve, output_file = written_light_curve
    n_cadences = len(light_curve)

    with h5py.File(output_file) as file:
        lc_group = file["LightCurve"]
        _assert_dataset(lc_group["BJD"], light_curve.time.tjd, np.float64)
        _assert_dataset(lc_group["Cadence"], light_curve["cadence"], np.int64)
        _assert_dataset(lc_group["QualityFlag"], light_curve["quality_flag"], np.int64)
        # The target's CCD position, repeated for every cadence
        _assert_dataset(lc_group["X"], np.full(n_cadences, light_curve.meta["ccd_x"]), np.float64)
        _assert_dataset(lc_group["Y"], np.full(n_cadences, light_curve.meta["ccd_y"]), np.float64)

        background_flux = light_curve["background_flux"]
        _assert_dataset(lc_group["Background"]["Value"], background_flux, np.float64)
        _assert_dataset(
            lc_group["Background"]["Error"],
            np.full(n_cadences, mad_std(background_flux)),
            np.float64,
        )

        for aperture_name in ("Primary", "Small", "Large"):
            aperture_group = lc_group["AperturePhotometry"][f"{aperture_name}Aperture"]
            column_prefix = f"{aperture_name.lower()}_aperture_"
            magnitude = light_curve[f"{column_prefix}magnitude"]
            _assert_dataset(aperture_group["RawMagnitude"], magnitude, np.float64)
            _assert_dataset(
                aperture_group["RawMagnitudeError"],
                np.full(n_cadences, mad_std(magnitude)),
                np.float32,
            )
            _assert_dataset(
                aperture_group["X"], light_curve[f"{column_prefix}centroid_x"].value, np.float32
            )
            _assert_dataset(
                aperture_group["Y"], light_curve[f"{column_prefix}centroid_y"].value, np.float32
            )


def test_write_hdf5_psf_photometry(written_light_curve):
    light_curve, output_file = written_light_curve
    assert light_curve.has_psf_photometry
    assert np.isfinite(light_curve["psf_magnitude"]).all()
    assert np.isfinite(light_curve["psf_magnitude_error"]).all()

    with h5py.File(output_file) as file:
        psf_group = file["LightCurve"]["PSFPhotometry"]
        assert sorted(psf_group) == ["RawMagnitude", "RawMagnitudeError"]
        _assert_attributes_include(
            psf_group.attrs,
            {
                "name": "TGLCPSF",
                "localbackground": light_curve.meta["psf_local_background"].to_value(u.electron),
                "fluxportion": 1.0,
            },
        )
        _assert_dataset(psf_group["RawMagnitude"], light_curve["psf_magnitude"], np.float64)
        # Unlike the apertures' constant error, this one is a measurement per cadence
        _assert_dataset(
            psf_group["RawMagnitudeError"], light_curve["psf_magnitude_error"], np.float32
        )
        assert len(set(psf_group["RawMagnitudeError"][:])) > 1

        # The scalars invert the normalization the same way they do for an aperture
        flux = (
            psf_group.attrs["fluxportion"]
            * file.attrs["ExposureTime"]
            * file.attrs["ZeroPointFlux"]
            * 10 ** (-0.4 * (psf_group["RawMagnitude"][:] - 10))
        )
        np.testing.assert_allclose(flux, light_curve["psf_flux"].to_value(u.electron), rtol=1e-12)


def test_light_curve_metadata_leaves_out_absent_methods(written_light_curve):
    light_curve, _ = written_light_curve
    required = {key: light_curve.meta[key] for key in LightCurve._required_metadata}

    bare = LightCurve(
        light_curve["time", "cadence", "quality_flag"], meta=LightCurveMetadata(**required)
    )

    assert sorted(bare.meta) == sorted(required)
    assert bare.aperture_names == []
    assert not bare.has_psf_photometry


@pytest.mark.parametrize(
    ("columns", "groups"),
    [
        ([], []),
        (["background_flux"], ["Background"]),
        (["psf_magnitude", "psf_magnitude_error"], ["PSFPhotometry"]),
        (
            ["small_aperture_magnitude", "small_aperture_centroid_x", "small_aperture_centroid_y"],
            ["AperturePhotometry"],
        ),
    ],
)
def test_write_hdf5_writes_only_the_photometry_present(
    written_light_curve, tmp_path, columns, groups
):
    full_light_curve, _ = written_light_curve
    light_curve = LightCurve(
        full_light_curve[["time", "cadence", "quality_flag", *columns]], meta=full_light_curve.meta
    )
    output_file = tmp_path / "partial.h5"

    light_curve.write_hdf5(output_file)

    with h5py.File(output_file) as file:
        lc_group = file["LightCurve"]
        assert sorted(lc_group) == sorted(["BJD", "Cadence", "QualityFlag", "X", "Y", *groups])
        if "AperturePhotometry" in groups:
            assert list(lc_group["AperturePhotometry"]) == ["SmallAperture"]


@pytest.mark.parametrize(
    ("columns", "dropped_metadata", "message"),
    [
        (["psf_magnitude"], None, "PSF photometry without psf_magnitude_error"),
        (
            ["psf_magnitude", "psf_magnitude_error"],
            "psf_local_background",
            "PSF photometry without psf_local_background",
        ),
        (
            ["large_aperture_magnitude", "large_aperture_centroid_x"],
            None,
            "large aperture photometry without large_aperture_centroid_y",
        ),
    ],
)
def test_write_hdf5_rejects_incomplete_photometry(
    written_light_curve, tmp_path, columns, dropped_metadata, message
):
    full_light_curve, _ = written_light_curve
    meta = {key: value for key, value in full_light_curve.meta.items() if key != dropped_metadata}
    light_curve = LightCurve(
        full_light_curve[["time", "cadence", "quality_flag", *columns]], meta=meta
    )

    with pytest.raises(ValueError, match=message):
        light_curve.write_hdf5(tmp_path / "incomplete.h5")
    assert not (tmp_path / "incomplete.h5").exists()


def test_light_curve_requires_cadence_and_quality_flag(written_light_curve):
    light_curve, _ = written_light_curve

    with pytest.raises(ValueError, match="Missing required columns for light curve: quality_flag"):
        LightCurve(light_curve["time", "cadence"], meta=light_curve.meta)
    with pytest.raises(ValueError, match="Missing required metadata for light curve: tic_id"):
        LightCurve(
            light_curve["time", "cadence", "quality_flag"],
            meta={key: value for key, value in light_curve.meta.items() if key != "tic_id"},
        )


def test_write_hdf5_requires_metadata(written_light_curve, tmp_path):
    light_curve, _ = written_light_curve
    # Selecting columns builds the instance before attaching metadata, so none is a valid state
    without_metadata = light_curve["time", "cadence", "quality_flag"]
    without_metadata.meta.clear()

    with pytest.raises(ValueError, match="Missing required metadata for light curve: tic_id"):
        without_metadata.write_hdf5(tmp_path / "no_metadata.h5")
    assert not (tmp_path / "no_metadata.h5").exists()


def test_aperture_light_curve_requires_all_apertures(written_light_curve):
    light_curve, _ = written_light_curve

    assert isinstance(ApertureLightCurve(light_curve, meta=light_curve.meta), LightCurve)
    without_small = light_curve[[name for name in light_curve.colnames if "small" not in name]]
    with pytest.raises(ValueError, match="for aperture light curve: small_aperture_magnitude"):
        ApertureLightCurve(without_small, meta=light_curve.meta)
    with pytest.raises(ValueError, match="for aperture light curve: large_aperture_flux_portion"):
        ApertureLightCurve(
            light_curve,
            meta={k: v for k, v in light_curve.meta.items() if k != "large_aperture_flux_portion"},
        )


def test_light_curve_can_be_sliced(written_light_curve):
    light_curve, _ = written_light_curve

    sliced = light_curve[1:4]

    assert isinstance(sliced, LightCurve)
    np.testing.assert_array_equal(sliced["cadence"], light_curve["cadence"][1:4])
    assert sliced.meta["tic_id"] == light_curve.meta["tic_id"]
