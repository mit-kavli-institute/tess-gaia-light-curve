"""Tests for the `tglc epsfs` script (`tglc.scripts.epsfs`)."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from tglc.epsf import EPSF
from tglc.io import write_cutout_fits
from tglc.scripts.epsfs import make_epsfs_main, read_source_and_fit_and_save_epsf

from .synthetic_data import make_synthetic_cutout


ORBIT = 185  # make_synthetic_cutout's orbit
N_CADENCES = 6
SCATTERED_LIGHT_CADENCES = (1, 2, 4)


def _make_source_tree(tmp_path: Path, scattered_light_cutouts: tuple[str, ...]) -> Path:
    """
    Build a Manifest-shaped orbit directory with cutouts 0_0 and 0_1.

    Cutouts named in `scattered_light_cutouts` get a negative median flux in
    `SCATTERED_LIGHT_CADENCES`. Returns the CCD directory.
    """
    ccd_directory = tmp_path / f"orbit-{ORBIT}" / "ffi" / "cam1" / "ccd1"
    source_directory = ccd_directory / "source"
    source_directory.mkdir(parents=True)
    for name in ("0_0", "0_1"):
        cutout = make_synthetic_cutout(n_cadences=N_CADENCES)
        if name in scattered_light_cutouts:
            cutout.flux[list(SCATTERED_LIGHT_CADENCES)] -= 500.0
        write_cutout_fits(cutout, source_directory / f"source_{name}.fits")
    return ccd_directory


def _epsf_args(tmp_path: Path, **overrides) -> argparse.Namespace:
    settings = {
        "tglc_data_dir": tmp_path,
        "orbit": ORBIT,
        "ccd": [(1, 1)],
        "cutout": None,
        "nprocs": 1,
        "replace": False,
        "psf_size": 3,
        "oversample": 1,
        "edge_compression_factor": 1e-4,
        "uncertainty_power": 1.4,
        "no_gpu": True,
        "timing_file": None,
    }
    settings.update(overrides)
    return argparse.Namespace(**settings)


def _fit_and_save(source_file: Path, epsf_file: Path, replace: bool = False):
    return read_source_and_fit_and_save_epsf(
        (source_file, epsf_file),
        replace=replace,
        psf_size=3,
        oversample_factor=1,
        edge_compression_factor=1e-4,
        flux_uncertainty_power=1.4,
        use_gpu=False,
    )


def test_read_source_and_fit_and_save_epsf_returns_unfit_cadence_summary(tmp_path: Path):
    ccd_directory = _make_source_tree(tmp_path, scattered_light_cutouts=("0_1",))
    epsf_file = tmp_path / "epsf_0_1.fits"

    summary, _ = _fit_and_save(ccd_directory / "source" / "source_0_1.fits", epsf_file)

    assert summary == ("source_0_1.fits", 3, N_CADENCES, 1, 4)
    failed = np.nonzero(EPSF.from_fits(epsf_file).failed_cadence_mask)[0]
    assert tuple(failed) == SCATTERED_LIGHT_CADENCES


def test_read_source_and_fit_and_save_epsf_summary_when_all_cadences_fit(tmp_path: Path):
    ccd_directory = _make_source_tree(tmp_path, scattered_light_cutouts=())
    epsf_file = tmp_path / "epsf_0_0.fits"

    summary, _ = _fit_and_save(ccd_directory / "source" / "source_0_0.fits", epsf_file)

    assert summary == ("source_0_0.fits", 0, N_CADENCES, -1, -1)


def test_read_source_and_fit_and_save_epsf_returns_none_for_existing_file(tmp_path: Path):
    ccd_directory = _make_source_tree(tmp_path, scattered_light_cutouts=())
    source_file = ccd_directory / "source" / "source_0_0.fits"
    epsf_file = tmp_path / "epsf_0_0.fits"
    _fit_and_save(source_file, epsf_file)

    assert _fit_and_save(source_file, epsf_file) is None
    assert _fit_and_save(source_file, epsf_file, replace=True) is not None


def test_make_epsfs_main_logs_unfit_cadences(tmp_path: Path, caplog):
    ccd_directory = _make_source_tree(tmp_path, scattered_light_cutouts=("0_1",))

    with caplog.at_level(logging.INFO, logger="tglc.scripts.epsfs"):
        make_epsfs_main(_epsf_args(tmp_path))

    assert sorted(file.name for file in (ccd_directory / "epsf").glob("*.fits")) == [
        "epsf_0_0.fits",
        "epsf_0_1.fits",
    ]
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "source_0_1.fits: 3 of 6 cadences have no ePSF fit" in warnings[0]
    assert "cadence indices 1-4" in warnings[0]
    assert "ePSFs for 1-1: 3 cadences without a fit across 1 of 2 cutouts" in caplog.text


def test_make_epsfs_main_is_quiet_when_all_cadences_fit(tmp_path: Path, caplog):
    _make_source_tree(tmp_path, scattered_light_cutouts=())

    with caplog.at_level(logging.INFO, logger="tglc.scripts.epsfs"):
        make_epsfs_main(_epsf_args(tmp_path))

    assert "no ePSF fit" not in caplog.text
    assert "without a fit" not in caplog.text


EPSF_FIT_STAGES = {"read", "design_matrix", "median", "mask", "assemble", "qr", "svd", "write"}


def test_read_source_and_fit_and_save_epsf_returns_timing(tmp_path: Path):
    ccd_directory = _make_source_tree(tmp_path, scattered_light_cutouts=("0_1",))
    source_file = ccd_directory / "source" / "source_0_1.fits"
    epsf_file = tmp_path / "epsf_0_1.fits"

    _, timing = _fit_and_save(source_file, epsf_file)

    assert (timing.step, timing.name, timing.device) == ("epsfs", "source_0_1.fits", "cpu")
    assert set(timing.stage_seconds) == EPSF_FIT_STAGES
    assert all(seconds >= 0 for seconds in timing.stage_seconds.values())
    assert timing.total_seconds >= sum(timing.stage_seconds.values())
    assert timing.io_seconds == timing.stage_seconds["read"] + timing.stage_seconds["write"]
    # The median of every cadence is checked; only the 3 without scattered light are fit
    fit_cadences = N_CADENCES - len(SCATTERED_LIGHT_CADENCES)
    assert timing.stage_calls == {
        "read": 1,
        "design_matrix": 1,
        "median": N_CADENCES,
        "mask": fit_cadences,
        "assemble": fit_cadences,
        "qr": fit_cadences,
        "svd": fit_cadences,
        "write": 1,
    }
    assert (timing.cadences, timing.products) == (N_CADENCES, fit_cadences)
    assert timing.bytes_read == source_file.stat().st_size
    assert timing.bytes_written == epsf_file.stat().st_size


def test_make_epsfs_main_logs_timing_summary(tmp_path: Path, caplog):
    _make_source_tree(tmp_path, scattered_light_cutouts=())

    with caplog.at_level(logging.INFO, logger="tglc.scripts.epsfs"):
        make_epsfs_main(_epsf_args(tmp_path))

    assert "Timing of ePSF fits for 1-1: 2 cutouts" in caplog.text
    assert "compute " in caplog.text
    assert "I/O " in caplog.text
    assert not (tmp_path / "timing.jsonl").exists()


def test_make_epsfs_main_logs_no_timing_when_nothing_is_fit(tmp_path: Path, caplog):
    _make_source_tree(tmp_path, scattered_light_cutouts=())
    make_epsfs_main(_epsf_args(tmp_path))
    caplog.clear()

    with caplog.at_level(logging.INFO, logger="tglc.scripts.epsfs"):
        make_epsfs_main(_epsf_args(tmp_path))  # every ePSF file exists already

    assert "Timing of ePSF fits" not in caplog.text


def test_make_epsfs_main_appends_to_timing_file(tmp_path: Path):
    _make_source_tree(tmp_path, scattered_light_cutouts=())
    timing_file = tmp_path / "timing.jsonl"

    make_epsfs_main(_epsf_args(tmp_path, timing_file=timing_file))
    make_epsfs_main(_epsf_args(tmp_path, timing_file=timing_file, replace=True))

    rows = [json.loads(line) for line in timing_file.read_text().splitlines()]
    assert sorted(row["name"] for row in rows) == sorted(["source_0_0.fits", "source_0_1.fits"] * 2)
    assert all(row["step"] == "epsfs" for row in rows)
    assert all(set(row["stage_seconds"]) == EPSF_FIT_STAGES for row in rows)


def test_timing_does_not_change_the_epsf(tmp_path: Path):
    from tglc.utils.timing import StageTimer

    cutout = make_synthetic_cutout(n_cadences=N_CADENCES)
    settings = {
        "psf_size": 3,
        "oversample": 1,
        "edge_compression_factor": 1e-4,
        "flux_uncertainty_power": 1.4,
        "use_gpu": False,
    }

    timed = EPSF.from_cutout_fit(cutout, timer=StageTimer(), **settings)
    untimed = EPSF.from_cutout_fit(cutout, **settings)

    np.testing.assert_array_equal(timed.array, untimed.array)
