"""
Fit and save ePSFs for FFI cutouts.

Assumes `tglc cutouts` has already been run.
"""

import argparse
from functools import partial
import logging
import multiprocessing
from pathlib import Path
import re
import time

import numpy as np

from tglc.epsf import EPSF
from tglc.ffi import FFICutout
from tglc.io import read_cutout_fits
from tglc.utils._optional_deps import HAS_CUPY
from tglc.utils.manifest import Manifest
from tglc.utils.mapping import iterate_with_progress_bar, pool_map_if_multiprocessing
from tglc.utils.timing import (
    CutoutTiming,
    StageTimer,
    append_timing_records,
    get_gpu_synchronize,
    summarize_timings,
)


logger = logging.getLogger(__name__)


def read_source_and_fit_and_save_epsf(
    source_and_epsf_files: tuple[Path, Path],
    replace: bool,
    psf_size: int,
    oversample_factor: int,
    edge_compression_factor: float,
    flux_uncertainty_power: float,
    use_gpu: bool = True,
):
    """
    Read an :class:`FFICutout` FITS file, fit an ePSF for each of its cadences, and save the
    results.

    Designed for use with `multiprocessing.Pool.imap_unordered` and a `functools.partial`, so
    unpacks I/O file paths from first argument.

    Most arguments are passed to `fit_epsf_for_source`.

    Returns
    -------
    result : tuple[tuple[str, int, int, int, int], CutoutTiming] | None
        `None` if the ePSF file already exists and was not replaced. Otherwise two items, returned
        rather than logged so that the parent process can report them: log records from "spawn"
        pool workers are dropped.

        - `(source file name, cadences without a fit, total cadences, first unfit cadence index,
          last unfit cadence index)`, with both indices `-1` if every cadence was fit.
        - The timing of this cutout. Its stages are `"read"` and `"write"` (file I/O) and those of
          :func:`tglc.epsf.fit_epsf_for_source`.
    """
    source_file, epsf_output_file = source_and_epsf_files
    if not replace and epsf_output_file.is_file():
        logger.debug(f"ePSF file {epsf_output_file.resolve()} exists and will not be overwritten")
        return None
    timing = CutoutTiming(step="epsfs", name=source_file.name)
    start = time.perf_counter()
    timer = StageTimer()
    with timer.stage("read"):
        source: FFICutout = read_cutout_fits(source_file)

    process_name = multiprocessing.current_process().name
    pool_worker_name_match = re.match(r".*PoolWorker-(\d+)", process_name)
    if pool_worker_name_match:
        pool_worker_id = int(pool_worker_name_match[1])
    else:
        pool_worker_id = -1

    if use_gpu and HAS_CUPY:
        # Figure out which GPU to use, making sure they're evenly disributed
        import cupy

        if pool_worker_id > 0:
            cuda_device = (pool_worker_id - 1) % cupy.cuda.runtime.getDeviceCount()
            logger.debug(f"Pool worker {pool_worker_id} using GPU {cuda_device}")
        else:
            cuda_device = 0
            logger.debug(f"Non-pool process {process_name} using GPU 0")
        cuda_device_context = cupy.cuda.Device(cuda_device)
    else:
        from contextlib import nullcontext

        cuda_device = None
        cuda_device_context = nullcontext()

        if pool_worker_id > 0:
            logger.debug(f"Pool worker {pool_worker_id} using CPU")
        else:
            logger.debug(f"Non-pool process {process_name} using CPU")

    with cuda_device_context:
        if cuda_device is not None:
            timing.device = f"gpu:{cuda_device}"
            timer.synchronize = get_gpu_synchronize()
        epsf = EPSF.from_cutout_fit(
            source,
            psf_size=psf_size,
            oversample=oversample_factor,
            edge_compression_factor=edge_compression_factor,
            flux_uncertainty_power=flux_uncertainty_power,
            use_gpu=use_gpu,
            timer=timer,
        )
    timer.synchronize = None
    with timer.stage("write"):
        epsf.to_fits(epsf_output_file)

    timing.total_seconds = time.perf_counter() - start
    timing.stage_seconds = timer.seconds
    timing.stage_calls = timer.calls
    timing.bytes_read = source_file.stat().st_size
    timing.bytes_written = epsf_output_file.stat().st_size
    timing.cadences = epsf.n_cadences
    timing.products = timer.calls.get("mask", 0)

    unfit_cadences = np.nonzero(epsf.failed_cadence_mask)[0]
    if len(unfit_cadences) == 0:
        return (source_file.name, 0, epsf.n_cadences, -1, -1), timing
    return (
        source_file.name,
        len(unfit_cadences),
        epsf.n_cadences,
        int(unfit_cadences[0]),
        int(unfit_cadences[-1]),
    ), timing


def make_epsfs_main(args: argparse.Namespace):
    """
    Fit and save ePSFs for FFI cutouts.

    Assumes `tglc cutouts` has already been run.
    """
    manifest = Manifest(args.tglc_data_dir, orbit=args.orbit)

    for camera, ccd in args.ccd:
        manifest.camera = camera
        manifest.ccd = ccd
        ccd_source_files = sorted(manifest.source_directory.glob("source_*.fits"))
        if args.cutout is not None:
            # Filter `ccd_source_files` by cutouts specified by user
            args_cutout_source_files = []
            # The `Manifest` class doesn't support temporary parameters, so there's no good way to
            # make this a list comprehension, which it should be.
            for cutout_x, cutout_y in args.cutout:
                manifest.cutout_x = cutout_x
                manifest.cutout_y = cutout_y
                args_cutout_source_files.append(manifest.source_file.resolve())
            ccd_source_files = [
                file for file in ccd_source_files if file.resolve() in args_cutout_source_files
            ]
        if len(ccd_source_files) == 0:
            logger.warning(f"No cutout source files found for camera {camera} CCD {ccd}, skipping")
            continue

        manifest.epsf_directory.mkdir(exist_ok=True)
        ccd_epsf_files = [
            manifest.epsf_directory / f"epsf{source_file.stem.removeprefix('source')}.fits"
            for source_file in ccd_source_files
        ]

        fit_and_save_epsf_with_argparse_args = partial(
            read_source_and_fit_and_save_epsf,
            replace=args.replace,
            psf_size=args.psf_size,
            oversample_factor=args.oversample,
            edge_compression_factor=args.edge_compression_factor,
            flux_uncertainty_power=args.uncertainty_power,
            use_gpu=not args.no_gpu,
        )
        # For GPU multiprocessing, the "spawn" start method is necessary
        # TODO logging from workers is ignored with the "spawn" method. Workers therefore return
        # their unfit cadence counts, which are logged here in the parent process.
        mp_start_method = "spawn" if not args.no_gpu else None
        unfit_cadence_total = 0
        cutouts_with_unfit_cadences = 0
        cutouts_fit = 0
        timings = []
        start = time.perf_counter()
        for result in iterate_with_progress_bar(
            pool_map_if_multiprocessing(
                fit_and_save_epsf_with_argparse_args,
                zip(ccd_source_files, ccd_epsf_files, strict=True),
                nprocs=args.nprocs,
                pool_map_method="imap_unordered",
                mp_start_method=mp_start_method,
            ),
            desc=f"Fitting ePSFs for {camera}-{ccd}",
            unit="cutout",
            total=len(ccd_source_files),
        ):
            if result is None:
                continue
            unfit_cadence_summary, timing = result
            timings.append(timing)
            if args.timing_file is not None:
                append_timing_records(args.timing_file, [timing])
            cutouts_fit += 1
            source_name, unfit_cadences, cadences, first_unfit, last_unfit = unfit_cadence_summary
            if unfit_cadences > 0:
                unfit_cadence_total += unfit_cadences
                cutouts_with_unfit_cadences += 1
                logger.warning(
                    f"{source_name}: {unfit_cadences} of {cadences} cadences have no ePSF fit"
                    " (non-positive median flux or solver error), cadence indices"
                    f" {first_unfit}-{last_unfit}"
                )
        if unfit_cadence_total > 0:
            logger.info(
                f"ePSFs for {camera}-{ccd}: {unfit_cadence_total} cadences without a fit across"
                f" {cutouts_with_unfit_cadences} of {cutouts_fit} cutouts"
            )
        if len(timings) > 0:
            summary = summarize_timings(timings, time.perf_counter() - start, args.nprocs)
            logger.info(f"Timing of ePSF fits for {camera}-{ccd}: {summary}")


if __name__ == "__main__":
    raise RuntimeError(
        "TGLC scripts can't be run directly: use the 'tglc' command or run 'python -m tglc'!"
    )
