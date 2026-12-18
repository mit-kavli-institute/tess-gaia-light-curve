"""Command line interface definintion for TGLC."""

import argparse
from pathlib import Path

from tglc import __version__ as tglc_version
from tglc.utils.constants import (
    DEFAULT_CUTOUT_OVERLAP,
    DEFAULT_CUTOUT_SIZE,
    DEFAULT_EDGE_COMPRESSION,
    DEFAULT_FILTER_MARGIN,
    DEFAULT_MAX_MAGNITUDE,
    DEFAULT_MDWARF_MAGNITUDE,
    DEFAULT_PSF_OVERSAMPLE,
    DEFAULT_PSF_SIZE,
    DEFAULT_UNCERTAINTY_POWER,
)


# Default value for --tglc-data-dir command line argument
# I would prefer to do this with a custom argparse.Action subclass, but argparse doesn't apply
# actions to the default, so we need to have a default value prepared ahead of time to give the
# parser.
# We look in the directory hierarchy in above the CWD for any directory called "tglc-data", and if
# we don't find one, fall back to the CWD.
def get_parent_tglc_data_dir(path: Path):
    """Find a directory named "tglc-data" in directory hierarchy containing the given path."""
    current_path = path.parent
    while current_path != current_path.parent:
        if current_path.name == "tglc-data":
            return current_path
        current_path = current_path.parent
    return path


TGLC_DATA_DIR_DEFAULT = get_parent_tglc_data_dir(Path.cwd().expanduser()).resolve()


def ccd(arg: str) -> tuple[int, int]:
    """Parse "cam,ccd" as passed to --ccd. Used as a type for argparse."""
    try:
        cam, ccd = arg.split(",")
        cam, ccd = int(cam), int(ccd)
    except Exception as e:
        raise ValueError(f"Invalid CCD specifier: {arg:r}. Should be 'cam,ccd'.") from e
    if cam not in range(1, 5):
        raise ValueError(f"Invalid camera: {cam}. Must be in [1, 2, 3, 4].")
    if ccd not in range(1, 5):
        raise ValueError(f"Invalid CCD: {ccd}. Must be in [1, 2, 3, 4].")
    return cam, ccd


def cutout(arg: str) -> tuple[int, int]:
    """Parse "x,y" as passed to --cutout. Used as a type for argparse."""
    try:
        cam, ccd = arg.split(",")
        cam, ccd = int(cam), int(ccd)
    except Exception as e:
        raise ValueError(f"Invalid CCD specifier: {arg:r}. Should be 'x,y'.") from e
    return cam, ccd


command_base_parser = argparse.ArgumentParser(add_help=False)
command_base_parser.add_argument("-o", "--orbit", type=int, required=True, help="TESS orbit to run")
command_base_parser.add_argument(
    "--ccd",
    type=ccd,
    nargs="+",
    help="cam,ccd pairs to run. For example, --ccd 2,4 specifies camera 2, CCD 4. "
    "Multiple arguments are allowed separated by spaces, like --ccd 2,4 3,2.",
)
command_base_parser.add_argument(
    "--cutout",
    type=cutout,
    nargs="+",
    help="x,y pairs of cutouts to run. Coordinates are among all cutouts, so --cutout 0,0 specifies "
    "the bottom left cutout and --cutout 13,13 specifies the top right cutout (with default size). "
    "Multiple argumenst are allowed separated by spaces, like --cutout 1,1 1,2",
)

_general_options = command_base_parser.add_argument_group("General Options")
_general_options.add_argument(
    "-n", "--nprocs", type=int, default=1, help="Number of processes to use"
)
_general_options.add_argument(
    "-r", "--replace", action="store_true", help="Whether to overwrite existing data products"
)
_general_options.add_argument(
    "--tglc-data-dir",
    type=Path,
    default=TGLC_DATA_DIR_DEFAULT,
    help="Base directory for TGLC data. Default is first directory containing the working "
    'directory called "tglc-data", or the working directory if no "tglc-data" directory is found.',
)

_general_options.add_argument(
    "--timing-file",
    type=Path,
    help="File to append per-cutout timing records to, one JSON object per line: seconds per stage "
    "and the split between computation and file I/O. Used by the epsfs and lightcurves commands, "
    "which log a timing summary per CCD either way.",
)

_logging_options = command_base_parser.add_argument_group("Logging Options")
_logging_options.add_argument(
    "--debug", action="store_true", help="Output debug-level logs (default=info-level logs)"
)
_logging_options.add_argument("-l", "--logfile", type=Path, help="File to write logs")
_logging_options.add_argument(
    "--enable-runtime-warnings",
    action="store_true",
    help="Allow numpy runtime warnings (silenced by default)",
)


def parse_tglc_args() -> argparse.Namespace:
    tglc_parser = argparse.ArgumentParser(
        description="TESS-Gaia Light Curve",
    )
    tglc_parser.add_argument(
        "-V", "--version", action="version", version=f"%(prog)s {tglc_version}"
    )
    tglc_commands = tglc_parser.add_subparsers(
        dest="tglc_command", required=True, help="TGLC script to run"
    )

    all_parser = tglc_commands.add_parser(
        "all",
        description="Run all TGLC steps for an orbit.",
        help="Run all TGLC steps for an orbit.",
        parents=[command_base_parser],
    )
    all_parser.add_argument(
        "--max-magnitude",
        type=float,
        default=DEFAULT_MAX_MAGNITUDE,
        help=f"Main magnitude limit for TIC query. Default={DEFAULT_MAX_MAGNITUDE}.",
    )
    all_parser.add_argument(
        "--mdwarf-magnitude",
        type=float,
        default=DEFAULT_MDWARF_MAGNITUDE,
        help=f"Magnitude limit for M-dwarfs in TIC query. Default={DEFAULT_MDWARF_MAGNITUDE}.",
    )
    all_parser.add_argument(
        "-s",
        "--cutout-size",
        type=int,
        default=DEFAULT_CUTOUT_SIZE,
        help=f"Cutout side length (pixels). Default={DEFAULT_CUTOUT_SIZE}.",
    )
    all_parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_CUTOUT_OVERLAP,
        help=f"Overlap between adjacent cutouts (pixels). Default={DEFAULT_CUTOUT_OVERLAP}.",
    )
    all_parser.add_argument(
        "--filter-margin",
        type=float,
        default=DEFAULT_FILTER_MARGIN,
        help="Extra star-selection margin around each cutout (pixels), admitting halo stars "
        f"just outside the cutout whose PSF wings overlap it. Default={DEFAULT_FILTER_MARGIN}.",
    )
    all_parser.add_argument(
        "--psf-size",
        type=int,
        default=DEFAULT_PSF_SIZE,
        help=f"Side length in pixels of square PSF. Default={DEFAULT_PSF_SIZE}.",
    )
    all_parser.add_argument(
        "--oversample",
        type=int,
        default=DEFAULT_PSF_OVERSAMPLE,
        help="Factor used to oversample the PSF compared to image pixels. "
        f"Default={DEFAULT_PSF_OVERSAMPLE}.",
    )
    all_parser.add_argument(
        "--uncertainty-power",
        type=float,
        default=DEFAULT_UNCERTAINTY_POWER,
        help="Power of pixel value used as observational uncertainty in ePSF fit. <1 emphasizes "
        "contributions from dimmer stars, 1 means all contributions are equal. "
        f"Default={DEFAULT_UNCERTAINTY_POWER} determined empirically.",
    )
    all_parser.add_argument(
        "--edge-compression-factor",
        type=float,
        default=DEFAULT_EDGE_COMPRESSION,
        help="Scale factor used when forcing edges of ePSF to 0. "
        f"Default={DEFAULT_EDGE_COMPRESSION}, determined empirically for 200s FFIs.",
    )
    all_parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Do not use GPUs to fit ePSFs (ignored if cupy not installed or GPUs not available)",
    )

    catalogs_parser = tglc_commands.add_parser(
        "catalogs",
        description="Create cached TIC and Gaia catalogs with data for an orbit.",
        help="Create cached TIC and Gaia catalogs with data for an orbit.",
        parents=[command_base_parser],
    )
    catalogs_parser.add_argument(
        "--max-magnitude",
        type=float,
        default=DEFAULT_MAX_MAGNITUDE,
        help=f"Main magnitude limit for TIC query. Default={DEFAULT_MAX_MAGNITUDE}.",
    )
    catalogs_parser.add_argument(
        "--mdwarf-magnitude",
        type=float,
        default=DEFAULT_MDWARF_MAGNITUDE,
        help=f"Magnitude limit for M-dwarfs in TIC query. Default={DEFAULT_MDWARF_MAGNITUDE}.",
    )
    catalogs_parser.add_argument("--tic-only", action="store_true", help="Make only TIC catalogs")
    catalogs_parser.add_argument("--gaia-only", action="store_true", help="Make only Gaia catalogs")

    cutouts_parser = tglc_commands.add_parser(
        "cutouts",
        description="Create FFI cutouts using catalog data (requires tglc catalogs to be run)",
        help="Create FFI cutouts using catalog data (requires tglc catalogs to be run)",
        parents=[command_base_parser],
    )
    cutouts_parser.add_argument(
        "-s",
        "--cutout-size",
        type=int,
        default=DEFAULT_CUTOUT_SIZE,
        help=f"Cutout side length (pixels). Default={DEFAULT_CUTOUT_SIZE}.",
    )
    cutouts_parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_CUTOUT_OVERLAP,
        help=f"Overlap between adjacent cutouts (pixels). Default={DEFAULT_CUTOUT_OVERLAP}.",
    )
    cutouts_parser.add_argument(
        "--filter-margin",
        type=float,
        default=DEFAULT_FILTER_MARGIN,
        help="Extra star-selection margin around each cutout (pixels), admitting halo stars "
        f"just outside the cutout whose PSF wings overlap it. Default={DEFAULT_FILTER_MARGIN}.",
    )

    epsfs_parser = tglc_commands.add_parser(
        "epsfs",
        description="Fit and save ePSFs for FFI cutouts (requires tglc cutouts to be run)",
        help="Fit and save ePSFs for FFI cutouts (requires tglc cutouts to be run)",
        parents=[command_base_parser],
    )
    epsfs_parser.add_argument(
        "--psf-size",
        type=int,
        default=DEFAULT_PSF_SIZE,
        help=f"Side length in pixels of square PSF. Default={DEFAULT_PSF_SIZE}.",
    )
    epsfs_parser.add_argument(
        "--oversample",
        type=int,
        default=DEFAULT_PSF_OVERSAMPLE,
        help="Factor used to oversample the PSF compared to image pixels. "
        f"Default={DEFAULT_PSF_OVERSAMPLE}.",
    )
    epsfs_parser.add_argument(
        "--uncertainty-power",
        type=float,
        default=DEFAULT_UNCERTAINTY_POWER,
        help="Power of pixel value used as observational uncertainty in ePSF fit. <1 emphasizes "
        "contributions from dimmer stars, 1 means all contributions are equal. "
        f"Default={DEFAULT_UNCERTAINTY_POWER} determined empirically.",
    )
    epsfs_parser.add_argument(
        "--edge-compression-factor",
        type=float,
        default=DEFAULT_EDGE_COMPRESSION,
        help="Scale factor used when forcing edges of ePSF to 0. "
        f"Default={DEFAULT_EDGE_COMPRESSION}, determined empirically for 200s FFIs.",
    )
    epsfs_parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Do not use GPUs to fit ePSFs (ignored if cupy not installed or GPUs not available)",
    )

    lightcurves_parser = tglc_commands.add_parser(
        "lightcurves",
        description="Create light curves using fitted ePSFs (requires tglc epsfs to be run)",
        help="Create light curves using fitted ePSFs (requires tglc epsfs to be run)",
        parents=[command_base_parser],
    )
    lightcurves_parser.add_argument(
        "-t", "--tic", type=int, nargs="+", help="Produce light curves only for listed TIC IDs."
    )
    lightcurves_parser.add_argument(
        "--tic-file",
        type=Path,
        help="Path to a file listing TIC IDs to produce light curves for, for target lists too "
        "long to pass with --tic. IDs are separated by any mix of whitespace and commas (one per "
        "line works), and blank lines and '#' comments are ignored. IDs are combined with --tic, "
        "and any ID that doesn't appear in a processed cutout's TIC catalog is skipped with a "
        "warning at the end of the run.",
    )
    lightcurves_parser.add_argument(
        "--max-magnitude",
        # The "all" command uses --max-magnitude for the TIC query, so this one gets its own
        # destination and is left unset there (see the post-parsing logic below).
        dest="light_curve_max_magnitude",
        metavar="MAX_MAGNITUDE",
        type=float,
        help="Produce light curves only for targets brighter than this TESS magnitude, using the "
        "same strictly-brighter-than convention as the TIC query in 'tglc catalogs'. The limit is "
        "applied to the Gaia-derived magnitude recorded in each light curve, not the TIC Tmag the "
        "catalog query filters on. Targets listed with --tic/--tic-file are produced in addition "
        "to the magnitude-limited sample, whatever their magnitude. Default is to produce light "
        "curves for every target in the cutout's TIC catalog.",
    )

    # TEMPORARY command for the retroactive reprocessing campaign (issue #1): remove along with
    # src/tglc/scripts/migrate.py when the campaign is complete.
    migrate_parser = tglc_commands.add_parser(
        "migrate",
        description="TEMPORARY: migrate legacy source pickles and ePSF .npy files to FITS. "
        "Cutout migration re-derives the Gaia/TIC catalog tables from the per-CCD ECSV "
        "catalogs, which must be on disk (regenerate with 'tglc catalogs' if needed; no FFI "
        "reads involved). Existing cutout FITS files missing the PMEPOCH keyword (produced "
        "by the old naive migration), or whose FILTMARG keyword is absent or differs from "
        "the requested --filter-margin, are re-migrated automatically without --replace.",
        help="Migrate legacy .pkl/.npy data products to FITS (temporary)",
        parents=[command_base_parser],
    )
    migrate_parser.add_argument(
        "--psf-size",
        type=int,
        default=DEFAULT_PSF_SIZE,
        help=f"Side length in pixels of square PSF. Default={DEFAULT_PSF_SIZE}.",
    )
    migrate_parser.add_argument(
        "--oversample",
        type=int,
        default=DEFAULT_PSF_OVERSAMPLE,
        help="Factor used to oversample the PSF compared to image pixels. "
        f"Default={DEFAULT_PSF_OVERSAMPLE}.",
    )
    migrate_parser.add_argument(
        "--filter-margin",
        type=float,
        default=DEFAULT_FILTER_MARGIN,
        help="Extra star-selection margin around each cutout (pixels) used when re-deriving "
        f"the catalogs; recorded in the FILTMARG keyword. Default={DEFAULT_FILTER_MARGIN}.",
    )
    migrate_parser.add_argument(
        "--delete-original",
        action="store_true",
        help="Delete legacy files after the FITS replacement is verified readable",
    )

    # TEMPORARY command for adding the ePSF throughput keywords to existing ePSF products: remove
    # along with src/tglc/scripts/backfill_epsf_headers.py once they have been backfilled.
    tglc_commands.add_parser(
        "backfill-epsf-headers",
        description="TEMPORARY: add the throughput keywords (REFFLUX, EXPOSURE, CCDX, CCDY, "
        "CUTSIZE) to ePSF files fit before they were recorded, using each ePSF's cutout. No "
        "re-fit is done, and only the cutouts' headers and catalogs are read. Files that already "
        "have all the keywords are skipped unless --replace is given.",
        help="Add throughput keywords to existing ePSF files (temporary)",
        parents=[command_base_parser],
    )

    args = tglc_parser.parse_args()

    # Custom post-parsing logic
    if args.ccd is None:
        args.ccd = [(camera, ccd) for camera in range(1, 5) for ccd in range(1, 5)]
    if args.tglc_command == "all":
        # Making only TIC or only Gaia catalogs doesn't make sense for the "all" command, but the
        # catalogs script expects `args` to have `tic_only` and `gaia_only` attributes.
        args.tic_only = False
        args.gaia_only = False
        # Specifying a small number of TIC IDs doesn't make sense for the "all" command, but the
        # light curves script expects `args` to have the `tic` and `tic_file` attributes.
        args.tic = None
        args.tic_file = None
        # The magnitude limits given to the "all" command apply to the TIC query, which already
        # determines which targets exist; reapplying --max-magnitude to the light curves would
        # additionally drop the M dwarfs admitted by --mdwarf-magnitude.
        args.light_curve_max_magnitude = None

    return args
