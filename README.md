![TESS-Gaia Light Curve Logo](/logo/TGLC_Title.png)
[![TGLC DOI Badge](https://zenodo.org/badge/420868490.svg)](https://zenodo.org/badge/latestdoi/420868490)
[![TGLC Citation Badge](https://img.shields.io/badge/Cite-TGLC-blue)](https://www.tomwagg.com/software-citation-station/?auto-select=tglc)

## Introduction

This is the version of TESS-Gaia Light Curve adapted for the TESS Quick-Look Pipeline at MIT. It uses TGLC's methods for ePSF fitting, aperture photometry with two additional apertures (small 1x1 and large 5x5), and PSF photometry to produce light curves suitable for QLP's systematics correction, detrending, and planet search process.

Refer to [Han & Brandt (2023)](https://iopscience.iop.org/article/10.3847/1538-3881/acaaa7) and the [original TGLC repository](https://github.com/TeHanHunter/TESS_Gaia_Light_Curve) for more information on TGLC's methods.

## Usage

Install this version of TGLC via pip:

```shell
pip install git+https://github.com/mit-kavli-institute/tess-gaia-light-curve.git
```

This will create a `tglc` executable command in your environment. Its subcommands can be listed with `tglc -h`. Four of them correspond to the four steps that TGLC must do to create light curves: download catalogs, create FFI cutouts, fit ePSFs, and extract photometry. `all` runs those four steps in sequence for an orbit, and `migrate` is a temporary command for converting legacy data products (see below). TGLC does not download FFI data; you are responsible for ensuring that data is available in the right location on your system.

```
$ tglc -h
usage: tglc [-h] [-V] {all,catalogs,cutouts,epsfs,lightcurves,migrate} ...

TESS-Gaia Light Curve

positional arguments:
  {all,catalogs,cutouts,epsfs,lightcurves,migrate}
                        TGLC script to run
    all                 Run all TGLC steps for an orbit.
    catalogs            Create cached TIC and Gaia catalogs with data for an orbit.
    cutouts             Create FFI cutouts using catalog data (requires tglc catalogs to be run)
    epsfs               Fit and save ePSFs for FFI cutouts (requires tglc cutouts to be run)
    lightcurves         Create light curves using fitted ePSFs (requires tglc epsfs to be run)
    migrate             Migrate legacy .pkl/.npy data products to FITS (temporary)

options:
  -h, --help            show this help message and exit
  -V, --version         show program's version number and exit
```

Each of the subcommands has additional information available via a similar help message, for example with `tglc cutouts -h`.

`migrate` converts legacy pickle/`.npy` cutout and ePSF files to the FITS formats this version reads. It exists only for the retroactive reprocessing campaign and will be removed once that is complete, so new runs should not need it.

### Selecting which targets get light curves

By default, `tglc lightcurves` produces a light curve for every target in each cutout's TIC catalog — that is, everything admitted by the magnitude limits given to `tglc catalogs`. Three options narrow that down:

- `--max-magnitude` keeps only targets brighter than a TESS magnitude, using the same strictly-brighter-than convention as the TIC query in `tglc catalogs`. The limit is applied to the Gaia-derived magnitude recorded in each light curve, not the TIC `Tmag` the catalog query filters on, because the cutout's TIC table carries only the TIC ↔ Gaia crossmatch.
- `-t`/`--tic` takes TIC IDs directly on the command line.
- `--tic-file` reads TIC IDs from a file, for target lists too long to pass with `--tic`. IDs are separated by any mix of whitespace and commas, so one ID per line and a single comma-separated line both work; blank lines and `#` comments are ignored.

`--tic` and `--tic-file` are combined into one list of requested IDs. Requested IDs that never turn up in a processed cutout are reported in a warning at the end of the run, so the same target list can be passed for every orbit and CCD.

The magnitude limit and the requested IDs are **additive**: with both given, a target gets a light curve if it is bright enough *or* it is explicitly listed. That extracts a magnitude-limited sample alongside a list of fainter targets of interest. Either one alone acts as the sole selection.

```shell
# Everything brighter than Tmag 10, plus a list of fainter targets of interest
tglc lightcurves -o 223 --max-magnitude 10 --tic-file targets.txt
```

Note that the `all` command's `--max-magnitude` applies to the TIC query only. It is deliberately not reapplied to the light curve step, which would otherwise drop the M dwarfs admitted by `--mdwarf-magnitude`.

### PSF photometry

Each light curve file also holds a PSF-fit light curve, in a `LightCurve/PSFPhotometry` group next to `AperturePhotometry`:

- `RawMagnitude`: the normalized PSF magnitude per cadence.
- `RawMagnitudeError`: its formal error per cadence. This differs from the apertures' `RawMagnitudeError`, which is one number (the scatter of the light curve) repeated for every cadence.
- `localbackground` and `fluxportion` (group attributes): as for an aperture, with `fluxportion` equal to 1 because the fit counts the whole star.

There are no centroids, because the fit holds the target at its catalog position.

The flux comes from a least-squares fit, for each cadence, of the 5×5 decontaminated cutout around the target with four parameters: the flux multiplying the target's ePSF model for that cadence, and a background plane (x slope, y slope, constant). This is the fit of `fit_lc` in the original TGLC package. The flux is then normalized like the aperture fluxes, by an additive shift that puts its good-cadence median on the catalog flux.

Things to know when using it:

- **The ePSF throughput is already divided out.** The ePSF model is not renormalized per cadence, so it carries the fitted PSF's time-varying integrated response. A star whose image brightens and dims with that response is fit with a constant flux. The aperture fluxes keep the response in them, so the PSF and aperture light curves are in different frames. `EPSFThroughput` (next section) brings aperture flux into the frame the PSF flux is already in; it leaves PSF photometry alone.
- The error is estimated from each cadence's own fit residuals. It includes model misfit as well as noise, and with at most 21 degrees of freedom it scatters by 15–20% from cadence to cadence.
- Pixels on the cutout's outer ring that deviate from the ring's median by more than its standard deviation (in the time-median image) are left out of the fit in every cadence, as are the cutout's bad pixels.
- Saturated pixels and the four pixels next to each are left out of the fit in the cadences they are saturated in, as in the original package, and the flux is fit to the rest. A pixel counts as saturated at 80,000 e⁻/s (80% of the full well). Longer bleed trails are not masked, so treat the PSF light curve of a saturated star with care. Non-finite and zero-valued pixels are left out the same way. The ePSF fit leaves the same pixels out of each cadence (`tglc.pixel_quality`).
- A cadence is NaN if the ePSF fit failed for it, or if fewer than four usable pixels remain.
- The ePSF model is divided by one number per target, the median over cadences of its sum over the full PSF footprint. The original package uses the sum of the per-pixel medians, which differs at second order in the PSF's shape changes.

The steps are in `tglc.photometry.psf`.

### Absolute photometry and the ePSF throughput

Light curves are normalized additively: each aperture's flux is shifted so its good-cadence median lands on the flux expected from the target's catalog TESS magnitude. The HDF5 files record only the timeless scalars needed to undo that shift:

- `ExposureTime` and `ZeroPointFlux` (file attributes): seconds per cadence, and the e⁻/s of a Tmag 10 star used for the magnitude conversion.
- `localbackground` and `fluxportion` (attributes of each `AperturePhotometry/*Aperture` group and of `PSFPhotometry`): the subtracted offset in electrons, and the portion of the target's flux in the aperture.
- `CutoutX` and `CutoutY` (file attributes): the grid indices of the cutout the light curve came from, which identify its ePSF.

The un-normalized aperture flux in electrons is `fluxportion * ExposureTime * ZeroPointFlux * 10 ** (-0.4 * (RawMagnitude - 10)) + localbackground`.

The ePSF fit also absorbs the optical throughput loss multiplicatively, increasingly so toward the camera edge. Because the normalization pins the median to the catalog flux, the median throughput deficit ends up folded into `localbackground`. The correction therefore divides the flux fraction out of the **un-normalized** flux. Dividing it out of the normalized flux would count the deficit twice.

The flux fraction is a time series, so it is not stored. It is recomputed from the ePSF product, which records the scalars it needs in its header:

- `REFFLUX`: the catalog flux in e⁻/s of the cutout's brightest catalog star, which has flux ratio 1. The fitted PSF amplitudes are in units of this flux.
- `EXPOSURE`: the exposure time in seconds.
- `CCDX`/`CCDY` and `CUTSIZE`: the cutout origin on the CCD and its side length.

```python
from tglc.epsf_throughput import EPSFThroughput

throughput = EPSFThroughput.from_fits("epsf/epsf_0_0.fits")
corrected = throughput.correct_hdf5("LC/123456789.h5")
```

`corrected` has `time`, `cadence`, `quality_flag`, `background_flux` and `epsf_flux_fraction` columns. It also has, per aperture, the corrected flux (`raw_flux / epsf_flux_fraction`, in electrons) and the TESS magnitude that flux implies for the whole star.

`fluxportion` counts only the target flux inside the 5×5 light curve window, so it treats the window as holding the whole star. To make the magnitude refer to the whole star, the correction scales `fluxportion` by the window's share of the full PSF footprint. With an 11-pixel PSF that share is typically about 0.92, and leaving it out would make the magnitudes about 0.09 mag too faint. The share is recorded as `corrected.meta["epsf_window_fraction"]`.

Both methods refuse a light curve that wasn't extracted from the ePSF's cutout. `EPSFThroughput.correct_light_curve` does the same for an in-memory `LightCurve`.

ePSF files written before these keywords existed also need their cutout: `EPSFThroughput.from_fits(epsf_path, cutout_path)`.

ePSF files written before these keywords existed can be updated in place from their cutouts, with no re-fit, using the temporary `tglc backfill-epsf-headers` command. It reads only the cutouts' headers and catalogs:

```shell
tglc backfill-epsf-headers -o 223 -n 8
```

The flux fraction is the target-only ePSF model summed over the full PSF footprint, divided by the target's catalog-expected flux. It depends on the cutout and cadence, not on the target's magnitude.

### Timing

`tglc epsfs` and `tglc lightcurves` log, for each CCD, how the time was spent:

```
Timing of ePSF fits for 1-1: 196 cutouts, 3105.20 s of worker time in 801.33 s (14.7 cutouts/min, 4 workers 97% busy); 2.94 ms per fit or light curve
  compute 93.1%, I/O 6.9% (read 5.2% at 310.4 MB/s, write 1.7% at 41.0 MB/s)
  stages: qr 61.2%, svd 14.0%, assemble 9.8%, read 5.2%, ...
```

(The numbers above only illustrate the format.) Worker time is what the worker processes spent on
cutouts; "busy" is its share of the wall-clock time times the number of workers, the rest being
start-up, waiting, and passing results between processes. I/O is reading the input files and
writing the output files; everything else counts as compute. The stages are:

- `tglc epsfs`: `read`, `design_matrix`, `transfer` (copies to and from the GPU), then per cadence
  `median` (the check for a positive median flux), `mask`, `assemble` (the weighted fit matrix),
  `qr` and `svd`, and finally `write`. On a GPU each stage waits for the device before its clock
  stops, so that queued work is charged to the stage that asked for it.
- `tglc lightcurves`: `read` (cutout and ePSF), `extract` and `write`. `extract` includes loading
  the spacecraft ephemeris, which may be fetched over the network the first time.

`other` is time outside every stage. Pass `--timing-file timing.jsonl` to also append one JSON
object per cutout, with the seconds and call count of each stage, `io_seconds`, `compute_seconds`,
file sizes, the device (`cpu` or `gpu:<index>`) and the worker's process ID. The same file can be
used for both commands and for several runs; each record names its `step`.

## Development

If you want to work directly with this code base, clone the repository, create a virtual environment, and install the project in editable mode. The `[dev]` extra pulls in `pyticdb`, which lives on the MIT-Kavli PyPI index, so the index needs to be passed to `pip` with `--extra-index-url`.

```shell
git clone git@github.com:mit-kavli-institute/tess-gaia-light-curve.git
python3 -m venv .venv  # or use conda or uv
source .venv/bin/activate  # if you used venv as above
pip install -e ".[dev]" \
  --extra-index-url https://mit-kavli-institute.github.io/MIT-Kavli-PyPi/
```

You now have the `tglc` package and all its dependencies available to use in scripts and notebooks. If you edit the codebase, you can run the tools that are set up for checking the code.

```shell
ruff format .  # formatter
ruff check .  # linter
pytest  # test suite
```

### End-to-end tests

The end-to-end suite in `tests/end_to_end/` exercises the full pipeline (catalogs → cutouts → ePSFs → light curves) against fake TIC and Gaia databases that are brought up as PostgreSQL containers via `docker compose`, plus a handful of TICA FFIs downloaded from MAST via [pooch](https://www.fatiando.org/pooch/). To run it you need:

- The Docker daemon running locally (Docker Desktop, Colima, or equivalent).
- `psycopg`'s binary wheel, so libpq does not need to be installed system-wide:

  ```shell
  pip install "psycopg[binary]"
  ```

- An internet connection on first run, for `pooch` to fetch the sample FFIs (cached afterward in `tests/sample_data/ffi/`).

With those in place, the e2e tests run as part of the standard `pytest` invocation. They can also be exercised in isolation:

```shell
pytest tests/end_to_end/
```

The unit-test suite (`tests/test_io.py`, `tests/test_utils/`, etc.) does not require Docker or `psycopg`, so a plain `pytest tests/test_io.py` will succeed without those prerequisites.

## Edge-compression calibration note

The default `--edge-compression-factor` of `3.16e-7` was **determined experimentally for 200 s
FFIs** (TICA cutouts fit in electrons per cadence, 158.4 s effective exposure), using the sweep in
`src/tglc/scripts/edge_compression_sweep.py` / `edge_compression_figure.py` over all 392 cutouts of
sector 106 (orbits 223–224). Three independent metrics agree on the value: the knee of the
residual-image MAD curve, the minimum of a 10%-pixel holdout cross-validation, and the minimum of
the small-aperture light-curve scatter (see issue #25). It matches upstream TGLC's `1e-4` — which
was calibrated on SPOC images in e-/s — converted to these units
(`1e-4 / 158.4^1.4 ≈ 8.3e-8`) to within one half-decade grid step.

Because the ePSF fit weights data rows by `1/flux^1.4` while the regularization rows have unit
weight, the appropriate factor scales with the image's flux units. For FFIs at other cadences,
rescale by `(effective exposure / 158.4)^1.4`, or re-derive the value with the sweep scripts.
