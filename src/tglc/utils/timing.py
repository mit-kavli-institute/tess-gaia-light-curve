"""
Timing of the per-cutout pipeline steps: how long each stage takes, and how a worker's time splits
between computation and file I/O.

A worker process times its stages with a :class:`StageTimer` and returns a :class:`CutoutTiming`
record to the parent process, which logs a summary (:func:`summarize_timings`) and can append the
records to a file (:func:`append_timing_records`). Records are returned rather than logged by the
workers because log records from "spawn" pool workers are dropped.
"""

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import time


IO_STAGES = ("read", "write")
"""Stages that count as file I/O. Everything else a worker does counts as computation."""


class StageTimer:
    """
    Accumulates wall-clock seconds and call counts for named stages.

    >>> timer = StageTimer()
    >>> with timer.stage("read"):
    ...     pass
    >>> timer.calls["read"]
    1

    Stages are not meant to be nested: a nested stage's time is counted in both.

    Parameters
    ----------
    synchronize : callable, optional
        Called with no arguments at the end of every stage, before its clock stops. GPU work is
        queued rather than run when it is requested, so on the GPU this must wait for the device
        (see :func:`get_gpu_synchronize`), or the time is charged to whichever later stage happens
        to wait.
    """

    def __init__(self, synchronize: Callable[[], None] | None = None):
        self.synchronize = synchronize
        self.seconds: dict[str, float] = {}
        self.calls: dict[str, int] = {}

    @contextmanager
    def stage(self, name: str):
        """Context manager adding the time spent inside it to stage `name`."""
        start = time.perf_counter()
        try:
            yield
        finally:
            if self.synchronize is not None:
                self.synchronize()
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - start
            self.calls[name] = self.calls.get(name, 0) + 1


def get_gpu_synchronize() -> Callable[[], None]:
    """Function that waits for the work queued on the current cupy device to finish."""
    import cupy

    def synchronize():
        cupy.cuda.get_current_stream().synchronize()

    return synchronize


@dataclass
class CutoutTiming:
    """
    Timing of one pipeline step on one cutout, as measured in the worker that ran it.

    Attributes
    ----------
    step : str
        Pipeline step, `"epsfs"` or `"lightcurves"`.
    name : str
        Name of the cutout file the step ran on.
    device : str
        `"cpu"`, or `"gpu:<index>"` of the CUDA device used.
    pid : int
        Process ID of the worker.
    started : float
        Unix time at which the worker started on the cutout.
    total_seconds : float
        Wall-clock seconds the worker spent on the cutout.
    stage_seconds, stage_calls : dict[str, float], dict[str, int]
        Wall-clock seconds and number of calls per stage. Stages do not overlap, and whatever they
        leave out of `total_seconds` is reported as `other_seconds`.
    bytes_read, bytes_written : int
        Sizes of the files read and written.
    cadences : int
        Cadences in the cutout.
    products : int
        Per-cadence ePSF fits attempted (`"epsfs"`), or light curve files written
        (`"lightcurves"`).
    """

    step: str
    name: str
    device: str = "cpu"
    pid: int = field(default_factory=os.getpid)
    started: float = field(default_factory=time.time)
    total_seconds: float = 0.0
    stage_seconds: dict[str, float] = field(default_factory=dict)
    stage_calls: dict[str, int] = field(default_factory=dict)
    bytes_read: int = 0
    bytes_written: int = 0
    cadences: int = 0
    products: int = 0

    @property
    def io_seconds(self) -> float:
        """Seconds reading input files and writing output files."""
        return sum(self.stage_seconds.get(stage, 0.0) for stage in IO_STAGES)

    @property
    def compute_seconds(self) -> float:
        """Seconds not spent on file I/O."""
        return self.total_seconds - self.io_seconds

    @property
    def other_seconds(self) -> float:
        """Seconds outside every timed stage."""
        return self.total_seconds - sum(self.stage_seconds.values())

    def to_dict(self) -> dict:
        """Plain-data form of this record, including the derived I/O and compute seconds."""
        record = asdict(self)
        record["io_seconds"] = self.io_seconds
        record["compute_seconds"] = self.compute_seconds
        return record


def _megabytes_per_second(n_bytes: int, seconds: float) -> str:
    if seconds <= 0:
        return "n/a"
    return f"{n_bytes / 1e6 / seconds:.1f} MB/s"


def summarize_timings(records: Iterable[CutoutTiming], wall_seconds: float, nprocs: int = 1) -> str:
    """
    Describe how the time of a set of cutouts was spent.

    Parameters
    ----------
    records : iterable of CutoutTiming
        One record per cutout processed.
    wall_seconds : float
        Wall-clock seconds the parent process took for the whole set.
    nprocs : int
        Number of worker processes.

    Returns
    -------
    summary : str
        A few lines giving the throughput; the share of the available worker time
        (`wall_seconds * nprocs`) that workers spent on cutouts, the rest being start-up, waiting
        and passing results between processes; the split of worker time between computation and
        file I/O, with read and write rates; and the share of worker time in each stage.
    """
    records = list(records)
    if len(records) == 0:
        return "no cutouts were processed"
    worker_seconds = sum(record.total_seconds for record in records)
    if worker_seconds <= 0:
        return f"{len(records)} cutouts took no measurable time"

    def share(seconds: float) -> str:
        return f"{100 * seconds / worker_seconds:.1f}%"

    stage_seconds: dict[str, float] = {}
    for record in records:
        for stage, seconds in record.stage_seconds.items():
            stage_seconds[stage] = stage_seconds.get(stage, 0.0) + seconds
    stage_seconds["other"] = sum(record.other_seconds for record in records)
    io_seconds = sum(record.io_seconds for record in records)
    read_seconds = stage_seconds.get("read", 0.0)
    write_seconds = stage_seconds.get("write", 0.0)
    bytes_read = sum(record.bytes_read for record in records)
    bytes_written = sum(record.bytes_written for record in records)
    products = sum(record.products for record in records)

    lines = [f"{len(records)} cutouts, {worker_seconds:.2f} s of worker time"]
    if wall_seconds > 0:
        lines[0] += (
            f" in {wall_seconds:.2f} s"
            f" ({60 * len(records) / wall_seconds:.1f} cutouts/min,"
            f" {nprocs} worker{'s' if nprocs != 1 else ''}"
            f" {100 * worker_seconds / (wall_seconds * nprocs):.0f}% busy)"
        )
    if products > 0:
        lines[0] += f"; {1e3 * worker_seconds / products:.2f} ms per fit or light curve"
    lines.append(
        f"compute {share(worker_seconds - io_seconds)}, I/O {share(io_seconds)}"
        f" (read {share(read_seconds)} at {_megabytes_per_second(bytes_read, read_seconds)},"
        f" write {share(write_seconds)} at {_megabytes_per_second(bytes_written, write_seconds)})"
    )
    lines.append(
        "stages: "
        + ", ".join(
            f"{stage} {share(seconds)}"
            for stage, seconds in sorted(stage_seconds.items(), key=lambda item: -item[1])
        )
    )
    return "\n  ".join(lines)


def append_timing_records(path: Path, records: Iterable[CutoutTiming]) -> None:
    """Append records to a file as JSON Lines: one JSON object per record per line."""
    with open(path, "a") as file:
        for record in records:
            file.write(json.dumps(record.to_dict()) + "\n")
