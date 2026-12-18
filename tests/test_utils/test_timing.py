"""Tests for `tglc.utils.timing`."""

import json
from pathlib import Path
import pickle

from hypothesis import given, strategies as st
import pytest

from tglc.utils import timing
from tglc.utils.timing import CutoutTiming, StageTimer, append_timing_records, summarize_timings


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch):
    """Replace the timer's clock with one that only moves when the test advances it."""

    class Clock:
        now = 100.0

        def advance(self, seconds: float) -> None:
            self.now += seconds

    clock = Clock()
    monkeypatch.setattr(timing.time, "perf_counter", lambda: clock.now)
    return clock


def test_stage_timer_accumulates_seconds_and_calls(fake_clock):
    timer = StageTimer()

    for seconds in (1.0, 2.5):
        with timer.stage("qr"):
            fake_clock.advance(seconds)
    fake_clock.advance(10.0)  # outside every stage
    with timer.stage("read"):
        fake_clock.advance(0.25)

    assert timer.seconds == {"qr": 3.5, "read": 0.25}
    assert timer.calls == {"qr": 2, "read": 1}


def test_stage_timer_counts_a_stage_that_raises(fake_clock):
    timer = StageTimer()

    def fail_after_two_seconds():
        with timer.stage("svd"):
            fake_clock.advance(2.0)
            raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        fail_after_two_seconds()

    assert timer.seconds == {"svd": 2.0}
    assert timer.calls == {"svd": 1}


def test_stage_timer_synchronizes_before_stopping_the_clock(fake_clock):
    """Work still queued on a GPU at the end of a stage must be charged to that stage."""
    timer = StageTimer(synchronize=lambda: fake_clock.advance(4.0))

    with timer.stage("qr"):
        fake_clock.advance(1.0)

    assert timer.seconds == {"qr": 5.0}


def _record(**settings) -> CutoutTiming:
    defaults = {
        "step": "epsfs",
        "name": "source_0_0.fits",
        "total_seconds": 10.0,
        "stage_seconds": {"read": 1.0, "qr": 6.0, "svd": 1.5, "write": 0.5},
        "stage_calls": {"read": 1, "qr": 4, "svd": 4, "write": 1},
        "bytes_read": 50_000_000,
        "bytes_written": 2_000_000,
        "cadences": 4,
        "products": 4,
    }
    defaults.update(settings)
    return CutoutTiming(**defaults)


def test_cutout_timing_splits_io_from_compute():
    record = _record()

    assert record.io_seconds == 1.5
    assert record.compute_seconds == 8.5
    assert record.other_seconds == 1.0


@given(
    st.dictionaries(
        st.sampled_from(["read", "write", "qr", "svd", "mask", "extract"]),
        st.floats(0, 1e4),
    ),
    st.floats(0, 1e3),
)
def test_cutout_timing_io_compute_and_other_account_for_all_time(stage_seconds, untimed_seconds):
    total = sum(stage_seconds.values()) + untimed_seconds
    record = _record(total_seconds=total, stage_seconds=stage_seconds)

    assert record.io_seconds + record.compute_seconds == pytest.approx(total)
    assert record.other_seconds == pytest.approx(untimed_seconds, abs=1e-9 * max(total, 1))
    assert record.io_seconds == pytest.approx(
        stage_seconds.get("read", 0.0) + stage_seconds.get("write", 0.0)
    )


def test_cutout_timing_survives_pickling_between_processes():
    record = _record(device="gpu:1")

    assert pickle.loads(pickle.dumps(record)) == record


def test_summarize_timings():
    records = [_record(), _record(name="source_0_1.fits")]

    summary = summarize_timings(records, wall_seconds=8.0, nprocs=4)

    lines = summary.split("\n  ")
    # 20 s of work in 8 s by 4 workers: 32 worker-seconds available, 62.5% used
    assert lines[0] == (
        "2 cutouts, 20.00 s of worker time in 8.00 s (15.0 cutouts/min, 4 workers 62% busy);"
        " 2500.00 ms per fit or light curve"
    )
    # 2 s reading 100 MB, 1 s writing 4 MB
    assert lines[1] == (
        "compute 85.0%, I/O 15.0% (read 10.0% at 50.0 MB/s, write 5.0% at 4.0 MB/s)"
    )
    assert lines[2] == "stages: qr 60.0%, svd 15.0%, read 10.0%, other 10.0%, write 5.0%"


def test_summarize_timings_without_any_records_or_time():
    assert summarize_timings([], 1.0) == "no cutouts were processed"
    assert "no measurable time" in summarize_timings([_record(total_seconds=0.0)], 1.0)


def test_summarize_timings_without_writes_or_products():
    """Light curves that all exist already are extracted but not written."""
    record = _record(
        step="lightcurves",
        stage_seconds={"read": 1.0, "extract": 9.0},
        bytes_written=0,
        products=0,
    )

    summary = summarize_timings([record], wall_seconds=10.0)

    assert "write 0.0% at n/a" in summary
    assert "per fit or light curve" not in summary


def test_append_timing_records_writes_json_lines(tmp_path: Path):
    timing_file = tmp_path / "timing.jsonl"

    append_timing_records(timing_file, [_record()])
    append_timing_records(timing_file, [_record(name="source_0_1.fits", device="gpu:0")])

    rows = [json.loads(line) for line in timing_file.read_text().splitlines()]
    assert [row["name"] for row in rows] == ["source_0_0.fits", "source_0_1.fits"]
    assert rows[1]["device"] == "gpu:0"
    assert rows[0]["stage_seconds"]["qr"] == 6.0
    assert rows[0]["io_seconds"] == 1.5
    assert rows[0]["compute_seconds"] == 8.5
    assert rows[0]["bytes_read"] == 50_000_000
