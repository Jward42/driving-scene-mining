from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from pydantic import ValidationError

from dsm.bench import gpu, quality, series
from dsm.bench.backends import TorchBackend, image_tower, input_size, release
from dsm.bench.clock import StageClock, percentile
from dsm.bench.config import BenchConfig, RunSpec, load_config, stream_ids
from dsm.bench.passes import (
    STAGES,
    ShardSink,
    loader_pass,
    make_loader,
    model_pass,
    read_files,
    stored_pass,
    timed_pass,
)
from dsm.bench.report import (
    ACCURACY_BUDGET_POINTS,
    build_record,
    pipeline_like_run,
    render,
    summarise_run,
)
from dsm.embed import store
from dsm.label.prompts import LABEL_TYPES


class Time:
    """A clock that only moves when something says how long it took."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def spend(self, seconds: float) -> None:
        self.t += seconds


# ---------------------------------------------------------------- clock


def test_stage_clock_charges_queued_work_to_the_stage_that_queued_it() -> None:
    time = Time()
    queued = [0.0]

    def settle() -> None:  # the device finishes what was queued
        time.spend(queued[0])
        queued[0] = 0.0

    clock = StageClock(settle=settle, now=time)
    with clock.stage("model"):
        time.spend(0.1)  # the call returns quickly
        queued[0] = 2.0  # but leaves two seconds of work behind
    with clock.stage("to_host"):
        time.spend(0.3)
    assert clock.totals() == pytest.approx({"model": 2.1, "to_host": 0.3})


def test_stage_clock_without_settle_charges_the_wrong_stage() -> None:
    # The reason settle exists: without it the queued work shows up wherever something
    # first waits for the device.
    time = Time()
    clock = StageClock(settle=None, now=time)
    with clock.stage("model"):
        time.spend(0.1)
    with clock.stage("to_host"):
        time.spend(2.0 + 0.3)
    assert clock.totals()["model"] == pytest.approx(0.1)


def test_stage_clock_keeps_laps_and_resets() -> None:
    time = Time()
    clock = StageClock(now=time)
    for seconds in (1.0, 3.0):
        with clock.stage("model"):
            time.spend(seconds)
    assert clock.laps["model"] == pytest.approx([1.0, 3.0])
    clock.reset()
    assert clock.totals() == {}


def test_stage_clock_records_a_stage_that_raised() -> None:
    time = Time()
    clock = StageClock(now=time)
    with pytest.raises(RuntimeError), clock.stage("model"):
        time.spend(1.5)
        raise RuntimeError("out of memory")
    assert clock.totals() == pytest.approx({"model": 1.5})


def test_percentile_interpolates_between_order_statistics() -> None:
    values = [4.0, 1.0, 3.0, 2.0]
    assert percentile(values, 0) == 1.0
    assert percentile(values, 100) == 4.0
    assert percentile(values, 50) == pytest.approx(2.5)
    assert percentile(values, 99) == pytest.approx(3.97)
    assert percentile([7.0], 99) == 7.0


@pytest.mark.parametrize(("values", "q"), [([], 50), ([1.0], -1), ([1.0], 101)])
def test_percentile_rejects_what_has_no_answer(values: list[float], q: float) -> None:
    with pytest.raises(ValueError):
        percentile(values, q)


# ---------------------------------------------------------------- gpu sampling


def test_parse_line_reads_two_numbers_and_nothing_else() -> None:
    assert gpu.parse_line("87, 4210\n") == (87.0, 4210.0)
    assert gpu.parse_line("[N/A], 4210") is None
    assert gpu.parse_line("utilization.gpu [%], memory.used [MiB]") is None
    assert gpu.parse_line("87") is None


def test_summarise_gives_mean_and_peaks() -> None:
    usage = gpu.summarise([(10.0, 100.0), (30.0, 400.0), (20.0, 300.0)])
    assert usage == gpu.GpuUsage(3, 20.0, 30.0, 400.0)
    assert gpu.summarise([]) == gpu.GpuUsage(0, None, None, None)


def test_sampler_reads_a_command_and_can_restrict_to_a_window() -> None:
    time = Time()
    script = "printf '10, 100\\n90, 900\\n'; sleep 30"
    sampler = gpu.GpuSampler(command=["sh", "-c", script], now=time)
    with sampler:
        for _ in range(200):  # until the two lines were read
            if len(sampler._samples) == 2:
                break
            import time as real

            real.sleep(0.02)
    assert sampler.usage() == gpu.GpuUsage(2, 50.0, 90.0, 900.0)
    # Both samples were stamped with the fake clock's reading, 0.0.
    assert sampler.usage(between=(-1.0, 1.0)).samples == 2
    assert sampler.usage(between=(5.0, 6.0)) == gpu.GpuUsage(0, None, None, None)


def test_query_names_one_device_when_given_one() -> None:
    assert gpu.query() == gpu.QUERY
    assert gpu.query("GPU-abc")[-1] == "--id=GPU-abc"
    assert gpu.query("GPU-abc")[:-1] == gpu.QUERY


def test_sampler_without_the_tool_gives_no_samples() -> None:
    with gpu.GpuSampler(command=["this-command-does-not-exist-anywhere"]) as sampler:
        pass
    assert sampler.usage().samples == 0


# ---------------------------------------------------------------- config


def config_dict(**changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "images": 512,
        "shard_size": 128,
        "warmup_shards": 2,
        "repeats": 2,
        "model_only_images": 128,
        "loader": [{"batch_size": 8, "workers": 2}],
        "loader_repeats": 2,
        "baseline": "a",
        "runs": [
            {"name": "a", "precision": "fp32", "batch_size": 32, "workers": 2},
            {"name": "b", "precision": "fp16", "batch_size": 64, "workers": 2},
        ],
    }
    return {**base, **changes}


def one_run(**changes: object) -> list[dict[str, object]]:
    return [{"name": "a", "precision": "fp32", "batch_size": 32, "workers": 2, **changes}]


def test_config_accepts_a_consistent_description() -> None:
    config = BenchConfig(**config_dict())  # type: ignore[arg-type]
    assert config.run("b").batch_size == 64
    assert (config.warmup_images, config.timed_images) == (256, 256)
    # The window opens on a store-file boundary: after 8 batches of 32, after 4 of 64.
    assert config.skip_batches(config.run("a")) == 8
    assert config.skip_batches(config.run("b")) == 4
    with pytest.raises(KeyError):
        config.run("c")


def busy_then_idle(readings: list[float | None]):  # type: ignore[no-untyped-def]
    """A sampler of the idle device that gives one reading per call, and fake time."""
    slept: list[float] = []
    left = iter(readings)

    def sample() -> gpu.GpuUsage:
        mean = next(left)
        return gpu.GpuUsage(0 if mean is None else 15, mean, mean, None if mean is None else 2000.0)

    return sample, slept, lambda: sum(slept)


def test_a_run_starts_at_once_on_an_idle_device() -> None:
    sample, slept, now = busy_then_idle([4.0])
    usage, checks = gpu.wait_until_quiet(sample, 10.0, 600.0, now=now, sleep=slept.append)
    assert (usage.utilisation_mean, checks, slept) == (4.0, 1, [])
    # At the limit is idle enough.
    sample, slept, now = busy_then_idle([10.0])
    assert gpu.wait_until_quiet(sample, 10.0, 0.0, now=now, sleep=slept.append)[1] == 1


def test_a_run_waits_for_a_busy_device_and_reports_the_sample_that_passed() -> None:
    sample, slept, now = busy_then_idle([39.0, 22.0, 6.0])
    usage, checks = gpu.wait_until_quiet(
        sample, 10.0, 600.0, pause_seconds=20.0, now=now, sleep=slept.append
    )
    assert (usage.utilisation_mean, checks, slept) == (6.0, 3, [20.0, 20.0])


def test_a_run_gives_up_on_a_device_that_stays_busy() -> None:
    sample, slept, now = busy_then_idle([39.0] * 10)
    with pytest.raises(gpu.BusyDevice, match="39% before the run, above the 10%.*4 samples"):
        gpu.wait_until_quiet(sample, 10.0, 50.0, pause_seconds=20.0, now=now, sleep=slept.append)
    # Two whole pauses fit into 50 seconds, and the rest of the wait is used for a last one.
    assert slept == [20.0, 20.0, 10.0]
    # A wait shorter than a pause still gives a second sample.
    sample, slept, now = busy_then_idle([39.0, 6.0])
    assert gpu.wait_until_quiet(sample, 10.0, 15.0, now=now, sleep=slept.append)[1] == 2
    assert slept == [15.0]
    # No waiting at all: one sample decides.
    sample, slept, now = busy_then_idle([39.0])
    with pytest.raises(gpu.BusyDevice, match="1 samples"):
        gpu.wait_until_quiet(sample, 10.0, 0.0, now=now, sleep=slept.append)


def test_a_device_that_cannot_be_sampled_is_not_taken_for_idle() -> None:
    # One sample that could not be taken is tried again, like one that was too high.
    sample, slept, now = busy_then_idle([None, 4.0])
    assert gpu.wait_until_quiet(sample, 10.0, 600.0, now=now, sleep=slept.append)[1] == 2
    # A device that never gives a sample is not idle as far as anyone can show.
    sample, slept, now = busy_then_idle([None] * 5)
    with pytest.raises(gpu.BusyDevice, match="cannot be sampled.*3 samples"):
        gpu.wait_until_quiet(sample, 10.0, 40.0, now=now, sleep=slept.append)
    sample, slept, now = busy_then_idle([39.0, None])
    with pytest.raises(gpu.BusyDevice, match="cannot be sampled"):
        gpu.wait_until_quiet(sample, 10.0, 20.0, now=now, sleep=slept.append)


def test_asking_for_an_idle_device_is_part_of_the_settings_only_when_asked() -> None:
    plain = BenchConfig(**config_dict())  # type: ignore[arg-type]
    run = plain.run("a")
    # A result measured before the check existed still counts for a config without it.
    assert "quiet" not in plain.settings(run)
    quiet = BenchConfig(**config_dict(quiet={"max_utilisation": 10}))  # type: ignore[arg-type]
    assert quiet.settings(run)["quiet"] == {"max_utilisation": 10.0, "wait_seconds": 600.0}
    assert quiet.settings(run) != plain.settings(run)
    with pytest.raises(ValidationError):
        BenchConfig(**config_dict(quiet={"max_utilisation": 101}))  # type: ignore[arg-type]


def test_settings_hold_what_decides_the_numbers_and_not_the_description() -> None:
    config = BenchConfig(**config_dict())  # type: ignore[arg-type]
    run = config.run("a")
    renamed = run.model_copy(update={"note": "other words", "control": True})
    assert config.settings(run) == config.settings(renamed)
    assert config.settings(run) != config.settings(run.model_copy(update={"workers": 4}))
    longer = BenchConfig(**config_dict(repeats=3))  # type: ignore[arg-type]
    assert longer.settings(run) != config.settings(run)


@pytest.mark.parametrize(
    "changes",
    [
        {"baseline": "zzz"},
        {"images": 500},  # not a multiple of the shard size
        {"shard_size": 100, "images": 500},  # a batch size does not divide the shard
        {"loader": [{"batch_size": 48, "workers": 2}]},
        {"loader": [{"batch_size": 128, "workers": 2}]},  # two rounds: one after the skipped
        {"warmup_shards": 0},
        {"warmup_shards": 4},  # nothing left to time
        {"warmup_shards": 1},  # 128 images; two workers hold 256 at a batch size of 64
        {"repeats": 0},
        {"runs": [*one_run(), *one_run(precision="fp16")]},  # the same name twice
        {"runs": one_run(control=True)},  # the baseline cannot be a control
        {"runs": one_run(precision="fp16", backend="tensorrt", env="accel", compile="default")},
        {"runs": one_run(backend="onnxruntime")},  # not installed in the main environment
        {"runs": one_run(precision="int8")},
        *[{"runs": one_run(name=name), "baseline": name} for name in ("a b", "..", ".", "a.b")],
        {"runs": one_run(name="x/y"), "baseline": "x/y"},
    ],
)
def test_config_rejects_what_would_make_runs_incomparable(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        BenchConfig(**config_dict(**changes))  # type: ignore[arg-type]


def test_stream_takes_the_dev_role_first_and_fills_from_the_pool() -> None:
    dev = ["d2", "d1"]
    pool = ["p3", "p1", "p2"]
    assert stream_ids(dev, pool, 2) == ["d1", "d2"]
    assert stream_ids(dev, pool, 1) == ["d1"]
    assert stream_ids(dev, pool, 4) == ["d1", "d2", "p1", "p2"]
    with pytest.raises(ValueError, match="fewer"):
        stream_ids(dev, pool, 6)
    with pytest.raises(ValueError, match="share"):
        stream_ids(dev, ["d1", "p1"], 3)


def test_committed_config_holds_the_pipeline_setting_and_a_plain_baseline() -> None:
    config = load_config(Path("configs/bench.yaml"))
    raw = yaml.safe_load(Path("configs/bench.yaml").read_text(encoding="utf-8"))
    assert all(run.get("note") for run in raw["runs"])
    pipeline = pipeline_like_run(config, {run.name: {} for run in config.runs})
    assert pipeline is not None
    baseline = config.run(config.baseline)
    assert (baseline.backend, baseline.precision, baseline.compile) == ("torch", "fp32", None)
    assert config.runs[0].name == config.baseline
    # The same setting once more in the second environment tells the environment apart
    # from the runtime; and every run can be held against its own loader measured alone.
    twins = [
        run
        for run in config.runs
        if run.control
        and run.env == "accel"
        and run.settings() == {**config.run(pipeline).settings(), "env": "accel"}
    ]
    assert len(twins) == 1
    measured_alone = {(entry.batch_size, entry.workers) for entry in config.loader}
    assert {(run.batch_size, run.workers) for run in config.runs} <= measured_alone
    assert config.loader_repeats >= 3 and config.repeats >= 3


# ---------------------------------------------------------------- passes


class TimedBatches:
    """Batches that take ``wait`` to arrive; finding the end takes ``shutdown``."""

    def __init__(self, time: Time, n: int, size: int, wait: float, shutdown: float = 0.0):
        self._time, self._n, self._size, self._wait, self._shutdown = (
            time,
            n,
            size,
            wait,
            shutdown,
        )

    def __iter__(self):  # type: ignore[no-untyped-def]
        for index in range(self._n):
            self._time.spend(self._wait)
            yield torch.full((self._size, 2), float(index))
        self._time.spend(self._shutdown)


class TimedEncoder:
    def __init__(self, time: Time, seconds: float) -> None:
        self._time, self._seconds = time, seconds
        self.calls = 0

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        self._time.spend(self._seconds)
        self.calls += 1
        return pixels + 1.0


class TimedSink:
    def __init__(self, time: Time, seconds: float) -> None:
        self._time, self._seconds = time, seconds
        self.rows: list[np.ndarray] = []

    def add(self, rows: np.ndarray) -> None:
        self._time.spend(self._seconds)
        self.rows.append(rows)


def test_timed_pass_times_only_what_follows_the_skipped_batches() -> None:
    time = Time()
    sink = TimedSink(time, 0.5)
    result = timed_pass(
        TimedBatches(time, n=10, size=4, wait=1.0, shutdown=60.0),
        TimedEncoder(time, 2.0),
        sink,
        skip_batches=3,
        device=torch.device("cpu"),
        settle=None,
        now=time,
    )
    assert result.images == 7 * 4
    assert result.skipped_batches == 3
    assert result.startup_seconds == pytest.approx(1.0)  # the wait for the first batch
    # Seven batches of 1.0 + 2.0 + 0.5 seconds; the minute of shutdown is not in it.
    assert result.seconds == pytest.approx(7 * 3.5)
    assert result.window == pytest.approx((3 * 3.5, 10 * 3.5))
    assert result.stages == pytest.approx(
        {"wait_data": 7.0, "to_device": 0.0, "model": 14.0, "to_host": 0.0, "write": 3.5}
    )
    assert set(result.stages) == set(STAGES)
    assert result.unaccounted_seconds == pytest.approx(0.0)
    assert result.images_per_second == pytest.approx(28 / 24.5)
    assert result.half_images_per_second == pytest.approx((4 / 3.5, 4 / 3.5))
    assert result.model_batch_seconds == pytest.approx((2.0,) * 7)
    assert len(sink.rows) == 10  # skipped batches are still embedded and written


class Slowing:
    """Batches that arrive after the waits given, one each."""

    def __init__(self, time: Time, waits: list[float]) -> None:
        self._time, self._waits = time, waits

    def __iter__(self):  # type: ignore[no-untyped-def]
        for wait in self._waits:
            self._time.spend(wait)
            yield torch.ones(2, 2)


def test_timed_pass_shows_a_loader_that_runs_out_of_stock_in_its_second_half() -> None:
    time = Time()
    result = timed_pass(
        Slowing(time, [1.0, 1.0, 1.0, 3.0, 3.0]),  # prepared batches, then the true pace
        TimedEncoder(time, 1.0),
        TimedSink(time, 0.0),
        skip_batches=1,
        device=torch.device("cpu"),
        settle=None,
        now=time,
    )
    # Four timed batches of two images: 2 s each in the first half, 4 s each in the second.
    assert result.half_images_per_second == pytest.approx((1.0, 0.5))
    assert result.images_per_second == pytest.approx(8 / 12)
    # A single timed batch has no halves; both are the rate of the window.
    single = timed_pass(
        Slowing(time, [1.0, 1.0]),
        TimedEncoder(time, 1.0),
        TimedSink(time, 0.0),
        skip_batches=1,
        device=torch.device("cpu"),
        settle=None,
        now=time,
    )
    assert single.half_images_per_second == pytest.approx((1.0, 1.0))


class FileSink:
    """A sink whose time goes into finishing a store file, every ``per_file`` batches."""

    def __init__(self, time: Time, per_file: int, seconds: float) -> None:
        self._time, self._per_file, self._seconds = time, per_file, seconds
        self._batches = 0

    def add(self, rows: np.ndarray) -> None:
        self._batches += 1
        if self._batches % self._per_file == 0:
            self._time.spend(self._seconds)


def test_a_window_opened_on_a_file_boundary_holds_the_writes_of_its_own_images_only() -> None:
    time = Time()
    result = timed_pass(
        TimedBatches(time, n=6, size=4, wait=1.0),
        TimedEncoder(time, 1.0),
        FileSink(time, per_file=2, seconds=10.0),
        skip_batches=2,  # exactly the first file
        device=torch.device("cpu"),
        settle=None,
        now=time,
    )
    # Three files are written in the pass; the two of the 16 counted images are timed.
    assert result.images == 16
    assert result.stages["write"] == pytest.approx(20.0)
    assert result.seconds == pytest.approx(4 * 2.0 + 20.0)


def test_timed_pass_rows_are_the_normalised_features_in_order() -> None:
    time = Time()
    sink = TimedSink(time, 0.0)
    pixels = [
        torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        torch.tensor([[1.0, 1.0], [1.0, -3.0]]),
        torch.tensor([[3.0, 4.0], [-4.0, 3.0]]),
    ]
    timed_pass(
        pixels,
        TimedEncoder(time, 1.0),  # features are the pixels plus one
        sink,
        skip_batches=1,
        device=torch.device("cpu"),
        settle=None,
        now=time,
    )
    rows = np.concatenate(sink.rows)
    features = torch.cat(pixels).numpy() + 1.0
    expected = features / np.linalg.norm(features, axis=1, keepdims=True)
    assert rows.dtype == np.float32
    # Six different directions: a row in the wrong place cannot pass.
    assert np.allclose(rows, expected, atol=1e-6)
    assert len({tuple(np.round(row, 3)) for row in rows}) == 6


def test_timed_pass_calls_settle_so_that_stages_add_up() -> None:
    time = Time()
    settles = [0]

    def settle() -> None:
        settles[0] += 1
        time.spend(0.25)  # a quarter second of device work drains at every stage end

    result = timed_pass(
        TimedBatches(time, n=4, size=1, wait=1.0),
        TimedEncoder(time, 1.0),
        TimedSink(time, 0.0),
        skip_batches=1,
        device=torch.device("cpu"),
        settle=settle,
        now=time,
    )
    assert result.unaccounted_seconds == pytest.approx(0.0)
    assert result.stages["model"] == pytest.approx(3 * 1.25)
    assert result.seconds == pytest.approx(3 * (1.0 + 1.0 + 5 * 0.25))
    assert settles[0] == 4 * 5 + 1  # five stages per batch, and the wait that found the end


@pytest.mark.parametrize("skip", [0, -1])
def test_timed_pass_refuses_to_time_the_first_batch(skip: int) -> None:
    time = Time()
    with pytest.raises(ValueError, match="start-up"):
        timed_pass(
            TimedBatches(time, n=3, size=1, wait=1.0),
            TimedEncoder(time, 1.0),
            TimedSink(time, 0.0),
            skip_batches=skip,
            device=torch.device("cpu"),
            settle=None,
            now=time,
        )


def test_timed_pass_needs_batches_after_the_skipped_ones() -> None:
    time = Time()
    with pytest.raises(ValueError, match="none left"):
        timed_pass(
            TimedBatches(time, n=3, size=1, wait=1.0),
            TimedEncoder(time, 1.0),
            TimedSink(time, 0.0),
            skip_batches=3,
            device=torch.device("cpu"),
            settle=None,
            now=time,
        )


def test_loader_pass_measures_the_window_and_the_startup() -> None:
    time = Time()
    images, seconds, startup = loader_pass(
        TimedBatches(time, n=6, size=8, wait=2.0, shutdown=60.0), skip_batches=2, now=time
    )
    assert (images, seconds, startup) == (32, pytest.approx(8.0), pytest.approx(2.0))
    with pytest.raises(ValueError, match="start-up"):
        loader_pass(TimedBatches(time, n=6, size=8, wait=2.0), skip_batches=0, now=time)
    with pytest.raises(ValueError, match="none left"):
        loader_pass(TimedBatches(time, n=2, size=8, wait=2.0), skip_batches=2, now=time)


class Rounds:
    """Batches as workers deliver them: ``per_round`` together, then a pause."""

    def __init__(self, time: Time, n: int, per_round: int, pause: float) -> None:
        self._time, self._n, self._per_round, self._pause = time, n, per_round, pause

    def __iter__(self):  # type: ignore[no-untyped-def]
        for index in range(self._n):
            if index % self._per_round == 0:
                self._time.spend(self._pause)
            yield torch.ones(8, 2)


def test_loader_pass_times_whole_rounds_only() -> None:
    # Three workers deliver three batches every six seconds: 4 images per second. Eleven
    # batches are three rounds and two batches of a fourth, which arrive with no time
    # passing; a window to the last batch would count them as if they had cost nothing.
    time = Time()
    images, seconds, _ = loader_pass(
        Rounds(time, n=11, per_round=3, pause=6.0), skip_batches=3, round_batches=3, now=time
    )
    assert images / seconds == pytest.approx(4.0)
    assert (images, seconds) == (48, pytest.approx(12.0))
    cut_anywhere = loader_pass(
        Rounds(Time(), n=11, per_round=3, pause=6.0), skip_batches=3, round_batches=1
    )
    assert cut_anywhere[0] == 64  # the same stream, two free batches more
    with pytest.raises(ValueError, match="whole rounds of 3"):
        loader_pass(Rounds(time, n=5, per_round=3, pause=6.0), skip_batches=3, round_batches=3)
    with pytest.raises(ValueError, match="at least one"):
        loader_pass(Rounds(time, n=5, per_round=3, pause=6.0), skip_batches=3, round_batches=0)


def test_model_pass_times_exactly_the_batches_asked_for() -> None:
    time = Time()
    encoder = TimedEncoder(time, 2.0)
    result = model_pass(
        torch.ones(4, 2), encoder, n_batches=5, device=torch.device("cpu"), settle=None, now=time
    )
    assert encoder.calls == 6  # one in front that is not timed
    assert result.images == 20
    assert result.seconds == pytest.approx(10.0)
    assert result.stages["wait_data"] == 0.0


def test_shard_sink_writes_shards_whatever_the_batch_size(tmp_path: Path) -> None:
    ids = [f"img{i:02d}" for i in range(10)]
    rows = np.eye(10, 4, dtype=np.float32) + 1.0
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    sink = ShardSink(tmp_path / "store", "model", 4, ids, shard_size=4)
    for start in range(0, 10, 3):  # batches of three against shards of four, four and two
        sink.add(rows[start : start + 3])
    sink.close()
    stored_ids, stored = store.load(tmp_path / "store", model_id="model")
    assert stored_ids == ids
    assert np.array_equal(stored, rows)


def test_shard_sink_refuses_to_close_a_short_stream(tmp_path: Path) -> None:
    ids = [f"img{i:02d}" for i in range(8)]
    rows = np.full((6, 4), 0.5, dtype=np.float32)
    sink = ShardSink(tmp_path / "store", "model", 4, ids, shard_size=4)
    sink.add(rows)
    with pytest.raises(RuntimeError, match="before every shard"):
        sink.close()
    assert not store.is_complete(tmp_path / "store")


def test_make_loader_yields_full_batches_in_file_order(tmp_path: Path) -> None:
    paths = []
    for index in range(4):
        path = tmp_path / f"{index}.png"
        Image.new("RGB", (4, 4), (index * 10, 0, 0)).save(path)
        paths.append(path)

    def preprocess(image: Image.Image) -> torch.Tensor:
        return torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1)

    batches = list(make_loader(paths, preprocess, batch_size=2, workers=0))
    assert [tuple(b.shape) for b in batches] == [(2, 3, 4, 4), (2, 3, 4, 4)]
    assert [float(b[i, 0, 0, 0]) for b in batches for i in range(2)] == [0.0, 10.0, 20.0, 30.0]


def test_read_files_reads_every_file_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = []
    for index in range(3):
        paths.append(tmp_path / f"{index}.bin")
        paths[-1].write_bytes(b"x" * (index + 1))
    read: list[Path] = []
    original = Path.read_bytes

    def spy(path: Path) -> bytes:
        read.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", spy)
    assert read_files(paths) == 6
    assert read == paths  # the content was read, not only the size looked up
    with pytest.raises(FileNotFoundError):
        read_files([tmp_path / "missing.bin"])


class FakeSampler:
    def __init__(self) -> None:
        self.events: list[object] = []

    def __enter__(self) -> "FakeSampler":
        self.events.append("enter")
        return self

    def __exit__(self, *exc: object) -> None:
        self.events.append("exit")

    def usage(self, between: tuple[float, float] | None = None) -> object:
        self.events.append(between)
        return "usage of the window"


def test_stored_pass_writes_the_same_store_with_and_without_the_stage_clock(
    tmp_path: Path,
) -> None:
    ids = [f"img{i:02d}" for i in range(12)]
    stores = {}
    settles = {}
    for with_clock in (False, True):
        time = Time()
        count = [0]

        def settle(count: list[int] = count) -> None:
            count[0] += 1

        sampler = FakeSampler()
        store_dir = tmp_path / str(with_clock)
        result, usage = stored_pass(
            [torch.tensor([[float(i), 1.0], [1.0, float(i + 2)]]) for i in range(6)],
            TimedEncoder(time, 1.0),
            ShardSink(store_dir, "model", 2, ids, shard_size=4),
            sampler,
            skip_batches=2,  # one store file of four images
            device=torch.device("cpu"),
            settle=settle if with_clock else None,
            now=time,
        )
        # Sampled around the pass, summarised over its timed window only.
        assert sampler.events == ["enter", "exit", result.window]
        assert usage == "usage of the window"
        assert result.images == 8
        assert store.is_complete(store_dir)  # the sink was closed: every file is there
        stores[with_clock] = store.load(store_dir, model_id="model")
        settles[with_clock] = count[0]
    assert stores[False][0] == stores[True][0] == ids
    assert stores[False][1].tobytes() == stores[True][1].tobytes()
    assert (settles[False], settles[True]) == (0, 6 * 5 + 1)


# ---------------------------------------------------------------- backends


class Tower(torch.nn.Module):
    image_size = (6, 8)

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(3 * 6 * 8, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.flatten(1))  # type: ignore[no-any-return]


def test_torch_backend_runs_the_tower_without_gradients() -> None:
    tower = Tower()
    pixels = torch.randn(3, 3, 6, 8)
    for precision in ("fp32", "fp16"):  # on the CPU half precision is not switched on
        out = TorchBackend(tower, precision).encode(pixels)  # type: ignore[arg-type]
        assert not out.requires_grad
        assert torch.equal(out, tower(pixels).detach())
    assert not tower.training


def test_image_tower_and_input_size_read_the_encoder() -> None:
    tower = Tower()
    encoder = SimpleNamespace(_model=SimpleNamespace(visual=tower))
    assert image_tower(encoder) is tower  # type: ignore[arg-type]
    assert input_size(tower) == (6, 8)
    tower.image_size = 224  # type: ignore[assignment]
    assert input_size(tower) == (224, 224)


def test_release_moves_the_model_off_the_device() -> None:
    moved: list[str] = []
    encoder = SimpleNamespace(_model=SimpleNamespace(to=moved.append))
    release(encoder)  # type: ignore[arg-type]
    assert moved == ["cpu"]
    # A real module survives it and still computes.
    tower = Tower()
    release(SimpleNamespace(_model=tower))  # type: ignore[arg-type]
    assert tower(torch.randn(1, 3, 6, 8)).shape == (1, 5)


# ---------------------------------------------------------------- quality


def unit(rows: list[list[float]]) -> np.ndarray:
    matrix = np.asarray(rows, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def test_cosine_stats_of_known_rows() -> None:
    a = unit([[1, 0], [1, 0], [0, 1]])
    b = unit([[1, 0], [1, 1], [0, 1]])
    stats = quality.cosine_stats(a, b)
    assert stats.n == 3
    assert stats.minimum == pytest.approx(2**-0.5, abs=1e-6)
    assert stats.median == pytest.approx(1.0)
    with pytest.raises(ValueError):
        quality.cosine_stats(a, b[:2])
    with pytest.raises(ValueError):
        quality.cosine_stats(a[:0], b[:0])


def test_cosine_stats_do_not_depend_on_the_length_of_the_rows() -> None:
    # Stored rows are of unit length only as far as single precision goes.
    a = np.asarray([[3, 0], [2, 2], [0, 0.5]], dtype=np.float32)
    b = np.asarray([[0.999, 0], [0, 7], [0, 4]], dtype=np.float32)
    stats = quality.cosine_stats(a, b)
    assert stats.minimum == pytest.approx(2**-0.5, abs=1e-12)
    assert stats.median == 1.0
    assert quality.cosine_stats(a, a).minimum == pytest.approx(1.0, abs=1e-15)
    with pytest.raises(ValueError, match="length zero"):
        quality.cosine_stats(a, np.zeros_like(a))


def test_compare_labels_counts_changes_in_both_directions() -> None:
    classes = ["x", "y", "z"]
    class_matrix = np.eye(3, dtype=np.float32)
    truth = ["x", "y", "z", "x", "undefined", "y"]
    reference = unit([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0]])
    ours = unit([[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1], [1, 0, 0], [0, 1, 0]])
    # image 1: right -> wrong; image 2: wrong -> right; image 3: wrong -> another wrong;
    # image 4 has no ground truth and takes no part although its label changed.
    result = quality.compare_labels("t", classes, class_matrix, truth, ours, reference)
    assert result.n_scored == 5
    assert (result.changed, result.changed_to_right, result.changed_to_wrong) == (3, 1, 1)
    assert result.reference_accuracy == pytest.approx(3 / 5)
    assert result.accuracy == pytest.approx(3 / 5)
    assert result.accuracy_change_points == pytest.approx(0.0)
    with pytest.raises(ValueError):
        quality.compare_labels("t", classes, class_matrix, truth[:3], ours, reference)


def test_worst_accuracy_drop_is_the_largest_loss_and_never_negative() -> None:
    def comparison(accuracy: float) -> quality.LabelComparison:
        return quality.LabelComparison("t", 100, accuracy, 0.5, 0.80, 0.5, 0, 0, 0)

    drops = {"a": comparison(0.81), "b": comparison(0.794), "c": comparison(0.80)}
    assert quality.worst_accuracy_drop(drops) == pytest.approx(0.6)
    assert quality.worst_accuracy_drop({"a": comparison(0.9)}) == 0.0


# ---------------------------------------------------------------- series

FINGERPRINT = {
    "git_commit": "abc123",
    "git_dirty": False,
    "gpu": {"name": "Some GPU", "memory_mib": 24564},
    "cpu": "Some CPU",
    "logical_cores": 32,
    "stream_bytes": 1000,
    "lock_sha256": "lock of the main environment",
}


def test_run_dir_is_a_direct_child_of_the_output_root(tmp_path: Path) -> None:
    assert series.run_dir(tmp_path, "fp16-b32") == tmp_path / "fp16-b32"
    assert series.staging_dir(tmp_path, "fp16-b32") == tmp_path / "fp16-b32.partial"
    for name in ("..", ".", "a/b", "../other"):
        with pytest.raises(ValueError, match="directly under"):
            series.run_dir(tmp_path, name)


def staged_run(directory: Path, text: str) -> None:
    (directory / "store").mkdir(parents=True)
    (directory / "store" / "rows").write_text(text)
    (directory / series.RESULT).write_text(f'{{"of": "{text}"}}')


def test_publish_replaces_result_and_store_together(tmp_path: Path) -> None:
    final, staging = tmp_path / "a", tmp_path / "a.partial"
    staged_run(final, "old")
    staged_run(staging, "new")
    (final / "left-over").write_text("old")
    series.publish(staging, final)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a"]  # nothing left behind
    assert series.load_result(tmp_path, "a") == {"of": "new"}
    assert (final / "store" / "rows").read_text() == "new"
    assert not (final / "left-over").exists()
    # A first publication, with nothing to replace.
    staged_run(tmp_path / "b.partial", "first")
    series.publish(tmp_path / "b.partial", tmp_path / "b")
    assert series.load_result(tmp_path, "b") == {"of": "first"}


def test_publish_leaves_the_old_run_alone_when_the_new_one_is_unfinished(tmp_path: Path) -> None:
    final, staging = tmp_path / "a", tmp_path / "a.partial"
    staged_run(final, "old")
    (staging / "store").mkdir(parents=True)  # a first pass was written, then the run died
    with pytest.raises(ValueError, match="no finished run"):
        series.publish(staging, final)
    assert series.load_result(tmp_path, "a") == {"of": "old"}
    assert (final / "store" / "rows").read_text() == "old"
    assert series.load_result(tmp_path, "never-measured") is None


def test_a_swap_cut_short_between_its_renames_is_undone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    final, staging = tmp_path / "a", tmp_path / "a.partial"
    staged_run(final, "old")
    staged_run(staging, "new")
    real = series.os.replace
    calls = [0]

    def dies_on_the_second_rename(source: Path, target: Path) -> None:
        calls[0] += 1
        if calls[0] == 2:
            raise OSError("the machine went down")
        real(source, target)

    monkeypatch.setattr(series.os, "replace", dies_on_the_second_rename)
    with pytest.raises(OSError, match="went down"):
        series.publish(staging, final)
    monkeypatch.undo()
    assert not final.exists()  # the old run sits under its other name
    # The next reader finds the old run whole, result and store.
    assert series.load_result(tmp_path, "a") == {"of": "old"}
    assert (final / "store" / "rows").read_text() == "old"
    # And the staged run can still be published.
    series.publish(staging, final)
    assert series.load_result(tmp_path, "a") == {"of": "new"}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a"]


def test_a_run_has_one_writer_at_a_time(tmp_path: Path) -> None:
    with series.exclusive(tmp_path / "out", "a"):
        with pytest.raises(RuntimeError, match="another process is measuring a"):
            with series.exclusive(tmp_path / "out", "a"):
                pass
        with series.exclusive(tmp_path / "out", "b"):  # another run is not held
            pass
    with series.exclusive(tmp_path / "out", "a"):  # released when the writer is done
        pass


def test_fingerprint_names_code_machine_files_and_lock(tmp_path: Path) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_text("one")
    environment = {**FINGERPRINT, "utc": "now", "packages": {"torch": "2"}}
    first = series.fingerprint(environment, 1000, lock)
    assert set(first) == set(FINGERPRINT)
    assert {k: v for k, v in first.items() if k != "lock_sha256"} == {
        k: v for k, v in FINGERPRINT.items() if k != "lock_sha256"
    }
    lock.write_text("two")
    assert series.fingerprint(environment, 1000, lock)["lock_sha256"] != first["lock_sha256"]
    assert series.fingerprint(environment, 1001, lock)["stream_bytes"] == 1001
    assert set(series.SAME_FOR_ALL) < set(FINGERPRINT)
    assert all(path.is_file() for path in series.LOCKS.values())


def test_a_stored_result_counts_only_for_the_settings_it_was_measured_with() -> None:
    config = BenchConfig(**config_dict())  # type: ignore[arg-type]
    run = config.run("a")
    result = {"settings": config.settings(run), "stream_ids_sha256": "s", "model_id": "m"}
    assert series.stale_reason(result, config, run, "s", "m") is None
    assert "settings" in str(series.stale_reason(result, config, config.run("b"), "s", "m"))
    longer = BenchConfig(**config_dict(repeats=3))  # type: ignore[arg-type]
    assert "settings" in str(series.stale_reason(result, longer, run, "s", "m"))
    assert "stream" in str(series.stale_reason(result, config, run, "other", "m"))
    assert "encoder" in str(series.stale_reason(result, config, run, "s", "other"))
    assert "settings" in str(series.stale_reason({}, config, run, "s", "m"))


@pytest.mark.parametrize(
    ("stored", "present", "reason"),
    [
        ({}, {}, None),
        ({"git_commit": "older"}, {}, "another git commit"),
        ({"gpu": {"name": "Another GPU"}}, {}, "another gpu"),
        ({"stream_bytes": 999}, {}, "another stream bytes"),  # the same ids, other files
        ({"lock_sha256": "older lock"}, {}, "another lock sha256"),
        ({"git_dirty": True}, {}, "uncommitted"),  # no name for the code it was measured from
        ({}, {"git_dirty": True}, "uncommitted"),  # no name for the code it would continue
        ({"git_dirty": True}, {"git_dirty": True}, "uncommitted"),
    ],
)
def test_a_series_continues_only_with_results_of_the_present_code_machine_and_files(
    stored: dict[str, object], present: dict[str, object], reason: str | None
) -> None:
    config = BenchConfig(**config_dict())  # type: ignore[arg-type]
    run = config.run("a")
    result = {
        "settings": config.settings(run),
        "stream_ids_sha256": "s",
        "model_id": "m",
        "fingerprint": {**FINGERPRINT, **stored},
    }
    found = series.stale_reason(result, config, run, "s", "m", {**FINGERPRINT, **present})
    assert (found is None) if reason is None else (reason in str(found))
    # A result from before fingerprints existed is never the present one.
    del result["fingerprint"]
    assert series.stale_reason(result, config, run, "s", "m", FINGERPRINT) is not None
    # Without a present fingerprint only settings, stream and encoder are held against it.
    assert series.stale_reason(result, config, run, "s", "m") is None


ACCEL_PACKAGES = {name: "1.0" for name in series.ACCEL_ONLY_PACKAGES}
NO_ACCEL_PACKAGES = dict.fromkeys(series.ACCEL_ONLY_PACKAGES)


def test_a_process_is_told_from_the_environment_its_run_names() -> None:
    assert series.wrong_environment("main", NO_ACCEL_PACKAGES) is None
    assert series.wrong_environment("accel", ACCEL_PACKAGES) is None
    outside = series.wrong_environment("accel", NO_ACCEL_PACKAGES)
    assert outside is not None and "second environment" in outside
    partly = series.wrong_environment("accel", {**ACCEL_PACKAGES, "onnxscript": None})
    assert partly is not None and "onnxscript" in partly
    inside = series.wrong_environment("main", {**NO_ACCEL_PACKAGES, "onnx": "1.0"})
    assert inside is not None and "main environment" in inside and "onnx" in inside


def test_a_result_measured_in_the_other_environment_is_stale_whatever_its_lock() -> None:
    runs = [
        {"name": "a", "precision": "fp32", "batch_size": 32, "workers": 2},
        {"name": "b", "precision": "fp16", "batch_size": 64, "workers": 2, "env": "accel"},
    ]
    config = BenchConfig(**config_dict(runs=runs))  # type: ignore[arg-type]
    accel = config.run("b")
    result = {
        "settings": config.settings(accel),
        "stream_ids_sha256": "s",
        "model_id": "m",
        "fingerprint": dict(FINGERPRINT),
        "environment": {"extra_packages": NO_ACCEL_PACKAGES},
    }
    # The fingerprint is the present one, lock and all, and the result is refused still.
    found = series.stale_reason(result, config, accel, "s", "m", FINGERPRINT)
    assert found is not None and "second environment" in found
    assert "second environment" in str(series.stale_reason(result, config, accel, "s", "m"))
    result["environment"] = {"extra_packages": ACCEL_PACKAGES}
    assert series.stale_reason(result, config, accel, "s", "m", FINGERPRINT) is None


def test_one_table_holds_one_machine_one_set_of_files_and_one_lock_per_environment() -> None:
    accel = {**FINGERPRINT, "lock_sha256": "lock of the second environment"}
    later = {**FINGERPRINT, "git_commit": "def456"}
    envs = {"a": "main", "b": "main", "c": "accel"}
    series.mixed_series({"a": FINGERPRINT, "b": later, "c": accel}, envs)  # commits may differ
    for key, value in (("gpu", {"name": "Another GPU"}), ("cpu", "x"), ("stream_bytes", 1)):
        with pytest.raises(ValueError, match=f"same {key}"):
            series.mixed_series(
                {"a": FINGERPRINT, "b": {**FINGERPRINT, key: value}, "c": accel}, envs
            )
    with pytest.raises(ValueError, match="environment main .* different locks"):
        series.mixed_series({"a": FINGERPRINT, "b": accel, "c": accel}, envs)


def test_child_command_starts_a_run_in_its_environment_with_every_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(series.ACCEL_PYTHON_VARIABLE, raising=False)
    passthrough = ["--config", "c.yaml", "--images-root", "/data"]
    main = RunSpec(name="a", precision="fp16", batch_size=32, workers=2)
    accel = RunSpec(name="b", precision="fp16", batch_size=32, workers=2, env="accel")
    script = Path("scripts/bench_throughput.py")
    command = series.child_command(main, script, ["/venv/bin/python"], passthrough)
    assert command == ["/venv/bin/python", str(script), "run", "--name", "a", "--force"] + (
        passthrough
    )
    other = series.child_command(accel, script, ["/venv/bin/python"], passthrough)
    assert tuple(other[: len(series.ACCEL_PYTHON)]) == series.ACCEL_PYTHON
    assert "envs/accel" in other and "--locked" in other
    assert other[len(series.ACCEL_PYTHON) :] == [str(script), "run", "--name", "b", "--force"] + (
        passthrough
    )
    # An image names the interpreter of the second environment and leaves uv out of it.
    monkeypatch.setenv(series.ACCEL_PYTHON_VARIABLE, "/app/envs/accel/.venv/bin/python")
    named = series.child_command(accel, script, ["/venv/bin/python"], passthrough)
    assert named[0] == "/app/envs/accel/.venv/bin/python" and named[1] == str(script)
    assert "uv" not in named
    assert series.child_command(main, script, ["/venv/bin/python"], passthrough) == command


def test_the_pass_plan_alternates_and_starts_each_repeat_with_the_other_kind() -> None:
    assert series.pass_plan(1) == [False, True]
    plan = series.pass_plan(4)
    assert plan == [False, True, True, False, False, True, True, False]
    # Each kind sits equally late on average when the repeats are even in number.
    positions = {kind: [i for i, k in enumerate(plan) if k is kind] for kind in (False, True)}
    assert sum(positions[False]) == sum(positions[True])
    assert series.pass_plan(3)[0] is False and series.pass_plan(3).count(True) == 3


def test_measure_all_skips_current_runs_and_reports_failures() -> None:
    config = BenchConfig(
        **config_dict(  # type: ignore[arg-type]
            runs=[*one_run(), *one_run(name="b"), *one_run(name="c")]
        )
    )
    launched: list[str] = []
    said: list[str] = []

    def launch(run: RunSpec) -> int:
        launched.append(run.name)
        return 3 if run.name == "b" else 0

    failed = series.measure_all(
        config, lambda run: run.name == "c", launch, force=False, report=said.append
    )
    assert launched == ["a", "b"]  # c holds a current result; b failing does not stop a series
    assert failed == ["b"]
    assert said == ["b: FAILED with exit code 3, continuing with the next run"] + [
        "c: already measured"
    ]
    launched.clear()
    assert series.measure_all(config, lambda run: True, launch, force=True) == ["b"]
    assert launched == ["a", "b", "c"]


# ---------------------------------------------------------------- report

GPU_SAMPLES = {
    "samples": 5,
    "utilisation_mean": 90.0,
    "utilisation_max": 100.0,
    "memory_max_mib": 5000.0,
}
ENVIRONMENT = {
    "utc": "2026-01-01T20:00:00+00:00",
    "git_commit": "abc123",
    "git_dirty": True,
    "gpu": {"name": "Some GPU", "memory_mib": 24564, "cuda": "13.2"},
    "cpu": "Some CPU",
    "logical_cores": 32,
    "packages": {"torch": "2.15.0"},
    "extra_packages": {"onnx": None, "tensorrt-cu13": None},
}


def run_result(
    name: str, rate: float, batch_size: int = 32, **run_changes: object
) -> dict[str, object]:
    """A stored result whose passes run at 0.9, 1.0 and 1.2 times ``rate``."""

    def plain_pass(images_per_second: float) -> dict[str, object]:
        return {
            "images": 1000,
            "seconds": 1000 / images_per_second,
            "images_per_second": images_per_second,
            "half_images_per_second": [images_per_second + 2, images_per_second - 2],
            "startup_seconds": 7.0,
            "skipped_batches": 4,
            "gpu": dict(GPU_SAMPLES),
        }

    def staged_pass(images_per_second: float) -> dict[str, object]:
        seconds = 1000 / images_per_second
        return {
            **plain_pass(images_per_second),
            "stages": {
                "wait_data": 0.0,
                "to_device": 0.1 * seconds,
                "model": 0.8 * seconds,
                "to_host": 0.0,
                "write": 0.1 * seconds,
            },
            "unaccounted_seconds": 0.0,
            "model_batch_ms": [190.0, 200.0, 210.0],
        }

    return {
        "name": name,
        "run": {
            "name": name,
            "backend": "torch",
            "precision": "fp16",
            "batch_size": batch_size,
            "workers": 4,
            "compile": None,
            "env": "main",
            "control": False,
            "note": "a note",
            **run_changes,
        },
        "model_id": "m",
        "stream_ids_sha256": "s",
        "fingerprint": dict(FINGERPRINT),
        "idle_gpu": {**GPU_SAMPLES, "utilisation_mean": 36.0, "memory_max_mib": 900.0},
        "setup": {
            "model_load_seconds": 5.0,
            "warmup_seconds": 6.5,
            "other_seconds": 0.5,
            "total_seconds": 12.0,
        },
        "plain_passes": [plain_pass(rate * f) for f in (0.9, 1.0, 1.2)],
        "instrumented_passes": [staged_pass(rate * f * 0.5) for f in (0.9, 1.0, 1.2)],
        "max_abs_difference_to_first_pass": [0.0, 1e-7],
        "identical_to_first_pass": [True, False],
        "model_alone": {"images_per_second": rate + 20},
        "torch_peak_allocated_mib_in_passes": 4000.0,
        "environment": dict(ENVIRONMENT),
    }


def quality_block(change: float, within: bool) -> dict[str, object]:
    return {
        "cosine": {"n": 10, "minimum": 0.9991, "first_percentile": 0.9995, "median": 0.99999},
        "labels": {
            t: {"changed": 3, "n_scored": 1000, "accuracy_change_points": change}
            for t in LABEL_TYPES
        },
        "within_budget": within,
    }


def test_summarise_run_takes_the_rate_without_the_clock_and_the_shares_with_it() -> None:
    summary = summarise_run(run_result("a", 100.0))
    assert summary["images_per_second"] == pytest.approx(
        {"median": 100.0, "min": 90.0, "max": 120.0}
    )
    assert summary["instrumented_images_per_second"] == pytest.approx(
        {"median": 50.0, "min": 45.0, "max": 60.0}
    )
    assert summary["half_images_per_second"] == pytest.approx({"first": 102.0, "second": 98.0})
    assert summary["stage_share_percent"]["model"] == pytest.approx(80.0)
    assert sum(summary["stage_share_percent"].values()) == pytest.approx(100.0)
    assert summary["model_batch_ms"] == pytest.approx(
        {"batches": 9, "median": 200.0, "p99": 210.0, "per_image": 200.0 / 32}
    )
    assert summary["gpu_utilisation_mean"] == pytest.approx(90.0)
    assert summary["device_memory_peak_mib"] == 5000.0
    assert summary["max_abs_difference_to_first_pass"] == 1e-7
    assert summary["identical_to_first_pass"] is False  # one later pass differed
    assert summary["startup_seconds_median"] == 7.0
    assert summary["code"] == {"git_commit": "abc123", "git_dirty": True}
    same = run_result("a", 100.0)
    same["identical_to_first_pass"] = [True, True]
    assert summarise_run(same)["identical_to_first_pass"] is True


def test_batch_latency_is_pooled_over_the_passes_not_the_worst_pass() -> None:
    result = run_result("a", 100.0)
    passes = result["instrumented_passes"]
    passes[0]["model_batch_ms"] = [100.0] * 99 + [1000.0]  # type: ignore[index]
    passes[1]["model_batch_ms"] = [100.0] * 100  # type: ignore[index]
    passes[2]["model_batch_ms"] = [100.0] * 100  # type: ignore[index]
    # One slow batch in 300: the 99th percentile of all batches is an ordinary batch.
    # The 99th percentile of the first pass alone would be 109 ms.
    assert percentile([100.0] * 99 + [1000.0], 99) == pytest.approx(109.0)
    assert summarise_run(result)["model_batch_ms"]["p99"] == pytest.approx(100.0)


def test_summarise_run_without_gpu_samples_or_repeats() -> None:
    result = run_result("a", 100.0)
    for kind in ("plain_passes", "instrumented_passes"):
        result[kind] = result[kind][:1]  # type: ignore[index]
        result[kind][0]["gpu"] = dict.fromkeys(GPU_SAMPLES)  # type: ignore[index]
    result["max_abs_difference_to_first_pass"] = []
    result["identical_to_first_pass"] = []
    summary = summarise_run(result)
    assert summary["gpu_utilisation_mean"] is None
    assert summary["device_memory_peak_mib"] is None
    assert summary["max_abs_difference_to_first_pass"] is None
    assert summary["identical_to_first_pass"] is None


LOADER_ROW = {
    "batch_size": 256,
    "workers": 4,
    "images": 2048,
    "passes": [500.0, 512.3, 520.0],
    "images_per_second": {"median": 512.3, "min": 500.0, "max": 520.0},
    "startup_seconds": 8.0,
}


def report_record() -> dict[str, object]:
    accel_packages = {"onnxruntime-gpu": "1.32.0", "tensorrt-cu13": "11.5.0"}
    slow = run_result("slow", 100.0)
    slow["identical_to_first_pass"] = [True, True]
    mid = run_result("mid", 200.0, 256)
    fast = run_result("fast", 300.0, 256, backend="tensorrt", env="accel")
    fast["setup"] = {
        "model_load_seconds": 5.0,
        "export_seconds": 20.0,
        "engine_build_seconds": 30.5,
        "runtime_load_seconds": 1.5,
        "warmup_seconds": 2.0,
        "other_seconds": 0.25,
        "total_seconds": 59.25,
    }
    fast["environment"] = {**ENVIRONMENT, "extra_packages": accel_packages}
    starved = run_result("starved", 150.0, 256, control=True, note="on purpose")
    runs = [summarise_run(r) for r in (slow, mid, fast, starved)]
    for run in runs:
        run["quality"] = quality_block(0.0, True)
    runs[2]["quality"] = quality_block(-0.75, False)
    return {
        "model_id": "open_clip:m/p@longest",
        "prompt_version": "v5",
        "baseline": "slow",
        "pipeline_run": "mid",
        "stream_images": 3000,
        "warmup_images": 1000,
        "timed_images": 2000,
        "dev_images": 1000,
        "measured_on": "2026-01-01",
        "environment": dict(ENVIRONMENT),
        "code": [{"git_commit": "abc123", "git_dirty": True}],
        "runs": runs,
        "missing_runs": [],
        "loader": [dict(LOADER_ROW)],
        "pipeline_store": {
            "accuracy": dict.fromkeys(LABEL_TYPES, 0.7104),
            "compared_run": "mid",
            "cosine": {"n": 10, "minimum": 0.999999, "first_percentile": 1.0, "median": 1.0},
        },
    }


def section(text: str, title: str) -> str:
    return text.split(f"## {title}\n")[1].split("\n## ")[0]


def test_report_gives_both_ratios_and_keeps_controls_out_of_the_ladder() -> None:
    text = render(report_record())
    ladder, controls = section(text, "The ladder"), section(text, "Controls")
    assert "| times `slow` | times `mid` |" in ladder
    assert "| `slow` | a note | 100 (90 to 120) | 1.00 | 0.50 | 90 | 5000 |" in ladder
    assert "| `mid` | a note | 200 (180 to 240) | 2.00 | 1.00 |" in ladder
    assert "| `fast` | a note | 300 (270 to 360) | 3.00 | 1.50 |" in ladder
    assert "starved" not in ladder
    assert "| `starved` | on purpose | 150 (135 to 180) | 1.50 | 0.75 |" in controls
    assert "onnxruntime-gpu 1.32.0, tensorrt-cu13 11.5.0" in ladder
    assert "3,000 image files" in text and "first 1,000 images" in text
    assert "remaining 2,000 images" in text
    assert "36% to 36%" in text  # the load on the card before the runs


def test_report_shows_the_clock_the_halves_the_sides_and_the_set_up() -> None:
    text = render(report_record())
    time_table = section(text, "Where the time goes")
    assert "| `slow` | 0.0 | 10.0 | 80.0 | 0.0 | 10.0 | 0.00 | 50 (45 to 60) | 102 | 98 |" in (
        time_table
    )
    sides = section(text, "Each side alone")
    # mid and starved run with the loader setting that was measured alone; slow does not.
    assert "| `mid` | 200 | 220 | 512 (500 to 520) |" in sides
    assert "| `slow` | 100 | 120 | not measured |" in sides
    assert "| 256 | 4 | 512 (500 to 520) | 3 | 2,048 | 8.0 |" in sides
    latency = section(text, "Latency of a batch")
    assert "| `mid` | 256 | 9 | 200.0 | 210.0 | 0.78 |" in latency
    fresh = section(text, "Set-up when everything is built fresh")
    assert "| `slow` | 5.0 | - | - | - | 6.5 | 0.5 | 12.0 | 7.0 |" in fresh
    assert "| `fast` | 5.0 | 20.0 | 30.5 | 1.5 | 2.0 | 0.2 | 59.2 | 7.0 |" in fresh


def test_report_names_what_does_not_fit_the_reading_of_each_side_alone() -> None:
    record = report_record()
    plain = section(render(record), "Each side alone")
    assert "Above their model path alone" not in plain
    assert "far above the median" not in plain
    runs = {r["name"]: r for r in record["runs"]}
    runs["mid"]["model_path_alone_images_per_second"] = 196.4
    record["loader"][0]["images_per_second"] = {"median": 512.0, "min": 500.0, "max": 615.0}
    sides = section(render(record), "Each side alone")
    assert "Above their model path alone here: `mid` (200 against 196)." in sides
    assert (
        "The highest pass is far above the median of its row for 4 processes at batches of "
        "256 (615 against 512): such a row says little beyond its order of magnitude."
    ) in sides
    assert "the last batch of the first round of workers" in sides


def test_report_shows_a_failed_budget_the_repeats_the_code_and_what_is_missing() -> None:
    record = report_record()
    text = render(record)
    quality_table = section(text, "What the faster runs did to the output")
    assert "largest absolute difference from the first pass" in quality_table
    assert "| yes | 1.0e-07 | yes |" in quality_table  # slow: within budget, passes identical
    assert "| NO | 1.0e-07 | no |" in quality_table  # fast: over budget, one pass differed
    assert "-0.75" in text and "3 of 1,000" in text
    assert f"more than {ACCURACY_BUDGET_POINTS} points" in text
    assert "71.04% (weather)" in text
    assert "- Code: every run was measured from commit `abc123` with uncommitted changes." in text
    assert "the version of the report command that wrote this file" in text
    assert "Not measured" not in text
    # Without the optional parts the report still renders, and says what is not there.
    del record["loader"], record["pipeline_store"]
    record["pipeline_run"] = None
    record["missing_runs"] = ["later", "never"]
    record["code"] = [  # type: ignore[assignment]
        {"git_commit": "abc123", "git_dirty": True},
        {"git_commit": "def456", "git_dirty": False},
    ]
    record["runs"][1]["code"] = {"git_commit": "def456", "git_dirty": False}  # type: ignore[index]
    text = render(record)
    assert "512 (500" not in text and "it has not been measured for this report" in text
    assert "| `mid` | 200 | 220 | not measured |" in text
    assert "| `mid` | a note | 200 (180 to 240) | 2.00 | n/a |" in text
    assert "not all measured from the same code" in text
    assert "`mid` commit `def456`;" in text
    assert "- Not measured, and therefore missing above: `later`, `never`." in text
    # No run waited for an idle card: the report says that the ratios carry the load.
    assert "utilisation of 36% to 36%" in text and "No run waited for the card" in text
    # A run that was to wait for an idle card and shows a busy one contradicts itself.
    record["runs"][0]["quiet"] = {"max_utilisation": 10.0, "wait_seconds": 600.0}  # type: ignore[index]
    with pytest.raises(ValueError, match="at most 10% and its result shows 36"):
        render(record)
    # Some runs waited for an idle card and some did not: the report says which is which.
    record["runs"][0]["idle_gpu"] = dict(record["runs"][0]["idle_gpu"], utilisation_mean=7.0)  # type: ignore[index]
    record["runs"][0]["idle_checks"] = 2  # type: ignore[index]
    mixed = render(record)
    assert f"1 of the {len(record['runs'])} runs started only once" in mixed  # type: ignore[arg-type]
    assert "(1 of them had to wait" in mixed and "the others started on the card as it was" in mixed
    assert "utilisation of 7% to 36%" in mixed and "No run waited" not in mixed
    # Every run waited: the means shown are the ones the runs started at.
    for number, run in enumerate(record["runs"]):  # type: ignore[arg-type, var-annotated]
        run["quiet"] = {"max_utilisation": 10.0, "wait_seconds": 600.0}
        run["idle_gpu"] = dict(run["idle_gpu"], utilisation_mean=3.0 + number)
        run["idle_checks"] = 1 + (number == 0)
    waited = render(record)
    assert "A run started only once that mean was at most 10%" in waited
    assert f"1 of the {len(record['runs'])} runs had to wait" in waited  # type: ignore[arg-type]
    assert "No run waited" not in waited and "utilisation of 3% to" in waited
    # A machine without the sampling tool, a run of a single pass: the columns say so.
    for run in record["runs"]:  # type: ignore[attr-defined]
        run["idle_gpu"] = dict.fromkeys(GPU_SAMPLES)
        run["gpu_utilisation_mean"] = run["device_memory_peak_mib"] = None
        run["max_abs_difference_to_first_pass"] = run["identical_to_first_pass"] = None
    record["environment"] = {**ENVIRONMENT, "gpu": None}
    text = render(record)
    assert "is not known" in text and "unknown GPU" in text and "| n/a | n/a |" in text
    assert "| yes | n/a | n/a |" in text


def record_inputs() -> tuple[BenchConfig, dict, dict, list[str], list[str], dict, dict]:  # type: ignore[type-arg]
    config = BenchConfig(
        **config_dict(  # type: ignore[arg-type]
            runs=[
                {"name": "a", "precision": "fp32", "batch_size": 32, "workers": 2},
                {"name": "b", "precision": "fp16", "batch_size": 256, "workers": 16},
                {"name": "c", "precision": "fp16", "batch_size": 64, "workers": 2},
            ],
            images=30720,
            shard_size=5120,
            loader=[{"batch_size": 256, "workers": 16}],
        )
    )
    # The dev images lie scattered in the stream, and the labels come in another order
    # than the store: rows must be found by id, not by position.
    stream = [f"i{i:05d}" for i in range(config.images)]
    dev_ids = ["i00007", "i00002", "i20000"]
    truth = {t: ["y", "x", "undefined"] for t in LABEL_TYPES}
    base = np.tile(unit([[1, 1, 1]]), (config.images, 1))
    base[[2, 7, 20000]] = np.eye(3, dtype=np.float32)  # classes x, y and z
    moved = base.copy()
    moved[7] = unit([[1, 0.9, 0]])  # i00007 now reads as class x
    results = {}
    for name, rate in (("a", 100.0), ("b", 300.0)):
        run = config.run(name)
        results[name] = {
            **run_result(name, rate),
            "run": {**run.model_dump(), "note": "the note of the day it was measured"},
            "settings": config.settings(run),
            "stream_ids_sha256": store.ids_digest(stream),
        }
    embeddings = {"a": (stream, base), "b": (stream, moved)}
    matrices = {t: (["x", "y", "z"], np.eye(3, dtype=np.float32)) for t in LABEL_TYPES}
    return config, results, embeddings, stream, dev_ids, truth, matrices


def loader_record(config: BenchConfig, stream: list[str]) -> dict[str, object]:
    return {
        "rows": [dict(LOADER_ROW)],
        "settings": config.loader_settings(),
        "model_id": "m",
        "stream_ids_sha256": store.ids_digest(stream),
        "fingerprint": dict(FINGERPRINT),
    }


KWARGS = {"model_id": "m", "prompt_version": "v5"}


def test_build_record_compares_every_measured_run_with_the_baseline() -> None:
    config, results, embeddings, stream, dev_ids, truth, matrices = record_inputs()
    pipeline_rows = unit([[1, 0.9, 0], [1, 0, 0], [0, 0, 1]])  # b's rows in the order of dev_ids
    record = build_record(
        config,
        results,
        embeddings,
        stream,
        dev_ids,
        truth,
        matrices,
        loader=loader_record(config, stream),
        pipeline_dev_rows=pipeline_rows,
        **KWARGS,
    )
    assert [r["name"] for r in record["runs"]] == ["a", "b"]
    assert record["missing_runs"] == ["c"]
    assert (record["stream_images"], record["dev_images"]) == (30720, 3)
    assert (record["warmup_images"], record["timed_images"]) == (10240, 20480)
    assert record["stream_ids_sha256"] == store.ids_digest(stream)
    assert record["measured_on"] == "2026-01-01"
    assert record["code"] == [{"git_commit": "abc123", "git_dirty": True}]
    # The description is the configuration's, the provenance the stored result's.
    assert record["runs"][0]["run"]["note"] == ""
    assert record["runs"][0]["fingerprint"] == FINGERPRINT
    first, second = (r["quality"] for r in record["runs"])
    assert first["within_budget"] and first["cosine"]["minimum"] == pytest.approx(1.0)
    weather = second["labels"]["weather"]
    # Two dev images have a ground truth, both right in the baseline; one changed to wrong.
    assert (weather["n_scored"], weather["changed"], weather["changed_to_wrong"]) == (2, 1, 1)
    assert weather["reference_accuracy"] == pytest.approx(1.0)
    assert weather["accuracy_change_points"] == pytest.approx(-50.0)
    assert not second["within_budget"]
    assert second["cosine"]["n"] == 30720  # the cosine is over the whole stream
    assert record["loader"] == [LOADER_ROW]
    assert record["loader_fingerprint"] == FINGERPRINT
    # b has the extraction's settings: it is the second comparison of the ladder and the
    # run held against the pipeline's own store.
    assert record["pipeline_run"] == "b"
    assert record["pipeline_store"]["compared_run"] == "b"
    assert record["pipeline_store"]["cosine"]["minimum"] == pytest.approx(1.0)
    assert record["pipeline_store"]["accuracy"]["weather"] == pytest.approx(0.5)
    text = render(record)
    assert "Not measured, and therefore missing above: `c`." in text
    assert "| `b` | 300 | 320 | 512 (500 to 520) |" not in text  # the loader row is of 4 workers


def test_build_record_leaves_out_what_it_cannot_compare() -> None:
    config, results, embeddings, stream, dev_ids, truth, matrices = record_inputs()
    # No run with the extraction's settings: nothing to hold against the pipeline's store.
    record = build_record(
        config,
        {"a": results["a"]},
        embeddings,
        stream,
        dev_ids,
        truth,
        matrices,
        pipeline_dev_rows=np.eye(3),
        **KWARGS,
    )
    assert "pipeline_store" not in record and "loader" not in record
    assert record["pipeline_run"] is None
    # A stream without the whole dev role: the store's rows do not line up with it.
    record = build_record(
        config,
        results,
        embeddings,
        stream,
        [*dev_ids, "not-in-the-stream"],
        {t: [*v, "x"] for t, v in truth.items()},
        matrices,
        pipeline_dev_rows=np.eye(4, 3),
        **KWARGS,
    )
    assert "pipeline_store" not in record
    with pytest.raises(ValueError, match="baseline"):
        build_record(
            config, {"b": results["b"]}, embeddings, stream, dev_ids, truth, matrices, **KWARGS
        )


def test_build_record_holds_every_result_against_the_stream_selected_now() -> None:
    config, results, embeddings, stream, dev_ids, truth, matrices = record_inputs()
    # The data roles changed since the runs: the same number of images, other ids. Every
    # stored result still agrees with every other one, and none is of this stream.
    reselected = [*stream[:-1], "i99999"]
    with pytest.raises(ValueError, match="a was measured on another stream"):
        build_record(config, results, embeddings, reselected, dev_ids, truth, matrices, **KWARGS)
    with pytest.raises(ValueError, match="holds 4 images, not 30720"):
        build_record(config, results, embeddings, stream[:4], dev_ids, truth, matrices, **KWARGS)
    # A store that is not the one its result describes.
    swapped = {**embeddings, "b": (reselected, embeddings["b"][1])}
    with pytest.raises(ValueError, match="store of b holds other images"):
        build_record(config, results, swapped, stream, dev_ids, truth, matrices, **KWARGS)


def test_build_record_refuses_a_result_of_other_settings_or_another_encoder() -> None:
    config, results, embeddings, stream, dev_ids, truth, matrices = record_inputs()
    stale = {**results, "b": {**results["b"], "settings": {"run": {}, "repeats": 1}}}
    with pytest.raises(ValueError, match="b was measured with other settings"):
        build_record(config, stale, embeddings, stream, dev_ids, truth, matrices, **KWARGS)
    with pytest.raises(ValueError, match="a was measured with another encoder"):
        build_record(
            config,
            results,
            embeddings,
            stream,
            dev_ids,
            truth,
            matrices,
            model_id="x",
            prompt_version="v5",
        )


def test_build_record_refuses_to_mix_machines_files_or_a_stale_loader() -> None:
    config, results, embeddings, stream, dev_ids, truth, matrices = record_inputs()

    def build(results: dict, loader: dict | None = None) -> dict:  # type: ignore[type-arg]
        return build_record(
            config, results, embeddings, stream, dev_ids, truth, matrices, loader=loader, **KWARGS
        )

    def with_fingerprint(**changes: object) -> dict:  # type: ignore[type-arg]
        return {**results, "b": {**results["b"], "fingerprint": {**FINGERPRINT, **changes}}}

    with pytest.raises(ValueError, match="same gpu"):
        build(with_fingerprint(gpu={"name": "Another GPU"}))
    with pytest.raises(ValueError, match="same stream_bytes"):
        build(with_fingerprint(stream_bytes=999))
    with pytest.raises(ValueError, match="different locks"):
        build(with_fingerprint(lock_sha256="another lock"))
    # Another commit is allowed and shows in the record.
    later = with_fingerprint(git_commit="def456")
    later["b"]["environment"] = {**ENVIRONMENT, "git_commit": "def456", "git_dirty": False}
    assert len(build(later)["code"]) == 2

    loader = loader_record(config, stream)
    assert build(results, loader)["loader"] == [LOADER_ROW]
    for change, message in (
        ({"settings": {**config.loader_settings(), "loader_repeats": 1}}, "other settings"),
        ({"stream_ids_sha256": "another"}, "another stream or encoder"),
        ({"model_id": "another"}, "another stream or encoder"),
        ({"fingerprint": {**FINGERPRINT, "cpu": "Another CPU"}}, "same cpu"),
    ):
        with pytest.raises(ValueError, match=message):
            build(results, {**loader, **change})


def test_the_pipeline_like_run_is_a_rung_of_the_main_environment() -> None:
    def config_with(**changes: object) -> BenchConfig:
        setting = {"precision": "fp16", "batch_size": 256, "workers": 16}
        return BenchConfig(
            **config_dict(  # type: ignore[arg-type]
                runs=[*one_run(), {"name": "b", **setting, **changes}],
                images=30720,
                shard_size=5120,
                loader=[],
            )
        )

    measured = {"a": {}, "b": {}}
    assert pipeline_like_run(config_with(), measured) == "b"
    assert pipeline_like_run(config_with(), {"a": {}}) is None
    assert pipeline_like_run(config_with(control=True), measured) is None
    assert pipeline_like_run(config_with(env="accel"), measured) is None
    assert pipeline_like_run(config_with(compile="default"), measured) is None
