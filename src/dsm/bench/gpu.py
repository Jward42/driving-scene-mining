"""Sample the utilisation and the memory in use of the GPU while something runs.

The numbers come from ``nvidia-smi`` and describe the whole device, whoever uses it: a
desktop that shares the card shows up here, which is the point of sampling before a run as
well as during it. Memory of one process is not available under every driver setup, so the
peak is reported for the device, next to what was in use before the run allocated anything.
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import TracebackType

QUERY: tuple[str, ...] = (
    "nvidia-smi",
    "--query-gpu=utilization.gpu,memory.used",
    "--format=csv,noheader,nounits",
)


def query(device: str | None = None) -> tuple[str, ...]:
    """The sampling command, for one device (``GPU-<uuid>`` or an index) if one is named.

    Without a device the tool prints a line per card, and the summary would mix the card
    under test with its neighbours.
    """
    return QUERY if device is None else (*QUERY, f"--id={device}")


@dataclass(frozen=True)
class GpuUsage:
    samples: int
    utilisation_mean: float | None  # percent of the sampling periods in which a kernel ran
    utilisation_max: float | None
    memory_max_mib: float | None  # the largest sample; a shorter peak between two is missed


def parse_line(line: str) -> tuple[float, float] | None:
    """``"87, 4210"`` -> ``(87.0, 4210.0)``; None for anything else (headers, N/A, noise)."""
    parts = [part.strip() for part in line.split(",")]
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def summarise(samples: Sequence[tuple[float, float]]) -> GpuUsage:
    if not samples:
        return GpuUsage(0, None, None, None)
    utilisation = [u for u, _ in samples]
    return GpuUsage(
        samples=len(samples),
        utilisation_mean=sum(utilisation) / len(utilisation),
        utilisation_max=max(utilisation),
        memory_max_mib=max(m for _, m in samples),
    )


class BusyDevice(RuntimeError):
    """The GPU was not idle, or could not be shown to be, for as long as a run would wait."""


def wait_until_quiet(
    sample: Callable[[], GpuUsage],
    limit: float,
    wait_seconds: float,
    *,
    pause_seconds: float = 20.0,
    now: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[GpuUsage, int]:
    """Sample the idle device until its mean utilisation is at most ``limit`` percent.

    Returns the sample that passed and the number of samples it took. A card that a desktop
    or another job is using gives lower rates, and by a different amount for every run, so
    a run that is to be compared with others does not start on one. This is a check before
    the run: load that arrives later is not caught here and shows only as passes that differ.

    Raises ``BusyDevice`` when no sample passes within ``wait_seconds``. A sample that
    could not be taken is tried again like one that was too high; if the last one before
    the wait was over could not be taken either, idleness was asked for and cannot be
    shown. The pause before the last sample is cut to what is left of the wait, so a wait
    shorter than a pause still samples twice.
    """
    started = now()
    checks = 0
    while True:
        usage = sample()
        checks += 1
        mean = usage.utilisation_mean
        if mean is not None and mean <= limit:
            return usage, checks
        left = wait_seconds - (now() - started)
        if left <= 0:
            waited = f"after {checks} samples over {now() - started:.0f} s"
            if mean is None:
                raise BusyDevice(
                    f"the GPU cannot be sampled, so it cannot be shown to be idle ({waited})"
                )
            raise BusyDevice(
                f"the GPU is in use by something else: mean utilisation {mean:.0f}% before "
                f"the run, above the {limit:.0f}% the config allows, {waited}"
            )
        sleep(min(pause_seconds, left))


class GpuSampler:
    """Context manager: samples every ``period_ms`` between entry and exit.

    A machine without ``nvidia-smi`` yields a summary without samples, not an error: the
    timing is still valid, it only lacks this column.
    """

    def __init__(
        self,
        period_ms: int = 200,
        command: Sequence[str] = QUERY,
        now: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._command = [*command, f"--loop-ms={period_ms}"]
        self._now = now
        self._samples: list[tuple[float, float, float]] = []  # time read, utilisation, memory
        self._process: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None

    def _read(self, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        for line in process.stdout:
            parsed = parse_line(line)
            if parsed is not None:
                self._samples.append((self._now(), *parsed))

    def __enter__(self) -> GpuSampler:
        try:
            self._process = subprocess.Popen(
                self._command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
            )
        except OSError:
            return self
        self._thread = threading.Thread(target=self._read, args=(self._process,), daemon=True)
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._process is not None:
            self._process.terminate()
            self._process.wait(timeout=10)
        if self._thread is not None:
            self._thread.join(timeout=10)

    def usage(self, between: tuple[float, float] | None = None) -> GpuUsage:
        """Summary of all samples, or of those read between two readings of the clock.

        A sample describes the period before it was read, so the first sample inside a
        window still carries some of what came before the window.
        """
        samples = list(self._samples)
        if between is not None:
            samples = [s for s in samples if between[0] <= s[0] <= between[1]]
        return summarise([(u, m) for _, u, m in samples])
