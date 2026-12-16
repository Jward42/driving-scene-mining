"""Attribute the wall time of a loop to named stages.

A stage is timed from its first statement to the moment the work it started has finished.
On a GPU that moment is not when the Python call returns: calls only queue work. ``settle``
is therefore called before the clock is read at the end of a stage (it waits for the device
to drain), so the time of a queued operation is charged to the stage that queued it and not
to whichever later stage happens to wait for it.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class StageClock:
    settle: Callable[[], None] | None = None
    now: Callable[[], float] = time.perf_counter
    laps: dict[str, list[float]] = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = self.now()
        try:
            yield
        finally:
            if self.settle is not None:
                self.settle()
            self.laps.setdefault(name, []).append(self.now() - start)

    def totals(self) -> dict[str, float]:
        return {name: sum(values) for name, values in self.laps.items()}

    def reset(self) -> None:
        self.laps.clear()


def percentile(values: list[float], q: float) -> float:
    """The ``q``-th percentile (0 to 100) by linear interpolation between order statistics."""
    if not values:
        raise ValueError("no values")
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
