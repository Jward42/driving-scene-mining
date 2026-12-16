"""The measured loops: files to embeddings, the loader alone, the model path alone.

A pass over the stream is one iteration of a fresh ``DataLoader`` to its end. Its start is
not steady state. Starting the worker processes takes tens of seconds and happens once
however long the stream is. And the workers prepare batches before anything consumes them:
up to two per worker are in stock when the loop takes its first one, so a loader that
cannot keep up with the model looks fed for as long as that stock lasts. The timed window
therefore opens after the warm-up shards of the stream (:mod:`dsm.bench.config` makes
them longer than the stock) and on a shard boundary, so that the store writes inside the
window are those of the images counted in it, the same images for every run.

That removes the stock the pass started with, not the stock as such: a loader slightly
slower than the model can still live on it for a while. Each pass therefore also reports
the rate of the first and of the second half of its window, and the loader is measured
alone as well.

Inside the window the loop is cut into stages (see :mod:`dsm.bench.clock`):

- ``wait_data``: blocked on the next batch; near zero when the loader keeps ahead of the
  model, large when the model starves;
- ``to_device``: copying the batch to the GPU;
- ``model``: the backend's forward pass;
- ``to_host``: normalising and copying the features back;
- ``write``: collecting rows and writing a shard when one is full.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch.utils.data import DataLoader

from dsm.bench.clock import StageClock
from dsm.embed import store
from dsm.embed.encoder import Preprocess, l2_normalise
from dsm.embed.extract import ImageFiles

STAGES: tuple[str, ...] = ("wait_data", "to_device", "model", "to_host", "write")


class Encoder(Protocol):
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Preprocessed float32 pixels on the device -> one feature row per image."""
        ...


class Sink(Protocol):
    def add(self, rows: np.ndarray) -> None: ...


@dataclass(frozen=True)
class PassResult:
    images: int  # images whose batches lie in the timed window
    seconds: float  # length of the timed window
    window: tuple[float, float]  # its two ends as the clock read them
    startup_seconds: float  # from creating the iterator to holding the first batch
    skipped_batches: int
    stages: dict[str, float]  # seconds per stage inside the window
    model_batch_seconds: tuple[float, ...]  # the ``model`` stage, batch by batch
    # Images per second of the first and of the second half of the window's batches. A
    # pass living on prepared batches is faster in the first.
    half_images_per_second: tuple[float, float] = (0.0, 0.0)

    @property
    def images_per_second(self) -> float:
        return self.images / self.seconds

    @property
    def unaccounted_seconds(self) -> float:
        """Window time outside every stage: loop overhead. Small if the cut is complete."""
        return self.seconds - sum(self.stages.values())


class ShardSink:
    """Write rows to a throwaway embedding store with the pipeline's own shard writer."""

    def __init__(
        self, store_dir: Path, model_id: str, dim: int, ids: Sequence[str], shard_size: int
    ) -> None:
        self._dir = store_dir
        self._shards = store.plan_shards(ids, shard_size)
        store.init_store(
            store_dir, store.store_meta(model_id, dim, ids, shard_size, {"written_by": "bench"})
        )
        self._rows: list[np.ndarray] = []
        self._pending = 0
        self._index = 0

    def add(self, rows: np.ndarray) -> None:
        self._rows.append(rows)
        self._pending += len(rows)
        while self._index < len(self._shards) and self._pending >= len(self._shards[self._index]):
            size = len(self._shards[self._index])
            block = np.concatenate(self._rows)
            store.write_shard(self._dir, self._index, self._shards[self._index], block[:size])
            self._rows = [block[size:]] if len(block) > size else []
            self._pending -= size
            self._index += 1

    def close(self) -> None:
        if self._pending or self._index != len(self._shards):
            raise RuntimeError("the stream ended before every shard was written")
        store.finalize(self._dir)


def make_loader(
    paths: Sequence[Path], preprocess: Preprocess, batch_size: int, workers: int
) -> DataLoader[torch.Tensor]:
    """The loader of the extraction step, for a stream whose batches are all full."""
    return DataLoader(
        ImageFiles(paths, preprocess),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        multiprocessing_context="spawn" if workers else None,
    )


def timed_pass(
    batches: Iterable[torch.Tensor],
    encoder: Encoder,
    sink: Sink,
    *,
    skip_batches: int,
    device: torch.device,
    settle: Callable[[], None] | None,
    now: Callable[[], float] = time.perf_counter,
) -> PassResult:
    """One pass over ``batches``; timed from the end of batch ``skip_batches`` on.

    ``settle=None`` runs the same loop without waiting for the device at stage ends. Its
    stage times mean nothing then, only the window does: that is the loop as the pipeline
    runs it, to show what the instrumentation costs.
    """
    if skip_batches < 1:
        raise ValueError("the first batch carries the start-up and cannot be timed")
    clock = StageClock(settle=settle, now=now)
    created = now()
    stream = iter(batches)
    startup = window_start = window_end = 0.0
    images = number = 0
    ends: list[tuple[float, int]] = []  # per timed batch: when it was written, its images
    while True:
        with clock.stage("wait_data"):
            batch = next(stream, None)
        if batch is None:
            # Finding out that nothing is left includes shutting the workers down. That is
            # not the wait for a batch, and the window closed with the last write.
            clock.laps["wait_data"].pop()
            break
        number += 1
        if number == 1:
            startup = now() - created
        with clock.stage("to_device"):
            pixels = batch.to(device, non_blocking=True)
        with clock.stage("model"):
            features = encoder.encode(pixels)
        with clock.stage("to_host"):
            rows = l2_normalise(features)
        with clock.stage("write"):
            sink.add(rows)
        if number == skip_batches:
            clock.reset()
            window_start = now()
        elif number > skip_batches:
            images += len(rows)
            window_end = now()
            ends.append((window_end, len(rows)))
    seconds = window_end - window_start
    if number <= skip_batches:
        raise ValueError(f"{number} batches, none left to time after skipping {skip_batches}")
    totals = clock.totals()
    middle = len(ends) // 2
    if middle:
        split = ends[middle - 1][0]
        halves = (
            sum(n for _, n in ends[:middle]) / (split - window_start),
            sum(n for _, n in ends[middle:]) / (window_end - split),
        )
    else:
        halves = (images / seconds, images / seconds)
    return PassResult(
        images=images,
        seconds=seconds,
        window=(window_start, window_end),
        startup_seconds=startup,
        skipped_batches=skip_batches,
        stages={name: totals.get(name, 0.0) for name in STAGES},
        model_batch_seconds=tuple(clock.laps.get("model", ())),
        half_images_per_second=halves,
    )


def loader_pass(
    batches: Iterable[torch.Tensor],
    *,
    skip_batches: int,
    round_batches: int = 1,
    now: Callable[[], float] = time.perf_counter,
) -> tuple[int, float, float]:
    """Drain ``batches`` without a model: ``(images, seconds, startup_seconds)`` of the window.

    Nothing holds the loader back here, so this is the most it delivers with these
    settings. Its workers finish a batch each at about the same time, so batches arrive in
    rounds of one per worker, and a window that cuts a round counts batches whose work lies
    partly outside it. The window therefore runs from the arrival of batch ``skip_batches``
    over as many whole rounds of ``round_batches`` as the stream holds.
    """
    if skip_batches < 1:
        raise ValueError("the first batch carries the start-up and cannot be timed")
    if round_batches < 1:
        raise ValueError("a round holds at least one batch")
    created = now()
    startup = 0.0
    arrivals: list[tuple[float, int]] = []
    for batch in batches:
        arrivals.append((now(), len(batch)))
        if len(arrivals) == 1:
            startup = arrivals[0][0] - created
    last = skip_batches + ((len(arrivals) - skip_batches) // round_batches) * round_batches
    if last <= skip_batches:
        raise ValueError(
            f"{len(arrivals)} batches, none left to time after skipping {skip_batches}"
            + ("" if round_batches == 1 else f" in whole rounds of {round_batches}")
        )
    images = sum(n for _, n in arrivals[skip_batches:last])
    return images, arrivals[last - 1][0] - arrivals[skip_batches - 1][0], startup


def model_pass(
    batch: torch.Tensor,
    encoder: Encoder,
    *,
    n_batches: int,
    device: torch.device,
    settle: Callable[[], None] | None,
    now: Callable[[], float] = time.perf_counter,
) -> PassResult:
    """Feed the same prepared batch ``n_batches`` times through the loop of a pass.

    Everything of the loop except reading images and writing rows: the copy to the device,
    the forward pass, normalising, the copy back, and with ``settle`` a wait for the device
    at every stage end. It is the rate of that path with the input for free, on one batch
    of random pixels, not a property of the model alone.
    """

    class _Discard:
        def add(self, rows: np.ndarray) -> None:
            pass

    # One extra batch in front takes the place of the skipped start-up batch.
    return timed_pass(
        (batch for _ in range(n_batches + 1)),
        encoder,
        _Discard(),
        skip_batches=1,
        device=device,
        settle=settle,
        now=now,
    )


def read_files(paths: Sequence[Path]) -> int:
    """Read every file once and return the bytes read.

    Done before anything is timed, so that the first run does not pay for a cold read
    that later runs do not: afterwards the files are normally served from the page cache
    of the operating system. Nothing pins them there, so this narrows what the disk can
    contribute to a rate; it does not exclude it.
    """
    return sum(len(path.read_bytes()) for path in paths)


class Sampler(Protocol):
    def __enter__(self) -> Any: ...
    def __exit__(self, *exc: Any) -> None: ...
    def usage(self, between: tuple[float, float] | None = None) -> Any: ...


def stored_pass(
    batches: Iterable[torch.Tensor],
    encoder: Encoder,
    sink: ShardSink,
    sampler: Sampler,
    *,
    skip_batches: int,
    device: torch.device,
    settle: Callable[[], None] | None,
    now: Callable[[], float] = time.perf_counter,
) -> tuple[PassResult, Any]:
    """One pass into a store, sampled: the result and the device's usage in its window.

    Passes with and without the stage clock go through here and differ in ``settle``
    alone: both embed every image, write every store file and are sampled the same way.
    """
    with sampler:
        result = timed_pass(
            batches, encoder, sink, skip_batches=skip_batches, device=device, settle=settle, now=now
        )
    sink.close()
    return result, sampler.usage(result.window)
