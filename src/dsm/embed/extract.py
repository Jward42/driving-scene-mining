"""Compute embeddings for a list of images and fill a store, resuming where a run stopped."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from dsm.embed import store
from dsm.embed.encoder import ImageEncoder, Preprocess


class ImageFiles(Dataset[torch.Tensor]):
    """Decode image files and apply the model's preprocessing. Runs in worker processes."""

    def __init__(self, paths: Sequence[Path], preprocess: Preprocess) -> None:
        self._paths = list(paths)
        self._preprocess = preprocess

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self._paths[index]) as image:
            return self._preprocess(image.convert("RGB"))


@dataclass(frozen=True)
class ExtractStats:
    n_images: int
    n_shards: int
    shards_written: int
    shards_skipped: int
    images_encoded: int
    seconds: float

    @property
    def images_per_second(self) -> float | None:
        """End-to-end rate of this run (decode, preprocess, encode, write); None if idle."""
        if self.images_encoded == 0 or self.seconds <= 0:
            return None
        return self.images_encoded / self.seconds


def extract(
    encoder: ImageEncoder,
    model_id: str,
    paths: Mapping[str, Path],
    store_dir: Path,
    *,
    batch_size: int,
    workers: int,
    shard_size: int,
    on_shard: Callable[[int, int], None] | None = None,
    produced_with: Mapping[str, str] | None = None,
    on_start: Callable[[], None] | None = None,
    on_finish: Callable[[ExtractStats], None] | None = None,
) -> ExtractStats:
    """Embed every image in ``paths`` (id -> file) into ``store_dir``.

    Shards that are already complete are skipped, so calling this again after an
    interruption continues the work. The store is marked complete only when every shard
    exists. ``on_shard(done, total)`` is called after each written shard. ``produced_with``
    (precision, library versions, preprocessing, source of the images) is recorded in the
    store together with the batch size and must be the same on resume.

    The store's writer lock is held throughout. ``on_start()`` is called once the lock is
    held and the store's identity has been accepted, ``on_finish(stats)`` after the
    completion record is written and before the lock is released. A run that is refused
    calls neither, so whatever they log is written by the one process that owns the store.
    """
    ids = sorted(paths)
    missing = [i for i in ids if not paths[i].is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image files are missing, e.g. {missing[:3]}")
    with store.writer_lock(store_dir):
        identity = {**(produced_with or {}), "batch_size": str(batch_size)}
        meta = store.store_meta(model_id, encoder.dim, ids, shard_size, identity)
        store.init_store(store_dir, meta)
        if on_start is not None:
            on_start()
        stats = _extract_locked(
            encoder, paths, ids, store_dir, batch_size, workers, shard_size, on_shard
        )
        if on_finish is not None:
            on_finish(stats)
        return stats


def _extract_locked(
    encoder: ImageEncoder,
    paths: Mapping[str, Path],
    ids: list[str],
    store_dir: Path,
    batch_size: int,
    workers: int,
    shard_size: int,
    on_shard: Callable[[int, int], None] | None,
) -> ExtractStats:
    shards = store.plan_shards(ids, shard_size)
    pending = store.pending_shards(store_dir, ids)
    todo_ids = [image_id for index in pending for image_id in shards[index]]

    # Batches never cross a shard boundary. Which images share a batch, and how large each
    # batch is, then depends only on the shard plan and the batch size, not on where a run
    # started. That matters on a GPU: the same image can come out different in the last
    # bits when it is computed in a batch of another size, so without this a resumed
    # store would not be byte-identical to an uninterrupted one.
    batches: list[list[int]] = []
    position = 0
    for index in pending:
        size = len(shards[index])
        batches.extend(
            list(range(position + first, position + min(first + batch_size, size)))
            for first in range(0, size, batch_size)
        )
        position += size

    start = time.perf_counter()
    if todo_ids:
        loader = DataLoader(
            ImageFiles([paths[i] for i in todo_ids], encoder.preprocess),
            batch_sampler=batches,
            num_workers=workers,
            pin_memory=True,
            # "spawn": forking a process that already holds CUDA state or threads is unsafe.
            multiprocessing_context="spawn" if workers else None,
        )
        stream = iter(loader)
        for written, index in enumerate(pending, start=1):
            n_batches = -(-len(shards[index]) // batch_size)
            rows = np.concatenate([encoder.encode_images(next(stream)) for _ in range(n_batches)])
            store.write_shard(store_dir, index, shards[index], rows)
            if on_shard is not None:
                on_shard(written, len(pending))
    seconds = time.perf_counter() - start

    store.finalize(store_dir)
    return ExtractStats(
        n_images=len(ids),
        n_shards=len(shards),
        shards_written=len(pending),
        shards_skipped=len(shards) - len(pending),
        images_encoded=len(todo_ids),
        seconds=seconds,
    )
