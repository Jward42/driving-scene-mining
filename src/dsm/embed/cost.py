"""What a batch job cost, from the record it left and a price list.

A rented machine is billed by the second it exists, whatever it is doing. So the same job
has more than one honest cost, and they answer different questions:

- the embedding steps alone: what one more image costs once a machine is up and fed;
- the embedding steps and the unpacking of the archive, which also grows with the images;
- the time the machine ran until the embeddings were complete: what this job cost as it
  went, with start-up, downloads, failed attempts and waiting in it.

The first two are rates and scale with the number of images. The third is a look back at
one job: most of what it adds is paid once per job, so it shrinks per image as a job
grows, and it grows with every retry, so it is neither a rate nor a bound.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SECONDS_PER_HOUR = 3600.0
HOURS_PER_MONTH = 730.0  # the month of the price list: 365 days / 12


@dataclass(frozen=True)
class Work:
    """What the attempts of one job did, summed over the attempts."""

    #: Images in the stores the last finished attempt left complete; None if no attempt
    #: finished, and then the job has no cost per image yet.
    images_in_stores: int | None
    #: Images embedded in steps whose time is on record. Fewer than ``images_in_stores``
    #: when a machine went away in the middle of a step: the shards it had finished are in
    #: the store, the step that made them left no line.
    images_timed: int
    embed_seconds: float  # steps that embedded at least one image, process start included
    encode_seconds: float  # inside those steps, from the first shard to the last
    unpack_seconds: float  # steps that unpacked the archive
    skipped_seconds: float  # steps that found their work done
    failed_seconds: float  # steps that failed
    attempts: int
    failed_attempts: int  # a step raised
    interrupted_attempts: int  # neither finished nor failed: the machine went away


def work(attempts: Sequence[Mapping[str, Any]]) -> Work:
    """Sum the steps of ``attempts`` (as ``dsm.embed.job.attempts`` returns them)."""
    timed = 0
    embed = encode = unpack = skipped = failed = 0.0
    for attempt in attempts:
        for step in attempt["steps"]:
            stats = step.get("stats")
            if stats is None:
                if step.get("outcome") == "unpacked":
                    unpack += step["seconds"]
                else:
                    skipped += step["seconds"]
            elif stats["images_encoded"] > 0:
                timed += stats["images_encoded"]
                embed += step["seconds"]
                encode += stats["seconds"]
            else:
                skipped += step["seconds"]
        if attempt["failed"] is not None:
            failed += attempt["failed"]["seconds"]
    finished = [a for a in attempts if a["finished"]]
    return Work(
        images_in_stores=(
            sum(s["stats"]["n_images"] for s in finished[-1]["steps"] if s.get("stats"))
            if finished
            else None
        ),
        images_timed=timed,
        embed_seconds=embed,
        encode_seconds=encode,
        unpack_seconds=unpack,
        skipped_seconds=skipped,
        failed_seconds=failed,
        attempts=len(attempts),
        failed_attempts=sum(1 for a in attempts if a["failed"] is not None),
        interrupted_attempts=sum(1 for a in attempts if a["failed"] is None and not a["finished"]),
    )


def seconds_within(intervals: Sequence[tuple[float, float]], until: float | None = None) -> float:
    """Seconds covered by ``intervals`` of (from, to), up to ``until`` if given.

    A machine is billed for its parts while it runs and not while it is stopped, so its
    time is the sum of the stretches it ran, not the span from its creation to its end.
    """
    total = 0.0
    for start, end in intervals:
        if end < start:
            raise ValueError("an interval ends before it starts")
        stop = end if until is None else min(end, until)
        total += max(0.0, stop - start)
    return total


def hourly_usd(parts: Mapping[str, float], *, vcpus: int, memory_gib: float, gpus: int) -> float:
    """The hourly price of a machine from the prices of its parts."""
    return vcpus * parts["vcpu"] + memory_gib * parts["memory_gib"] + gpus * parts["gpu"]


def usd(seconds: float, usd_per_hour: float) -> float:
    return seconds / SECONDS_PER_HOUR * usd_per_hour


def usd_per_million(seconds: float, images: int, usd_per_hour: float) -> float:
    """The price of a million images at the rate ``images`` were done in ``seconds``."""
    if images <= 0:
        raise ValueError("no images were embedded, so there is no rate to price")
    return usd(seconds * 1_000_000 / images, usd_per_hour)


def disk_usd(seconds: float, gib: float, usd_per_gib_month: float) -> float:
    return gib * usd_per_gib_month * seconds / SECONDS_PER_HOUR / HOURS_PER_MONTH
