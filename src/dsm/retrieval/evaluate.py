"""Run every query of a set against one pool of images and score what it ranks first."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from dsm.label.zeroshot import similarities
from dsm.retrieval import metrics
from dsm.retrieval.queries import Query, QuerySet, truth


@dataclass(frozen=True)
class Settings:
    ks: tuple[int, ...]  # how many results a reviewer looks at
    #: With fewer relevant images in a pool, rates and intervals are not reported for it:
    #: a share computed from a handful of images moves by a large step with each of them.
    min_relevant: int
    resamples: int = 1000
    level: float = 0.95
    seed: int = 0
    subset_draws: int = 200  # random parts of a pool drawn to show the effect of its size

    def __post_init__(self) -> None:
        if not self.ks or any(k < 1 for k in self.ks) or list(self.ks) != sorted(set(self.ks)):
            raise ValueError("ks must be distinct positive numbers in rising order")
        if self.min_relevant < 1 or self.resamples < 1 or self.subset_draws < 1:
            raise ValueError("min_relevant, resamples and subset_draws must be positive")
        if not 0 < self.level < 1:
            raise ValueError("level must be between 0 and 1")


@dataclass(frozen=True)
class Subsets:
    """Relevant images among the first k of random parts of the pool, per k."""

    size: int  # images in each part
    draws: int
    mean: tuple[float, ...]
    #: At least the central ``Settings.level`` of the draws, between two counts that occurred.
    central: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class QueryResult:
    query: Query
    n_unknown: int  # images left out because the labels do not answer the query for them
    scores: metrics.Scores
    intervals: metrics.Intervals | None  # None below ``Settings.min_relevant``
    #: None unless a size was asked for, ``enough`` holds and the pool is at least that large
    subsets: Subsets | None = None

    @property
    def enough(self) -> bool:
        return self.intervals is not None


def run(
    query_set: QuerySet,
    query_matrix: np.ndarray,
    images: np.ndarray,
    table: pa.Table,
    settings: Settings,
    subset_sizes: Mapping[str, int] | None = None,
) -> list[QueryResult]:
    """Rank the images of ``table`` for every query and score the ranking.

    ``images`` holds one unit row per row of ``table`` and ``query_matrix`` one unit row
    per query, so their product is the cosine similarity the ranking uses. Nothing is
    fitted here: no threshold and no weight depends on the labels.

    ``subset_sizes`` maps a query id to a number of images. A query whose pool holds at
    least ``Settings.min_relevant`` relevant images is then also scored on random parts of
    its pool of that size, which shows what a smaller pool of the same images gives at the
    same k. A pool that is itself smaller than the size asked for has no such parts and
    gets none.
    """
    if len(images) != table.num_rows:
        raise ValueError("one embedding per row of the label table")
    if len(query_matrix) != len(query_set.queries):
        raise ValueError("one row of the query matrix per query")
    similarity = similarities(images, query_matrix)
    results = []
    for index, query in enumerate(query_set.queries):
        answer = truth(query, table)
        scores = similarity[answer.known, index]
        relevant = answer.relevant[answer.known]
        scored = metrics.score(scores, relevant, settings.ks)
        intervals = None
        if scored.n_relevant >= settings.min_relevant:
            intervals = metrics.bootstrap(
                scores,
                relevant,
                settings.ks,
                resamples=settings.resamples,
                level=settings.level,
                seed=(settings.seed, index),
            )
        subsets = None
        # Counts only below ``min_relevant``: no summary over parts of the pool either.
        sized = subset_sizes is not None and subset_sizes[query.id] <= len(scores)
        if subset_sizes is not None and intervals is not None and sized:
            drawn = metrics.subset_hits(
                scores,
                relevant,
                settings.ks,
                size=subset_sizes[query.id],
                draws=settings.subset_draws,
                seed=(settings.seed, index, 1),
            )
            tail = (1 - settings.level) / 2
            # Counts that were drawn, not values between two of them: the range is taken
            # outwards to the nearest ones.
            low = np.quantile(drawn, tail, axis=0, method="lower")
            high = np.quantile(drawn, 1 - tail, axis=0, method="higher")
            subsets = Subsets(
                size=subset_sizes[query.id],
                draws=settings.subset_draws,
                mean=tuple(float(m) for m in drawn.mean(axis=0)),
                central=tuple((float(a), float(b)) for a, b in zip(low, high, strict=True)),
            )
        results.append(
            QueryResult(
                query=query,
                n_unknown=int((~answer.known).sum()),
                scores=scored,
                intervals=intervals,
                subsets=subsets,
            )
        )
    return results


@dataclass(frozen=True)
class Budget:
    """All queries together at one k: what was found, and what random draws would find."""

    k: int
    reviewed: int  # k results per query
    found: float
    expected_at_random: float

    @property
    def ratio(self) -> float | None:
        return self.found / self.expected_at_random if self.expected_at_random else None


def budgets(results: list[QueryResult]) -> list[Budget]:
    """Sum the hits of all queries per k, next to the mean hits of as many random draws.

    The same image can be a hit of two queries; it is then counted for both, on both sides.
    """
    out = []
    for position, k in enumerate(at.k for at in results[0].scores.at):
        out.append(
            Budget(
                k=k,
                reviewed=k * len(results),
                found=sum(r.scores.at[position].hits for r in results),
                expected_at_random=sum(k * r.scores.prevalence for r in results),
            )
        )
    return out
