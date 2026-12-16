"""Scores of a ranked list against a set of relevant images.

A query ranks all images of a pool by similarity; a person then looks at the first ``k``.
Three numbers describe what that person gets:

- precision at k: the share of the first k results that are relevant;
- recall at k: the share of all relevant images that are among the first k;
- lift at k: precision at k divided by the share of relevant images in the pool, which is
  the precision a random draw of k images has on average. It says how many times more
  relevant images the query finds than random sampling does in the same review effort.

Images with equal scores have no order among themselves. Where the cut after k results
falls inside such a group, the group contributes its share of relevant images for the
places that are left, which is the mean over all orders of the group. No number here
depends on the order in which tied images happen to be stored.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def score_groups(scores: np.ndarray) -> np.ndarray:
    """For every image the number of its group of equal scores; group 0 has the best score."""
    scores = np.asarray(scores)
    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("scores must be a non-empty vector")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    # Sorted on the scores as they are and then turned around: negating them first would
    # wrap around for unsigned integers.
    _, rising = np.unique(scores, return_inverse=True)
    rising = np.asarray(rising, dtype=np.int64)
    return rising.max() - rising


def hits_at(
    group: np.ndarray,
    relevant: np.ndarray,
    ks: Sequence[int],
    counts: np.ndarray | None = None,
) -> np.ndarray:
    """Number of relevant images among the first ``k`` results, for every ``k``.

    ``counts`` says how many times each image is in the pool (once when omitted); a
    resampled pool is described this way without building it. A fraction can only come from
    a group of equal scores that the cut divides.
    """
    relevant = np.asarray(relevant, dtype=bool)
    if group.shape != relevant.shape:
        raise ValueError("one group number and one relevance flag per image")
    given = np.ones(len(group)) if counts is None else np.asarray(counts)
    # Checked before the conversion below, which would drop an imaginary part without a word.
    if given.dtype.kind not in "iuf":
        raise ValueError("counts must be real numbers")
    weight = given.astype(np.float64)
    if weight.shape != group.shape or not np.isfinite(weight).all():
        raise ValueError("one finite count per image")
    if (weight < 0).any() or (weight != np.floor(weight)).any():
        raise ValueError("counts must be whole and not negative")
    n_groups = int(group.max()) + 1
    size = np.bincount(group, weights=weight, minlength=n_groups)
    hits = np.bincount(group, weights=weight * relevant, minlength=n_groups)
    size_through = np.cumsum(size)
    hits_through = np.cumsum(hits)
    out = np.empty(len(ks))
    for i, k in enumerate(ks):
        if not 1 <= k <= size_through[-1]:
            raise ValueError(f"k must be between 1 and the pool size, got {k}")
        # The first group whose end reaches k: all groups before it are taken whole.
        cut = int(np.searchsorted(size_through, k, side="left"))
        size_before = size_through[cut - 1] if cut else 0.0
        hits_before = hits_through[cut - 1] if cut else 0.0
        out[i] = hits_before + (k - size_before) * hits[cut] / size[cut]
    return out


@dataclass(frozen=True)
class AtK:
    k: int
    hits: float  # relevant images among the first k
    precision: float
    #: The highest precision any ranking can reach: below 1 when fewer than k are relevant.
    ceiling: float
    recall: float | None  # None when the pool holds no relevant image
    lift: float | None


@dataclass(frozen=True)
class Scores:
    n: int  # images in the pool
    n_relevant: int
    at: tuple[AtK, ...]

    @property
    def prevalence(self) -> float:
        """Share of relevant images in the pool: the mean precision of a random draw."""
        return self.n_relevant / self.n


def score(scores: np.ndarray, relevant: np.ndarray, ks: Sequence[int]) -> Scores:
    """Score the ranking that ``scores`` gives the images of one pool."""
    relevant = np.asarray(relevant, dtype=bool)
    n, n_relevant = len(relevant), int(relevant.sum())
    hits = hits_at(score_groups(scores), relevant, ks)
    at = []
    for k, found in zip(ks, hits, strict=True):
        precision = float(found) / k
        at.append(
            AtK(
                k=k,
                hits=float(found),
                precision=precision,
                ceiling=min(n_relevant, k) / k,
                recall=float(found) / n_relevant if n_relevant else None,
                lift=precision / (n_relevant / n) if n_relevant else None,
            )
        )
    return Scores(n=n, n_relevant=n_relevant, at=tuple(at))


@dataclass(frozen=True)
class Intervals:
    """Per k, the central share of the values seen in pools resampled image by image."""

    precision: tuple[tuple[float, float], ...]
    #: None when a resampled pool held no relevant image, where lift is not defined.
    lift: tuple[tuple[float, float], ...] | None


def bootstrap(
    scores: np.ndarray,
    relevant: np.ndarray,
    ks: Sequence[int],
    *,
    resamples: int,
    level: float,
    seed: int | Sequence[int],
) -> Intervals:
    """How far precision and lift at k move when the images of the pool are resampled.

    Every resample draws as many images as the pool has, with replacement, ranks them by
    the same scores and takes its own first k and its own share of relevant images. The
    result is the central ``level`` of those values: a description of how much the numbers
    hang on which images happen to be in the pool. It is not a checked confidence interval
    for a fresh pool. The first k of a ranking are its extreme end: a resample can repeat
    the top images it has but cannot contain one that would rank above them, and at a small
    k a single result moves the precision by a large step. It says nothing about other
    queries or other wordings of this one either.
    """
    if resamples < 1:
        raise ValueError("at least one resample")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    relevant = np.asarray(relevant, dtype=bool)
    group = score_groups(scores)
    n = len(group)
    rng = np.random.default_rng(seed)
    precision = np.empty((resamples, len(ks)))
    lift = np.empty((resamples, len(ks)))
    for r in range(resamples):
        counts = np.bincount(rng.integers(0, n, size=n), minlength=n)
        precision[r] = hits_at(group, relevant, ks, counts) / np.asarray(ks)
        n_relevant = int(counts[relevant].sum())
        lift[r] = precision[r] / (n_relevant / n) if n_relevant else np.nan
    tail = (1 - level) / 2

    def interval(values: np.ndarray) -> tuple[tuple[float, float], ...]:
        low, high = np.quantile(values, [tail, 1 - tail], axis=0)
        return tuple((float(a), float(b)) for a, b in zip(low, high, strict=True))

    return Intervals(
        precision=interval(precision),
        lift=None if np.isnan(lift).any() else interval(lift),
    )


def subset_hits(
    scores: np.ndarray,
    relevant: np.ndarray,
    ks: Sequence[int],
    *,
    size: int,
    draws: int,
    seed: int | Sequence[int],
) -> np.ndarray:
    """Relevant images among the first k of random parts of the pool: ``[draws, len(ks)]``.

    Every draw keeps ``size`` images of the pool, chosen without replacement, and ranks
    them by the same scores. Scores, labels and source stay what they are; only the number
    of images changes, which is what makes the effect of the pool's size visible on its own.
    """
    relevant = np.asarray(relevant, dtype=bool)
    group = score_groups(scores)
    n = len(group)
    if draws < 1:
        raise ValueError("at least one draw")
    if not max(ks) <= size <= n:
        raise ValueError(f"a part must hold between {max(ks)} and {n} images, got {size}")
    rng = np.random.default_rng(seed)
    out = np.empty((draws, len(ks)))
    for draw in range(draws):
        counts = np.zeros(n)
        counts[rng.choice(n, size=size, replace=False)] = 1
        out[draw] = hits_at(group, relevant, ks, counts)
    return out
