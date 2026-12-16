"""Which training example comes next: by class first, then an image of that class.

A draw picks a label type uniformly, then a class of that type, then one image that has
the class. Classes are drawn with probability proportional to ``count ** power`` of their
*real* images: ``power = 1`` is the natural distribution, ``0`` treats all classes alike,
and the value in between used here lifts rare classes without repeating their few images
as often as full balancing would.

The two arms of the comparison differ in one place only. With synthetic frames, a draw of
a class takes a synthetic image with probability ``synthetic / (real + synthetic)`` of
that class, capped; otherwise a real one. The class probabilities are computed from the
real counts in both arms, so each class is drawn equally often with and without synthetic
frames. What changes is how many different images share those draws.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from dsm.label.prompts import LABEL_TYPES, UNDEFINED, scoreable_classes

Labels = Mapping[str, str]


class ClassSampler:
    """Draws indices into ``real + synthetic``, in that order."""

    def __init__(
        self,
        real: Sequence[Labels],
        synthetic: Sequence[Labels] = (),
        *,
        power: float,
        synthetic_cap: float,
    ) -> None:
        if not 0 <= power <= 1:
            raise ValueError("power must lie in [0, 1]")
        if not 0 <= synthetic_cap < 1:
            raise ValueError("synthetic_cap must lie in [0, 1)")
        self.n_real, self.n_synthetic = len(real), len(synthetic)
        self._classes: dict[str, list[str]] = {}
        self._probabilities: dict[str, np.ndarray] = {}
        self._real: dict[tuple[str, str], np.ndarray] = {}
        self._synthetic: dict[tuple[str, str], np.ndarray] = {}
        self._share: dict[tuple[str, str], float] = {}
        for label_type in LABEL_TYPES:
            pools = {
                name: self._pool(real, label_type, name) for name in scoreable_classes(label_type)
            }
            present = [name for name, pool in pools.items() if len(pool)]
            if not present:
                raise ValueError(f"no real image has a defined {label_type}")
            weights = np.array([len(pools[name]) ** power for name in present], dtype=np.float64)
            self._classes[label_type] = present
            self._probabilities[label_type] = weights / weights.sum()
            for name in present:
                key = (label_type, name)
                extra = self._pool(synthetic, label_type, name) + self.n_real
                self._real[key], self._synthetic[key] = pools[name], extra
                share = len(extra) / (len(extra) + len(pools[name]))
                self._share[key] = min(synthetic_cap, share)

    @staticmethod
    def _pool(examples: Sequence[Labels], label_type: str, name: str) -> np.ndarray:
        if name == UNDEFINED:
            raise ValueError("undefined is not a class")
        return np.array(
            [i for i, ex in enumerate(examples) if ex[label_type] == name], dtype=np.int64
        )

    def class_probabilities(self) -> dict[str, dict[str, float]]:
        """label type -> class -> probability that a draw of that type asks for the class."""
        return {
            label_type: dict(zip(names, self._probabilities[label_type].tolist(), strict=True))
            for label_type, names in self._classes.items()
        }

    def synthetic_share(self, label_type: str, name: str) -> float:
        """Probability that a draw of this class takes a synthetic image."""
        return self._share[(label_type, name)]

    def draw(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, list[tuple[str, str]]]:
        """``n`` example indices, and the (label type, class) each was drawn for.

        Classes and images are drawn from two separate streams of random numbers. The
        sequence of classes therefore depends on ``rng`` and the real counts alone: two
        samplers over the same real images ask for the same classes in the same order,
        whatever synthetic images one of them holds.
        """
        asking, picking = rng.spawn(2)
        indices = np.empty(n, dtype=np.int64)
        asked: list[tuple[str, str]] = []
        for i in range(n):
            label_type = LABEL_TYPES[int(asking.integers(len(LABEL_TYPES)))]
            names = self._classes[label_type]
            chosen = int(asking.choice(len(names), p=self._probabilities[label_type]))
            key = (label_type, names[chosen])
            synthetic = picking.random() < self._share[key]
            pool = self._synthetic[key] if synthetic else self._real[key]
            indices[i] = pool[int(picking.integers(len(pool)))]
            asked.append(key)
        return indices, asked
