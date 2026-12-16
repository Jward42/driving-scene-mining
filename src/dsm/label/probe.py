"""Linear probes on stored embeddings: what do labeled images buy over zero-shot?

A probe is a multinomial logistic regression fitted on the embeddings of labeled images.
The encoder stays frozen. Fitting it with 50, 200 or 1,000 labeled images per class shows
how many labels a class needs before training beats describing the class in a sentence.

Nothing outside the sampled training images is used to fit a probe or to choose its
regularisation from the list of strengths on offer: the strength is picked by
cross-validation inside the sample. What this module cannot vouch for is how the list, the
encoder or the prompts of the zero-shot reference were arrived at.

Inputs are the stored embeddings as they are: unit-length float32 rows, not standardised
per coordinate, so the L2 penalty acts in the geometry of the embedding space. The solver
is L-BFGS, stopped at a gradient tolerance that is part of the settings.

That tolerance matters. With weak regularisation these fits are badly conditioned and stop
before the optimum of their objective, at a point that depends on rounding and so on the
number of threads of the numeric library. A probe here is "what L-BFGS returns under these
settings", chosen and scored as such. The number of threads is therefore a setting, the
thread pools actually in effect are part of a result's identity, and the report can set a
second run under other conditions against the first (``dsm.label.probe_report``).

This module holds everything that determines a result and nothing else: its whole source is
part of the identity of every cached result. Reporting lives in ``probe_report``.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import sys
import tempfile
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_info, threadpool_limits

from dsm.eval import metrics


@dataclass(frozen=True)
class ProbeConfig:
    #: Labeled images per class; a class with fewer contributes all it has.
    budgets: tuple[int, ...]
    #: Number of different samples drawn per budget.
    seeds: int
    #: L2 strengths tried (scikit-learn's ``alpha``; larger means stronger).
    alphas: tuple[float, ...]
    folds: int
    max_iter: int = 5000
    #: Gradient tolerance at which L-BFGS stops (scikit-learn's ``tol``; 1e-4 is its default,
    #: written out so that a change of the library's default cannot change a result).
    tol: float = 1e-4
    #: Threads the numeric libraries may use while fitting. Results differ in more than the
    #: last digit between thread counts (see the module docstring), so this is a setting.
    threads: int = 8

    def __post_init__(self) -> None:
        if not self.budgets or any(k <= 0 for k in self.budgets):
            raise ValueError("budgets must be positive")
        if list(self.budgets) != sorted(set(self.budgets)):
            raise ValueError("budgets must be increasing and distinct")
        if self.seeds < 1 or self.folds < 2:
            raise ValueError("need at least one seed and two folds")
        if not self.alphas or any(a <= 0 for a in self.alphas):
            raise ValueError("alphas must be positive")
        if len(set(self.alphas)) != len(self.alphas):
            raise ValueError("duplicate alphas")
        if self.tol <= 0 or self.max_iter < 1 or self.threads < 1:
            raise ValueError("tol, max_iter and threads must be positive")


def sample_per_class(
    y: np.ndarray, n_classes: int, k: int | None, rng: np.random.Generator
) -> np.ndarray:
    """Sorted row indices of up to ``k`` examples of every class, without replacement.

    ``k=None`` takes everything. A class with fewer than ``k`` examples contributes all of
    them, so the sample is balanced only as far as the data allows.
    """
    picks = []
    for c in range(n_classes):
        members = np.flatnonzero(y == c)
        if k is not None and len(members) > k:
            members = rng.choice(members, size=k, replace=False)
        picks.append(members)
    return np.sort(np.concatenate(picks))


def _fit(
    x: np.ndarray, y: np.ndarray, alpha: float, max_iter: int, tol: float
) -> LogisticRegression:
    with warnings.catch_warnings():
        # A probe that ran out of iterations before reaching the tolerance would be scored
        # as if it were the model this strength and tolerance give.
        warnings.simplefilter("error", ConvergenceWarning)
        model = LogisticRegression(alpha=alpha, solver="lbfgs", max_iter=max_iter, tol=tol)
        return model.fit(x, y)


def _predict(model: LogisticRegression, x: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(x), dtype=np.int64)


def choose_alpha(
    x: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    *,
    alphas: Sequence[float],
    folds: int,
    seed: int,
    max_iter: int = 5000,
    tol: float = 1e-4,
) -> tuple[float, dict[float, float]]:
    """Pick the L2 strength by stratified cross-validation inside ``(x, y)``.

    Returns the chosen strength and the mean macro F1 over the folds for each one tried.
    On a tie the stronger regularisation wins: with equal evidence, the simpler model.
    """
    counts = np.bincount(y, minlength=n_classes)
    if counts.min() < folds:
        raise ValueError(
            f"a class has {int(counts.min())} training examples, fewer than {folds} folds"
        )
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores: dict[float, list[float]] = {alpha: [] for alpha in alphas}
    for train, held in splitter.split(x, y):
        for alpha in alphas:
            model = _fit(x[train], y[train], alpha, max_iter, tol)
            matrix = metrics.confusion_matrix(y[held], _predict(model, x[held]), n_classes)
            scores[alpha].append(metrics.macro_f1(matrix))
    mean = {alpha: float(np.mean(values)) for alpha, values in scores.items()}
    best = max(sorted(alphas, reverse=True), key=lambda alpha: mean[alpha])
    return best, mean


@dataclass(frozen=True)
class ProbeResult:
    label_type: str
    budget: int | None  # None: every labeled training image
    seed: int
    n_train: int
    train_per_class: tuple[int, ...]
    alpha: float
    cv_macro_f1: dict[str, float]  # alpha (as text) -> mean macro F1 over the folds
    confusion: tuple[tuple[int, ...], ...]  # evaluation images: true rows, predicted columns

    @property
    def matrix(self) -> np.ndarray:
        return np.array(self.confusion, dtype=np.int64)

    @property
    def accuracy(self) -> float:
        return metrics.accuracy(self.matrix)

    @property
    def macro_f1(self) -> float:
        return metrics.macro_f1(self.matrix)


def run_probe(
    label_type: str,
    n_classes: int,
    train: tuple[np.ndarray, np.ndarray],
    evaluation: tuple[np.ndarray, np.ndarray],
    budget: int | None,
    seed: int,
    config: ProbeConfig,
) -> ProbeResult:
    """Sample, choose the regularisation inside the sample, refit on it, score once."""
    x_train, y_train = train
    x_eval, y_eval = evaluation
    rng = np.random.default_rng(seed)
    rows = sample_per_class(y_train, n_classes, budget, rng)
    x, y = x_train[rows], y_train[rows]
    alpha, cv = choose_alpha(
        x,
        y,
        n_classes,
        alphas=config.alphas,
        folds=config.folds,
        seed=seed,
        max_iter=config.max_iter,
        tol=config.tol,
    )
    model = _fit(x, y, alpha, config.max_iter, config.tol)
    matrix = metrics.confusion_matrix(y_eval, _predict(model, x_eval), n_classes)
    return ProbeResult(
        label_type=label_type,
        budget=budget,
        seed=seed,
        n_train=len(rows),
        train_per_class=tuple(int(v) for v in np.bincount(y, minlength=n_classes)),
        alpha=alpha,
        cv_macro_f1={repr(a): score for a, score in cv.items()},
        confusion=tuple(tuple(int(v) for v in row) for row in matrix),
    )


# --- resumable cache -------------------------------------------------------------------------
#
# A cached unit is the evaluation result of one probe (counts, chosen strength, confusion
# matrix), not the fitted classifier. It is reused only if its identity matches, and the
# identity is computed here from what the result depends on, not handed in by the caller.

Pair = tuple[np.ndarray, np.ndarray]
#: Installed distributions whose version is part of a result's identity.
LIBRARIES = ("numpy", "scipy", "scikit-learn", "threadpoolctl")


def procedure_fingerprint() -> str:
    """Digest of the code and library versions that turn data into a unit's result.

    The whole source of this module and of the metrics module, imports included, so that a
    change to sampling, fitting, the choice of the strength or the metric it is chosen by
    is a cache miss without anyone remembering a revision number.
    """
    digest = hashlib.sha256()
    for module in (sys.modules[__name__], metrics):
        digest.update(inspect.getsource(module).encode())
    for library in LIBRARIES:
        digest.update(f"{library}={version(library)};".encode())
    return digest.hexdigest()


def numeric_conditions() -> list[str]:
    """The thread pools of the numeric libraries as they are in effect right now.

    Read from the loaded libraries, not from environment variables: a limit set in the
    environment after a library was loaded, or a CPU affinity mask, changes what a variable
    seems to say but not what this returns.
    """
    return sorted(
        f"{pool['internal_api']} {pool['version'] or 'unversioned'}: {pool['num_threads']} threads"
        for pool in threadpool_info()
    )


def data_digest(n_classes: int, train: Pair, evaluation: Pair) -> str:
    """Digest of the arrays a label type's probes are fitted and scored on.

    The arrays themselves are hashed, in row order, rather than anything that describes
    where they came from: two inputs that differ in one value or in which rows were kept
    cannot share a digest. The arrays must be C-contiguous, which ``run_all`` sees to, so
    that the bytes hashed are the memory layout the fits work on.
    """
    digest = hashlib.blake2b(digest_size=32)
    digest.update(f"classes={n_classes};".encode())
    for array in (*train, *evaluation):
        if not array.flags.c_contiguous:
            raise ValueError("arrays must be C-contiguous")
        digest.update(f"{array.dtype.str}{array.shape};".encode())
        digest.update(array.data)
    return digest.hexdigest()


def unit_identity(
    base: Mapping[str, object], label_type: str, budget: int | None, seed: int
) -> str:
    """Digest of everything a unit's result depends on: data, settings and which unit it is."""
    payload = {**base, "label_type": label_type, "budget": budget, "seed": seed}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def unit_path(cache_dir: Path, label_type: str, budget: int | None, seed: int) -> Path:
    return cache_dir / f"{label_type}--{'full' if budget is None else budget}--seed{seed}.json"


def result_from_record(record: Mapping[str, object]) -> ProbeResult:
    """A result as it was before ``unit_records`` or the cache turned it into plain JSON."""
    return ProbeResult(
        **{  # type: ignore[arg-type]
            **record,
            "train_per_class": tuple(record["train_per_class"]),  # type: ignore[arg-type]
            "confusion": tuple(tuple(row) for row in record["confusion"]),  # type: ignore[attr-defined]
        }
    )


def load_unit(path: Path, identity: str) -> ProbeResult | None:
    """A finished unit from an earlier run, or None if absent or computed from other inputs."""
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("identity") != identity:
        return None
    return result_from_record(record["result"])


def save_unit(path: Path, identity: str, result: ProbeResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A name of its own, so that two runs sharing a cache cannot take each other's file.
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(json.dumps({"identity": identity, "result": asdict(result)}, sort_keys=True))
            out.write("\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def units(config: ProbeConfig, label_types: Sequence[str]) -> list[tuple[str, int | None, int]]:
    """Every (label type, budget, seed) to run. The full set is run once: it has no sample
    to vary, only the fold assignment of its cross-validation."""
    planned: list[tuple[str, int | None, int]] = []
    for label_type in label_types:
        for budget in config.budgets:
            planned += [(label_type, budget, seed) for seed in range(config.seeds)]
        planned.append((label_type, None, 0))
    return planned


@dataclass(frozen=True)
class Run:
    """The results of every unit and what they were computed from."""

    results: list[ProbeResult]
    #: ``procedure``, ``config``, ``data`` (label type -> digest) and ``conditions``.
    identity: dict[str, object]


def run_all(
    data: Mapping[str, tuple[int, Pair, Pair]],
    config: ProbeConfig,
    cache_dir: Path,
    on_unit: Callable[[bool], None] | None = None,
) -> Run:
    """Run every unit, reusing finished ones. ``data`` maps a label type to its number of
    classes, its training pair and its evaluation pair. ``on_unit`` is told after each unit
    whether it was computed (True) or reused (False).

    A finished unit is reused only if it was computed by the same procedure, with the same
    settings, under the same thread pools, from arrays with the same content. The arrays
    must not be modified while this runs.
    """
    procedure = procedure_fingerprint()
    canonical = {
        label_type: (
            n_classes,
            (np.ascontiguousarray(train[0]), np.ascontiguousarray(train[1])),
            (np.ascontiguousarray(evaluation[0]), np.ascontiguousarray(evaluation[1])),
        )
        for label_type, (n_classes, train, evaluation) in data.items()
    }
    digests = {label_type: data_digest(*arrays) for label_type, arrays in canonical.items()}
    results = []
    with threadpool_limits(limits=config.threads):
        conditions = numeric_conditions()
        for label_type, budget, seed in units(config, list(canonical)):
            n_classes, train, evaluation = canonical[label_type]
            base = {
                "procedure": procedure,
                "config": asdict(config),
                "conditions": conditions,
                "data": digests[label_type],
            }
            identity = unit_identity(base, label_type, budget, seed)
            path = unit_path(cache_dir, label_type, budget, seed)
            result = load_unit(path, identity)
            computed = result is None
            if result is None:
                result = run_probe(label_type, n_classes, train, evaluation, budget, seed, config)
                save_unit(path, identity, result)
            results.append(result)
            if on_unit is not None:
                on_unit(computed)
    return Run(
        results,
        {
            "procedure": procedure,
            "config": json.loads(json.dumps(asdict(config))),
            "conditions": conditions,
            "data": digests,
        },
    )


def run_record(run: Run) -> dict[str, object]:
    """A run as plain JSON: its identity and one record per probe, in planned order. What the
    report's tables are computed from, so that every figure in them can be recomputed."""
    return {"identity": run.identity, "records": [asdict(result) for result in run.results]}


def run_from_record(record: Mapping[str, object]) -> Run:
    """The inverse of ``run_record``. A file that names a probe twice is refused: the later
    record would silently stand in for the earlier one."""
    results = [result_from_record(r) for r in record["records"]]  # type: ignore[attr-defined]
    keys = [(r.label_type, r.budget, r.seed) for r in results]
    if len(set(keys)) != len(keys):
        raise ValueError("a probe is recorded more than once")
    return Run(results, dict(record["identity"]))  # type: ignore[call-overload]
