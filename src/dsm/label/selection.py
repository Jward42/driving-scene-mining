"""Compare candidate models on the dev role with a fixed baseline prompt set."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dsm.embed import store
from dsm.embed.spec import ModelSpec
from dsm.eval import metrics
from dsm.label import textstore
from dsm.label.evaluate import LabelTypeResult, evaluate
from dsm.label.prompts import LABEL_TYPES, PromptSet
from dsm.label.zeroshot import similarities
from dsm.reporting import md_table


@dataclass(frozen=True)
class RunFacts:
    """What the extraction that filled a store recorded about itself."""

    images_per_second: float | None  # end to end; None unless one run encoded everything
    precision: str | None
    gpus: tuple[str, ...]  # every GPU named by a run that touched the store


@dataclass(frozen=True)
class CandidateResult:
    spec: ModelSpec
    dim: int
    results: Mapping[str, LabelTypeResult]
    ids_sha256: str  # digest of the scored image ids, in the order of the result rows
    run: RunFacts

    @property
    def images_per_second(self) -> float | None:
        return self.run.images_per_second

    @property
    def mean_macro_f1(self) -> float:
        return float(np.mean([r.macro_f1 for r in self.results.values()]))

    @property
    def mean_accuracy(self) -> float:
        return float(np.mean([r.accuracy for r in self.results.values()]))


#: Key under which the mean over label types is reported next to the label types themselves.
MEAN = "mean"


def _macro_f1_by_type(
    candidate: CandidateResult, rows: np.ndarray, label_types: Sequence[str]
) -> np.ndarray:
    """Macro F1 per label type on the given rows, followed by their mean."""
    values = []
    for label_type in label_types:
        result = candidate.results[label_type]
        truth = result.truth_index[rows]
        defined = truth >= 0
        n = len(result.classes)
        matrix = metrics.confusion_matrix(truth[defined], result.predicted_index[rows][defined], n)
        values.append(metrics.macro_f1(matrix))
    return np.array([*values, float(np.mean(values))])


def paired_differences(
    a: CandidateResult,
    b: CandidateResult,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, tuple[float, float, float]]:
    """Macro F1 of ``a`` minus that of ``b`` with paired bootstrap intervals.

    Returns ``(difference, low, high)`` per label type and under ``MEAN`` for the mean over
    label types. Both sides labeled the same images, so the same resampled images are scored
    for both in every round. Image-to-image difficulty then cancels out of the difference,
    which makes the interval much narrower than comparing two separate intervals would
    suggest. An interval that excludes zero means the evaluation set can tell them apart.
    """
    if a.ids_sha256 != b.ids_sha256:
        # Equal counts are not enough: row i must be the same image on both sides.
        raise ValueError("candidates were evaluated on different images")
    if set(a.results) != set(b.results):
        raise ValueError("candidates were scored on different label types")
    label_types = list(a.results)  # one order for both sides, whatever order b was built in
    for label_type in label_types:
        left, right = a.results[label_type], b.results[label_type]
        if left.classes != right.classes:
            raise ValueError(f"{label_type}: candidates were scored on different classes")
        if not np.array_equal(left.truth_index, right.truth_index):
            # The same image ids with other labels: the difference would mix a change of
            # the predictions with a change of what counts as correct.
            raise ValueError(f"{label_type}: candidates were scored against different truth")
    n = a.results[label_types[0]].truth_index.size
    rng = np.random.default_rng(seed)
    everything = np.arange(n)
    point = _macro_f1_by_type(a, everything, label_types) - _macro_f1_by_type(
        b, everything, label_types
    )
    differences = np.empty((n_resamples, len(point)))
    for i in range(n_resamples):
        rows = rng.integers(0, n, size=n)
        differences[i] = _macro_f1_by_type(a, rows, label_types) - _macro_f1_by_type(
            b, rows, label_types
        )
    tail = (1 - confidence) / 2
    low, high = np.quantile(differences, [tail, 1 - tail], axis=0)
    return {
        key: (float(point[k]), float(low[k]), float(high[k]))
        for k, key in enumerate([*label_types, MEAN])
    }


def paired_difference(
    a: CandidateResult,
    b: CandidateResult,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean macro F1 of ``a`` minus that of ``b``; see :func:`paired_differences`."""
    return paired_differences(a, b, n_resamples=n_resamples, confidence=confidence, seed=seed)[MEAN]


def recorded_run(store_dir: Path) -> RunFacts:
    """Rate, precision and GPUs as recorded by the extraction runs of a store.

    The rate is that of an invocation that encoded every image. A store that was filled
    over several resumed runs has no single clean measurement, and none is made up for it.
    The GPUs are those of every run that touched the store, started or finished, so a rate
    is never attributed to hardware that only one of several runs used.
    """
    precision = store.read_meta(store_dir).get("produced_with", {}).get("precision")
    rate: float | None = None
    gpus: set[str] = set()
    path = store_dir / "runs.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            name = (record.get("run", {}).get("gpu") or {}).get("name")
            if name:
                gpus.add(name)
            stats = record.get("stats")  # absent in the line written when a run starts
            if stats and rate is None and stats["images_encoded"] == stats["n_images"]:
                rate = stats["images_per_second"] or None
    return RunFacts(rate, precision, tuple(sorted(gpus)))


def evaluate_candidate(
    spec: ModelSpec,
    store_dir: Path,
    text_path: Path,
    prompt_set: PromptSet,
    truth: Mapping[str, Mapping[str, str]],
    reference_truth: Mapping[str, Sequence[str]],
    *,
    n_resamples: int = 1000,
) -> CandidateResult:
    """Score one candidate. ``truth`` maps label type -> image id -> ground-truth value."""
    ids, images = store.load(store_dir, model_id=spec.model_id)
    for label_type in LABEL_TYPES:
        if set(ids) != set(truth[label_type]):
            raise store.StoreMismatchError(
                f"{store_dir} does not hold exactly the images that have {label_type} labels"
            )
    results: dict[str, LabelTypeResult] = {}
    for label_type in LABEL_TYPES:
        classes, matrix = textstore.read_class_matrix(
            text_path, prompt_set, label_type, spec.text_model_id
        )
        labels = [truth[label_type][image_id] for image_id in ids]
        results[label_type] = evaluate(
            label_type,
            classes,
            similarities(images, matrix),
            labels,
            reference_truth[label_type],
            n_resamples=n_resamples,
        )
    return CandidateResult(
        spec, images.shape[1], results, store.ids_digest(ids), recorded_run(store_dir)
    )


def _describe_prompts(prompt_set: PromptSet) -> str:
    counts = sorted({len(p) for t in LABEL_TYPES for p in prompt_set.prompts(t).values()})
    if counts == [1]:
        return "one prompt per class"
    if len(counts) == 1:
        return f"{counts[0]} prompts per class, averaged"
    return f"{counts[0]} to {counts[-1]} prompts per class, averaged"


def _recorded(values: Sequence[str | None]) -> str:
    return ", ".join(sorted({v or "not recorded" for v in values}))


def render(
    candidates: Sequence[CandidateResult],
    prompt_set: PromptSet,
    role: str,
    *,
    n_resamples: int = 1000,
) -> str:
    """Markdown comparison, best mean macro F1 first."""
    ranked = sorted(candidates, key=lambda c: (-c.mean_macro_f1, c.spec.slug))
    first = ranked[0].results[LABEL_TYPES[0]]
    best = ranked[0]
    gaps = []
    for other in ranked[1:]:
        point, low, high = paired_difference(best, other, n_resamples=n_resamples)
        separated = "yes" if low > 0 or high < 0 else "no"
        gaps.append(
            (
                f"{other.spec.name} ({other.spec.pretrained})",
                other.spec.resize_mode,
                100 * point,
                f"{100 * low:.2f} to {100 * high:.2f}",
                separated,
            )
        )
    out = [
        "# Model selection",
        "",
        f"Zero-shot labeling of the `{role}` role ({first.n_images:,} images) with prompt set "
        f"`{prompt_set.version}`: {_describe_prompts(prompt_set)}, the same for every "
        "candidate. Images whose ground truth is `undefined` are excluded per label type. "
        "The run that wrote this report read labels of the `dev` and `probe_train` roles only.",
        "",
        "`resize` is how the 1280x720 frame is made square: `shortest` crops the centre, "
        "`squash` distorts the whole frame, `longest` pads it.",
        "",
        "## Macro F1 in % (unweighted mean over classes)",
        "",
        md_table(
            ["model", "resize", "dim", *LABEL_TYPES, "mean", "images/s"],
            [
                (
                    f"{c.spec.name} ({c.spec.pretrained})",
                    c.spec.resize_mode,
                    c.dim,
                    *(100 * c.results[t].macro_f1 for t in LABEL_TYPES),
                    100 * c.mean_macro_f1,
                    c.images_per_second,
                )
                for c in ranked
            ],
        ),
        "",
        "Candidates are ranked by the `mean` column: macro F1 averaged over the three label "
        "types. The rule is part of the code that writes this report. Macro F1 is used rather "
        "than accuracy because the classes are very unequal in size and the rare ones matter "
        "here. It averages over the classes that occur in the ground truth being scored.",
        "",
        f"## How far ahead is the first row? ({n_resamples:,} paired bootstrap resamples)",
        "",
        f"Mean macro F1 of `{best.spec.name} ({best.spec.pretrained})` with `"
        f"{best.spec.resize_mode}` minus that of each other candidate, in percentage points, "
        "with a 95% interval. Both candidates are scored on the same resampled images in "
        "every round. `separated` says whether the interval excludes zero.",
        "",
        md_table(["compared with", "resize", "difference", "95% interval", "separated"], gaps),
        "",
        "These intervals are exploratory. The reference row was picked as the best of "
        f"{len(ranked)} on these same images, which the intervals do not account for, and "
        f"they are not corrected for making {len(gaps)} comparisons at once; an interval that "
        "only just excludes zero is weak evidence. They describe sampling variation of the "
        "images only: a different prompt wording could move every number in this report, and "
        "by a different amount for each model. In a resample that happens to contain no image "
        "of a very rare class, that class is left out of the macro average for that resample.",
        "",
        "## Accuracy in %",
        "",
        md_table(
            ["model", "resize", *LABEL_TYPES, "mean"],
            [
                (
                    f"{c.spec.name} ({c.spec.pretrained})",
                    c.spec.resize_mode,
                    *(100 * c.results[t].accuracy for t in LABEL_TYPES),
                    100 * c.mean_accuracy,
                )
                for c in ranked
            ],
        ),
        "",
        "Majority-class baseline accuracy, the same for every model: "
        + ", ".join(
            f"`{r.label_type}` {100 * r.majority_accuracy:.2f}% (always `{r.majority_class}`)"
            for r in ranked[0].results.values()
        )
        + ".",
        "",
        "`images/s` is the end-to-end rate (JPEG decoding, resizing, model, writing) of an "
        "extraction run that encoded every image of the store, as that run recorded it; "
        "`n/a` where no single run did. Recorded precision: "
        f"{_recorded([c.run.precision for c in ranked])}. GPUs named by any run that touched "
        f"these stores: {_recorded([g for c in ranked for g in c.run.gpus] or [None])}. The "
        "clock starts before the image-loading processes are launched, so the rate includes "
        "their start-up time. It is an indication for choosing a model, not a benchmark.",
        "",
    ]
    return "\n".join(out)
