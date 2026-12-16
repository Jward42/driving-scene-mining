"""Compare prompt-set versions on the dev role for one encoder.

Every version is scored on the same stored image embeddings, so the only thing that differs
between two rows of the report is the wording of the prompts. Nothing here reads the test
role: prompts are a tuned setting.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from dsm.embed.spec import ModelSpec
from dsm.eval import metrics
from dsm.label.evaluate import render_result
from dsm.label.prompts import LABEL_TYPES, PromptSet
from dsm.label.selection import MEAN, CandidateResult, paired_differences
from dsm.reporting import md_table


@dataclass(frozen=True)
class VersionResult:
    prompt_set: PromptSet
    result: CandidateResult

    @property
    def version(self) -> str:
        return self.prompt_set.version


def leader(versions: Sequence[VersionResult]) -> VersionResult:
    """The version the freezing rule picks: highest mean macro F1, earliest on a tie."""
    if not versions:
        raise ValueError("no prompt version was scored")
    return max(versions, key=lambda v: v.result.mean_macro_f1)  # max keeps the first on ties


def _phrases_per_class(prompt_set: PromptSet) -> str:
    counts = sorted(
        {len(p) for classes in prompt_set.label_types.values() for p in classes.values()}
    )
    return str(counts[0]) if len(counts) == 1 else f"{counts[0]} to {counts[-1]}"


def _n_prompts(prompt_set: PromptSet) -> int:
    return sum(len(p) for t in LABEL_TYPES for p in prompt_set.prompts(t).values())


def _interval(triple: tuple[float, float, float]) -> str:
    point, low, high = triple
    mark = "" if low <= 0 <= high else " *"
    return f"{100 * point:+.2f} ({100 * low:+.2f} to {100 * high:+.2f}){mark}"


def metrics_payload(versions: Sequence[VersionResult]) -> dict[str, dict[str, object]]:
    """Plain numbers per version, for ``dvc metrics show`` and ``dvc metrics diff``."""
    payload: dict[str, dict[str, object]] = {}
    for v in versions:
        entry: dict[str, object] = {
            "mean_macro_f1": round(v.result.mean_macro_f1, 6),
            "mean_accuracy": round(v.result.mean_accuracy, 6),
        }
        for label_type, r in v.result.results.items():
            entry[label_type] = {
                "macro_f1": round(r.macro_f1, 6),
                "accuracy": round(r.accuracy, 6),
                "balanced_accuracy": round(r.balanced_accuracy, 6),
            }
        payload[v.version] = entry
    return payload


def render_summary(
    versions: Sequence[VersionResult], spec: ModelSpec, role: str, *, n_resamples: int = 1000
) -> str:
    """Markdown comparison of all versions, in the order they were written."""
    baseline, best = versions[0], leader(versions)
    first = baseline.result.results[LABEL_TYPES[0]]
    to_baseline = {
        v.version: paired_differences(v.result, baseline.result, n_resamples=n_resamples)
        for v in versions[1:]
    }
    to_best = {
        v.version: paired_differences(best.result, v.result, n_resamples=n_resamples)
        for v in versions
        if v is not best
    }
    out = [
        "# Prompt tuning",
        "",
        f"Zero-shot labeling of the `{role}` role ({first.n_images:,} images) with "
        f"`{spec.model_id}`. Every row scores the same stored image embeddings; only the "
        "prompts differ. Images whose ground truth is `undefined` are excluded per label "
        "type. The run that wrote this report read labels of the `dev` and `probe_train` "
        "roles only.",
        "",
        "## Versions, in the order they were written",
        "",
        md_table(
            ["version", "templates", "phrases per class", "prompts", "what it changes"],
            [
                (
                    f"`{v.version}`",
                    len(v.prompt_set.templates),
                    _phrases_per_class(v.prompt_set),
                    _n_prompts(v.prompt_set),
                    v.prompt_set.description,
                )
                for v in versions
            ],
        ),
        "",
        "The prompts of one class are embedded one by one, averaged, and the mean is scaled "
        "back to unit length. Each version has its own report under `reports/prompts/` with "
        "its prompts, per-class scores and confusion matrices.",
        "",
        "## Macro F1 in % (unweighted mean over classes)",
        "",
        md_table(
            ["version", *LABEL_TYPES, "mean"],
            [
                (
                    f"`{v.version}`",
                    *(100 * v.result.results[t].macro_f1 for t in LABEL_TYPES),
                    100 * v.result.mean_macro_f1,
                )
                for v in versions
            ],
        ),
        "",
        f"The freezing rule (configs/labeling.yaml) picks the highest `mean`: `{best.version}`.",
        "",
        f"## Difference to the baseline `{baseline.version}` "
        f"({n_resamples:,} paired bootstrap resamples)",
        "",
        "Macro F1 of each version minus that of the baseline, in percentage points, with a "
        "95% interval. Both sides are scored on the same resampled images in every round. "
        "`*` marks an interval that excludes zero.",
        "",
        md_table(
            ["version", *LABEL_TYPES, "mean"],
            [
                (f"`{version}`", *(_interval(d[t]) for t in LABEL_TYPES), _interval(d[MEAN]))
                for version, d in to_baseline.items()
            ],
        ),
        "",
        f"## How far ahead is `{best.version}`?",
        "",
        f"Macro F1 of `{best.version}` minus that of each other version, same method.",
        "",
        md_table(
            ["compared with", *LABEL_TYPES, "mean"],
            [
                (f"`{version}`", *(_interval(d[t]) for t in LABEL_TYPES), _interval(d[MEAN]))
                for version, d in to_best.items()
            ],
        ),
        "",
        "These intervals are exploratory. The leading version was picked as the best of "
        f"{len(versions)} on these same images, and later versions were written after "
        "looking at the dev results of earlier ones; the intervals account for neither, and "
        "they are not corrected for the number of comparisons. They describe sampling "
        "variation of the images only. In a resample that happens to contain no image of a "
        "very rare class, that class is left out of the macro average for that resample. "
        "A class with very few images, all of them found, shows no miss in any resample, so "
        "its uncertainty is understated. The held-out estimate for the frozen set is the "
        "one-time evaluation on the test role.",
        "",
        "## Accuracy in %",
        "",
        md_table(
            ["version", *LABEL_TYPES, "mean"],
            [
                (
                    f"`{v.version}`",
                    *(100 * v.result.results[t].accuracy for t in LABEL_TYPES),
                    100 * v.result.mean_accuracy,
                )
                for v in versions
            ],
        ),
        "",
        "Majority-class baseline accuracy, the same for every version: "
        + ", ".join(
            f"`{r.label_type}` {100 * r.majority_accuracy:.2f}% (always `{r.majority_class}`)"
            for r in baseline.result.results.values()
        )
        + ".",
        "",
        "## F1 per class in %",
        "",
    ]
    for label_type in LABEL_TYPES:
        scores = {
            v.version: metrics.class_scores(v.result.results[label_type].confusion)
            for v in versions
        }
        reference = baseline.result.results[label_type]
        out += [
            f"### `{label_type}`",
            "",
            md_table(
                ["class", "images", *(f"`{v.version}`" for v in versions)],
                [
                    (
                        name,
                        int(scores[baseline.version].support[i]),
                        *(100 * float(scores[v.version].f1[i]) for v in versions),
                    )
                    for i, name in enumerate(reference.classes)
                ],
            ),
            "",
        ]
    return "\n".join(out)


def render_version(version: VersionResult, spec: ModelSpec, role: str) -> str:
    """Markdown for one version: its prompts, then the scores of every label type."""
    prompt_set = version.prompt_set
    first = version.result.results[LABEL_TYPES[0]]
    out = [
        f"# Prompt set `{prompt_set.version}`",
        "",
        prompt_set.description,
        "",
        f"Scored on the `{role}` role ({first.n_images:,} images) with `{spec.model_id}`. "
        f"Mean macro F1 over the label types: {100 * version.result.mean_macro_f1:.2f}%. "
        "The run that wrote this report read labels of the `dev` and `probe_train` roles only.",
        "",
        "## Prompts",
        "",
        "Templates:",
        "",
        *(f"- `{template}`" for template in prompt_set.templates),
        "",
        "Phrases that fill the `{}` of every template:",
        "",
    ]
    for label_type in LABEL_TYPES:
        out += [
            md_table(
                [f"`{label_type}` class", "phrases"],
                [
                    (name, "; ".join(prompt_set.label_types[label_type][name]))
                    for name in prompt_set.prompts(label_type)
                ],
            ),
            "",
        ]
    out += ["## Scores", ""]
    for label_type in LABEL_TYPES:
        out.append(render_result(version.result.results[label_type]))
    return "\n".join(out)
