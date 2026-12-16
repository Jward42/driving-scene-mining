"""Report on a run of linear probes: scores by label limit next to zero-shot, where the
difference comes from, and how far a second run under other conditions differs.

Nothing here changes a result; ``dsm.label.probe`` computes them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from dsm.eval import metrics
from dsm.label.probe import ProbeConfig, ProbeResult, Run
from dsm.reporting import md_table


@dataclass(frozen=True)
class ZeroShotReference:
    """Zero-shot scores of the frozen prompts on the same evaluation images."""

    prompt_version: str
    confusion: Mapping[str, np.ndarray]  # label type -> matrix


@dataclass(frozen=True)
class Comparison:
    """The results of the same experiment run once more under conditions that should not
    matter, to show how much they do."""

    description: str  # what was different, as a clause: "with 1 thread instead of 8"
    results: Sequence[ProbeResult]


def _threads(conditions: Sequence[str]) -> str:
    counts = sorted({int(c.rsplit(": ", 1)[1].split()[0]) for c in conditions})
    if len(counts) == 1:
        return f"{counts[0]} thread" + ("" if counts[0] == 1 else "s")
    return f"{counts[0]} to {counts[-1]} threads"


def compare(run: Run, reference: Run) -> Comparison:
    """Set a second run against ``run``, after checking that it is the same experiment.

    The two must have been computed by the same procedure from the same arrays with the same
    settings, the number of threads aside, and hold the same probes with the same training
    counts and the same evaluation images per class. What may differ is the conditions, and
    the description of the difference is taken from what the two runs recorded.
    """
    mine, theirs = run.identity, reference.identity
    for part, what in (("procedure", "by another procedure"), ("data", "from other data")):
        if mine[part] != theirs[part]:
            raise ValueError(f"the reference run was computed {what}; make it again")
    without_threads = [
        {k: v for k, v in identity["config"].items() if k != "threads"}  # type: ignore[attr-defined]
        for identity in (mine, theirs)
    ]
    if without_threads[0] != without_threads[1]:
        raise ValueError("the reference run was computed with other settings; make it again")
    here = {(r.label_type, r.budget, r.seed): r for r in run.results}
    there = {(r.label_type, r.budget, r.seed): r for r in reference.results}
    if set(here) != set(there) or len(there) != len(reference.results):
        raise ValueError("the reference run does not hold the same probes as this run")
    for key, a in here.items():
        b = there[key]
        same_training = (a.n_train, a.train_per_class) == (b.n_train, b.train_per_class)
        same_images = a.matrix.shape == b.matrix.shape and bool(
            (a.matrix.sum(axis=1) == b.matrix.sum(axis=1)).all()
        )
        if not (same_training and same_images):
            raise ValueError(f"the reference run differs in the data of probe {key}")
    if mine["conditions"] == theirs["conditions"]:
        description = "under the same recorded thread pools"
    else:
        description = (
            f"with {_threads(theirs['conditions'])} instead of "  # type: ignore[arg-type]
            f"{_threads(mine['conditions'])} in the numeric libraries"  # type: ignore[arg-type]
        )
    return Comparison(description, [there[key] for key in here])


def _spread(values: Sequence[float]) -> str:
    if len(values) == 1:
        return f"{100 * values[0]:.2f}"
    return (
        f"{100 * float(np.mean(values)):.2f} ({100 * min(values):.2f} to {100 * max(values):.2f})"
    )


def _budget_name(budget: int | None) -> str:
    return "all" if budget is None else f"{budget:,}"


def summarise(results: Sequence[ProbeResult]) -> dict[str, dict[str, dict[str, object]]]:
    """Plain numbers per label type and budget, for ``dvc metrics``."""
    out: dict[str, dict[str, dict[str, object]]] = {}
    for label_type in dict.fromkeys(r.label_type for r in results):
        per_budget: dict[str, dict[str, object]] = {}
        mine = [r for r in results if r.label_type == label_type]
        for budget in dict.fromkeys(r.budget for r in mine):
            runs = [r for r in mine if r.budget == budget]
            per_budget["all" if budget is None else str(budget)] = {
                "runs": len(runs),
                "labels_used": runs[0].n_train,
                "accuracy_mean": round(float(np.mean([r.accuracy for r in runs])), 6),
                "macro_f1_mean": round(float(np.mean([r.macro_f1 for r in runs])), 6),
                "macro_f1_min": round(min(r.macro_f1 for r in runs), 6),
                "macro_f1_max": round(max(r.macro_f1 for r in runs), 6),
            }
        out[label_type] = per_budget
    return out


def render(
    results: Sequence[ProbeResult],
    classes: Mapping[str, Sequence[str]],
    zero_shot: ZeroShotReference,
    config: ProbeConfig,
    model_id: str,
    train_role: str,
    eval_role: str,
    n_eval: Mapping[str, int],
    notes: Sequence[str] = (),
    comparison: Comparison | None = None,
) -> str:
    """Markdown report: scores by label budget next to zero-shot, then per-class F1.

    ``notes`` are sentences about this particular experiment that the results cannot show,
    such as how its settings came about; they are printed as given. ``comparison`` adds a
    section that sets a second run of the same units against this one.
    """
    label_types = list(classes)
    budgets: list[int | None] = [*config.budgets, None]

    def runs(label_type: str, budget: int | None) -> list[ProbeResult]:
        return [r for r in results if r.label_type == label_type and r.budget == budget]

    out = [
        "# Linear probes",
        "",
        f"A logistic regression per label type on the stored embeddings of `{model_id}`, "
        f"fitted on labeled images of the `{train_role}` role and scored on the "
        f"`{eval_role}` role. The encoder is not trained. `labels per class` is an upper "
        "limit: a class with fewer labeled images contributes all it has. Each limit is "
        f"drawn {config.seeds} times with different random samples; the full set is fitted "
        "once.",
        "",
        f"The L2 strength of every probe is chosen among {len(config.alphas)} values by "
        f"{config.folds}-fold cross-validation inside its own training sample, so no "
        f"`{eval_role}` label takes part in fitting a probe or in choosing its strength from "
        "that list. The list itself, the encoder and the prompt set are settings of the "
        f"experiment and were fixed by someone who had seen `{eval_role}` scores; the notes "
        "at the end say how. The zero-shot row uses prompt set "
        f"`{zero_shot.prompt_version}`, whose wording was chosen on these same "
        f"`{eval_role}` images; that favours the zero-shot row.",
        "",
        "Inputs are the stored unit-length embeddings, not standardised per coordinate. The "
        f"solver is L-BFGS with a gradient threshold of {config.tol:g}, run with "
        f"{config.threads} threads; a fit that the solver does not declare finished within "
        f"{config.max_iter:,} iterations stops the run. Cells with several runs give the mean "
        "and, in brackets, the lowest and highest run.",
        "",
    ]
    for label_type in label_types:
        reference = zero_shot.confusion[label_type]
        rows: list[tuple[object, ...]] = [
            (
                f"zero-shot (`{zero_shot.prompt_version}`)",
                0,
                1,
                f"{100 * metrics.accuracy(reference):.2f}",
                f"{100 * metrics.macro_f1(reference):.2f}",
                "",
            )
        ]
        for budget in budgets:
            group = runs(label_type, budget)
            chosen = sorted({r.alpha for r in group}, reverse=True)
            times = {alpha: sum(r.alpha == alpha for r in group) for alpha in chosen}
            rows.append(
                (
                    _budget_name(budget),
                    group[0].n_train,
                    len(group),
                    _spread([r.accuracy for r in group]),
                    _spread([r.macro_f1 for r in group]),
                    ", ".join(
                        f"{alpha:g}"
                        if len(group) == 1
                        else f"{alpha:g} ({times[alpha]} of {len(group)})"
                        for alpha in chosen
                    ),
                )
            )
        out += [
            f"## `{label_type}` ({n_eval[label_type]:,} scored images)",
            "",
            md_table(
                [
                    "labels per class",
                    "labels used",
                    "runs",
                    "accuracy %",
                    "macro F1 %",
                    "L2 strength chosen",
                ],
                rows,
            ),
            "",
        ]

    zero_shot_mean = float(np.mean([metrics.macro_f1(zero_shot.confusion[t]) for t in label_types]))
    mean_rows: list[tuple[object, ...]] = [
        (f"zero-shot (`{zero_shot.prompt_version}`)", f"{100 * zero_shot_mean:.2f}")
    ]
    for budget in budgets:
        seeds = sorted({r.seed for r in runs(label_types[0], budget)})
        per_seed = [
            float(
                np.mean(
                    [
                        next(r for r in runs(t, budget) if r.seed == seed).macro_f1
                        for t in label_types
                    ]
                )
            )
            for seed in seeds
        ]
        mean_rows.append((_budget_name(budget), _spread(per_seed)))
    out += [
        "## Mean macro F1 over the label types",
        "",
        md_table(["labels per class", "mean macro F1 %"], mean_rows),
        "",
        "Run number `s` uses seed `s` for every label type, and the mean is taken per run "
        "before averaging over runs.",
        "",
        "## F1 per class in % (mean over runs)",
        "",
    ]
    for label_type in label_types:
        names = list(classes[label_type])
        reference_scores = metrics.class_scores(zero_shot.confusion[label_type])
        full = runs(label_type, None)[0]
        columns = []
        for budget in budgets:
            group = runs(label_type, budget)
            columns.append(np.mean([metrics.class_scores(r.matrix).f1 for r in group], axis=0))
        out += [
            f"### `{label_type}`",
            "",
            md_table(
                [
                    "class",
                    f"{eval_role} images",
                    f"{train_role} labels",
                    "zero-shot",
                    *(_budget_name(b) for b in budgets),
                ],
                [
                    (
                        name,
                        int(reference_scores.support[i]),
                        full.train_per_class[i],
                        100 * float(reference_scores.f1[i]),
                        *(100 * float(column[i]) for column in columns),
                    )
                    for i, name in enumerate(names)
                ],
            ),
            "",
        ]
    out += [
        "## Where the difference to zero-shot comes from",
        "",
        "Macro F1 gives every class one vote, so a class with a handful of "
        f"`{eval_role}` images moves it as much as one with thousands. Each cell is the "
        "class's F1 with the probe minus its zero-shot F1, divided by the number of classes "
        f"that occur among the `{eval_role}` images: its share, in percentage points, of the "
        "difference in macro F1 in the last row.",
        "",
    ]
    for label_type in label_types:
        names = list(classes[label_type])
        reference_scores = metrics.class_scores(zero_shot.confusion[label_type])
        present = reference_scores.support > 0
        shares = []
        for budget in budgets:
            group = runs(label_type, budget)
            f1 = np.mean([metrics.class_scores(r.matrix).f1 for r in group], axis=0)
            shares.append(100 * (f1 - reference_scores.f1) * present / int(present.sum()))
        out += [
            f"### `{label_type}`",
            "",
            md_table(
                ["class", f"{eval_role} images", *(_budget_name(b) for b in budgets)],
                [
                    *(
                        (
                            name,
                            int(reference_scores.support[i]),
                            *(f"{float(share[i]):+.2f}" for share in shares),
                        )
                        for i, name in enumerate(names)
                    ),
                    (
                        "macro F1, probe minus zero-shot",
                        "",
                        *(f"{float(share.sum()):+.2f}" for share in shares),
                    ),
                ],
            ),
            "",
        ]
    smallest = config.budgets[0]
    rarest = []
    for label_type in label_types:
        full = runs(label_type, None)[0]
        i = int(np.argmin(full.train_per_class))
        members, pool = full.train_per_class[i], full.n_train
        wanted = min(smallest, members)
        # Expected position of the k-th of K members in a random order of N images.
        expected = wanted * (pool + 1) / (members + 1)
        rarest.append(
            f"`{label_type}` {classes[label_type][i]} ({members:,} of {pool:,}): "
            + (f"{wanted}" if wanted == smallest else f"all {wanted}, fewer than the limit,")
            + f" after about {expected:,.0f} images"
        )
    edge = sorted(
        {
            f"`{r.label_type}` at {_budget_name(r.budget)}"
            for r in results
            if r.alpha in (min(config.alphas), max(config.alphas))
        }
    )
    if comparison is not None:
        other = {(r.label_type, r.budget, r.seed): r for r in comparison.results}
        if set(other) != {(r.label_type, r.budget, r.seed) for r in results} or len(other) != len(
            comparison.results
        ):
            raise ValueError("the comparison does not hold the same probes as this run")
        rows = []
        for label_type in label_types:
            for budget in budgets:
                group = runs(label_type, budget)
                twins = [other[(r.label_type, r.budget, r.seed)] for r in group]
                here = float(np.mean([r.macro_f1 for r in group]))
                there = float(np.mean([r.macro_f1 for r in twins]))
                rows.append(
                    (
                        f"`{label_type}`",
                        _budget_name(budget),
                        len(group),
                        sum(a.confusion != b.confusion for a, b in zip(group, twins, strict=True)),
                        sum(a.alpha != b.alpha for a, b in zip(group, twins, strict=True)),
                        f"{100 * here:.2f}",
                        f"{100 * there:.2f}",
                        f"{100 * (here - there):+.2f}",
                    )
                )
        out += [
            "## How much the numeric conditions matter",
            "",
            f"The same probes were fitted once more {comparison.description}. A regularised "
            "logistic regression has one optimum, so two runs that reached it would agree "
            "up to rounding in the last step. Where the rows below differ, the solver "
            "stopped short of it, at a point that depends on rounding along the way. Such "
            "differences come on top of the spread over samples. One second run shows that "
            "they exist and roughly how large they are; it does not bound them.",
            "",
            md_table(
                [
                    "label type",
                    "labels per class",
                    "probes",
                    "with another confusion matrix",
                    "with another strength",
                    "mean macro F1 %, this run",
                    "other run",
                    "difference",
                ],
                rows,
            ),
            "",
        ]
    out += [
        "## What these numbers are and are not",
        "",
        f"- They are `{eval_role}` numbers. The test role has not been evaluated.",
        "- A sample with a limit per class is balanced as far as the data allows, while the "
        f"`{eval_role}` images have the natural, very unequal class shares. A probe fitted "
        "on a balanced sample can be expected to predict rare classes more readily than "
        "they occur, at a cost in accuracy; the rows with a limit do have lower accuracy "
        "than `all`, but no run here separates that cause from the others. No class "
        "weighting or prior correction is applied. A class with fewer labeled images than "
        "the limit stays at what it has, so the class shares also differ from one limit to "
        "the next, and no row isolates the effect of balance from the effect of size.",
        "- The row `all` differs from the rows above it in two ways at once: it has more "
        "labels, and its training images have the natural class shares. The step from the "
        "largest limit to `all` therefore does not show what more labels alone would add.",
        "- `labels used` counts the labels a probe was fitted on, not what it costs to get "
        "them. The samples are drawn from a pool that is already labeled, so the images of a "
        "rare class can be picked out. Someone going through the labeled "
        f"`{train_role}` images of a label type in random order would on average have seen "
        "k (N + 1) / (K + 1) of the N images when the k-th of a class with K members turns "
        f"up. For a limit of {smallest} and the rarest class of each label type: "
        + "; ".join(rarest)
        + ".",
        "- The spread over runs reflects which images were drawn and how the folds fell; "
        "one seed sets both, and run number `s` uses seed `s` everywhere. It is the lowest "
        f"and highest of {config.seeds} runs, not an interval, and it does not include the "
        f"sampling variation of the `{eval_role}` images. No interval for a probe or for its "
        "difference to zero-shot is computed here.",
        "- The strengths tried were "
        + ", ".join(f"{alpha:g}" for alpha in sorted(config.alphas, reverse=True))
        + ". "
        + (
            "Probes whose chosen strength is the first or last of these, so that a value "
            "outside the range might do better: " + "; ".join(edge) + "."
            if edge
            else "No probe chose the first or last of them."
        ),
        *(f"- {note}" for note in notes),
        "",
    ]
    return "\n".join(out)
