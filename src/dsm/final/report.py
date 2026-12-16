"""Markdown report and metrics record of the final evaluation of one role."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from dsm.calib.evaluate import FITTED, NATIVE
from dsm.calib.report import variant_record
from dsm.eval import metrics
from dsm.final.evaluate import Final
from dsm.final.frozen import Frozen
from dsm.label import evaluate as zero_shot
from dsm.label import probe_report
from dsm.reporting import md_table
from dsm.retrieval import report as retrieval_report
from dsm.retrieval.evaluate import Settings as RetrievalSettings
from dsm.retrieval.evaluate import budgets
from dsm.retrieval.queries import QuerySet
from dsm.triage.policy import Outcome
from dsm.triage.report import RULE_NAMES, outcome_record, verdict


def _pct(value: float) -> str:
    return f"{100 * value:.2f}"


def _accepted(result: Outcome) -> str:
    if result.accepted == 0:
        return "n/a"
    low, high = result.interval
    return f"{_pct(result.accuracy)} ({_pct(low)} to {_pct(high)})"


def _probe_rows(final: Final) -> list[list[object]]:
    assert final.probes is not None
    rows: list[list[object]] = []
    for label_type, per_budget in probe_report.summarise(final.probes.results).items():
        rows.append(
            [
                label_type,
                "none: zero-shot prompts",
                0,
                "",
                _pct(final.labels[label_type].zero_shot.accuracy),
                _pct(final.labels[label_type].zero_shot.macro_f1),
                "",
            ]
        )
        for budget, numbers in per_budget.items():
            low, high = numbers["macro_f1_min"], numbers["macro_f1_max"]
            assert isinstance(low, float) and isinstance(high, float)
            mean_accuracy, mean_f1 = numbers["accuracy_mean"], numbers["macro_f1_mean"]
            assert isinstance(mean_accuracy, float) and isinstance(mean_f1, float)
            rows.append(
                [
                    label_type,
                    "every labeled image" if budget == "all" else f"{int(budget):,} per class",
                    numbers["labels_used"],
                    numbers["runs"],
                    _pct(mean_accuracy),
                    _pct(mean_f1),
                    f"{_pct(low)} to {_pct(high)}" if numbers["runs"] != 1 else "",
                ]
            )
    return rows


def _calibration_rows(final: Final) -> list[list[object]]:
    rows: list[list[object]] = []
    for label_type, result in final.labels.items():
        for key, name in ((NATIVE, "encoder's own scale"), (FITTED, "fitted earlier")):
            variant = result.calibration.variants[key]
            s = variant.summary
            low, high = variant.ece_interval
            change = "n/a"
            if variant.ece_change is not None:
                point, c_low, c_high = variant.ece_change
                change = f"{100 * point:+.2f} ({100 * c_low:+.2f} to {100 * c_high:+.2f})"
            rows.append(
                [
                    label_type,
                    result.calibration.n,
                    name,
                    f"{variant.scales[0]:.2f}",
                    _pct(s.accuracy),
                    _pct(s.mean_confidence),
                    f"{_pct(s.ece)} ({_pct(low)} to {_pct(high)})",
                    change,
                    f"{s.nll:.4f}",
                    f"{s.brier:.4f}",
                ]
            )
    return rows


def _triage_rows(final: Final) -> list[list[object]]:
    rows: list[list[object]] = []
    for label_type, result in final.labels.items():
        everything = result.accept_all
        rows.append(
            [label_type, "", "none", "accept every label", _pct(1.0), _accepted(everything), ""]
        )
        for chosen_on, rules in result.rules.items():
            for (target, rule), applied in rules.items():
                outcome = applied.outcome
                rows.append(
                    [
                        label_type,
                        f"`{chosen_on}`",
                        f"{100 * target:.0f}%",
                        RULE_NAMES[rule],
                        _pct(outcome.coverage),
                        _accepted(outcome),
                        verdict(outcome, target),
                    ]
                )
    return rows


def _retrieval_rows(final: Final, k: int, level: float) -> tuple[list[str], list[list[object]]]:
    ks = [at.k for at in final.retrieval[0].scores.at]
    position = ks.index(k)
    with_subsets = any(r.subsets is not None for r in final.retrieval)
    headers = [
        "query",
        "images with an answer",
        "relevant",
        *(f"relevant in the first {n}" for n in ks),
        f"precision at {k} % (central {100 * level:.0f}% of resampled pools)",
        f"times the share of the pool, at {k}",
    ]
    if with_subsets:
        headers.append(f"relevant in the first {k} of a random part: mean (range)")
    rows: list[list[object]] = []
    for r in final.retrieval:
        at = r.scores.at[position]
        precision, lift = "counts only", "counts only"
        if r.enough and r.intervals is not None:
            low, high = r.intervals.precision[position]
            precision = f"{_pct(at.precision)} ({_pct(low)} to {_pct(high)})"
            lift = f"{at.lift:.1f}"
        row: list[object] = [
            f"`{r.query.id}`",
            r.scores.n,
            r.scores.n_relevant,
            *(f"{a.hits:g}" for a in r.scores.at),
            precision,
            lift,
        ]
        if with_subsets:
            part = "n/a"
            if r.subsets is not None:
                low, high = r.subsets.central[position]
                part = (
                    f"{r.subsets.mean[position]:.1f} ({low:g} to {high:g}) "
                    f"of {r.subsets.size:,} images"
                )
            row.append(part)
        rows.append(row)
    return headers, rows


def render(
    final: Final,
    frozen: Frozen,
    *,
    model_id: str,
    prompts: str,
    query_set: QuerySet,
    digest: str,
    retrieval_settings: RetrievalSettings,
    retrieval_k: int,
    train_role: str,
    frozen_files: Mapping[str, str],
    standing: Sequence[str],
    sized_like: str | None = None,
    notes: Sequence[str] = (),
) -> str:
    """The report of one role. ``standing`` says what the role is to the frozen choices:
    whether it took part in them, and what was checked before this run."""
    lines = [
        f"# Final evaluation on the `{final.role}` role",
        "",
        "<!-- Generated by scripts/final_eval.py. Do not edit by hand. -->",
        "",
        f"Encoder `{model_id}`, prompt set `{prompts}`, retrieval queries "
        f"`{query_set.version}` (SHA-256 `{digest}`). This run chose nothing from the labels "
        "of the evaluated role: prompts, confidence scales, acceptance thresholds and queries "
        "are read from the files below as earlier steps left them. The linear probes are "
        f"fitted on `{train_role}` labels only, with a strength chosen inside those labels.",
        "",
        *standing,
        "",
        md_table(
            ["read as given", "SHA-256"], [(f"`{p}`", f"`{d}`") for p, d in frozen_files.items()]
        ),
        "",
        "## Zero-shot labels",
        "",
        "Each image gets the class whose prompts its embedding is most similar to. Intervals "
        "are percentile bootstrap intervals over the scored images.",
        "",
    ]
    for result in final.labels.values():
        lines.append(zero_shot.render_result(result.zero_shot))
    if final.probes is not None:
        lines += [
            "## Linear probes",
            "",
            f"A linear classifier on the image embeddings, fitted on `{train_role}` labels: at "
            "most the stated number of labeled images per class, drawn at random once per "
            "run, or every labeled image. Scored on the same images as the zero-shot labels. "
            "The range is over the runs, which differ in the images drawn.",
            "",
            md_table(
                [
                    "label type",
                    "labels per class",
                    "labels used",
                    "runs",
                    "accuracy %, mean",
                    "macro F1 %, mean",
                    "macro F1 %, lowest to highest run",
                ],
                _probe_rows(final),
            ),
            "",
        ]
    lines += [
        "## Confidence",
        "",
        "The confidence of a label is the softmax of its scaled similarities. The fitted "
        "scale is the one the calibration record holds; here it is only applied. ECE is the "
        f"expected calibration error of the top label in {frozen.calibration.bins} bins of "
        "equal width; its interval and the interval of the change come from resampling the "
        "scored images with the scales held fixed.",
        "",
        md_table(
            [
                "label type",
                "images",
                "scale",
                "value",
                "accuracy %",
                "mean confidence %",
                "ECE %",
                "change in ECE, points",
                "NLL",
                "Brier",
            ],
            _calibration_rows(final),
        ),
        "",
        "## Accepting labels by confidence",
        "",
        "A rule accepts a label when its confidence under the fitted scale reaches a "
        "threshold; the thresholds were chosen earlier to reach a target accuracy among "
        'accepted labels and are applied here unchanged. "Guarded" rules chose the threshold '
        "from a lower confidence bound instead of the observed accuracy. Accepted is the "
        "share of images with a defined ground truth; the interval is a "
        f"{100 * frozen.triage.interval_level:.0f}% Wilson interval. The last column compares "
        'that interval with the target: "above" and "below" when the whole interval lies on '
        "one side, otherwise whether the observed accuracy reached the target."
        + (
            f" The rows whose thresholds were chosen on `{final.role}` show how the rules "
            "were fitted, not that they hold: those thresholds were chosen on these very "
            "labels."
            if final.role in frozen.thresholds
            else ""
        ),
        "",
        f"{len(frozen.thresholds)} sets of thresholds are applied, each chosen on the labels "
        "of the role named in the second column. All of them were fixed before the role of "
        "this report was evaluated, and none was named beforehand as the one to use. The "
        "last column is a statement about its own row; it is not a way to pick a set after "
        "the fact.",
        "",
        md_table(
            [
                "label type",
                "thresholds chosen on",
                "target",
                "rule",
                "accepted %",
                "accuracy of accepted % (interval)",
                "against the target",
            ],
            _triage_rows(final),
        ),
        "",
        "## Retrieval",
        "",
        "Images are ranked by cosine similarity with the embedded sentences of a query. An "
        "image is relevant when the dataset's attributes and box counts satisfy the query's "
        "condition; images for which the dataset cannot say are left out. Below "
        f"{retrieval_settings.min_relevant} relevant images a query is reported as counts "
        "only. The range of a precision is the central part of its values over resampled "
        "pools, not a checked confidence interval. A precision at k depends on the size of "
        "the pool, so numbers of pools of different sizes are not comparable as they stand.",
        "",
    ]
    headers, rows = _retrieval_rows(final, retrieval_k, retrieval_settings.level)
    lines += [md_table(headers, rows), ""]
    if any(r.subsets is not None for r in final.retrieval):
        lines += [
            "The last column scores random parts of this pool, drawn without replacement "
            f"{retrieval_settings.subset_draws} times; its range is the central "
            f"{100 * retrieval_settings.level:.0f}% of those draws. A part is as large as the "
            "pool of the same query "
            + (
                "in an earlier evaluation."
                if sized_like is None
                else f"on the `{sized_like}` role."
            ),
            "",
        ]
    lines += [
        "All queries together. The number expected at random is not drawn: it is the mean "
        "number of relevant images among as many results taken at random from each query's "
        "pool, k times the share of relevant images. One image can be relevant to two "
        "queries and is then counted for both.",
        "",
        md_table(
            [
                "first results per query",
                "results looked at",
                "relevant",
                "expected at random",
                "ratio",
            ],
            [
                (
                    b.k,
                    b.reviewed,
                    f"{b.found:g}",
                    f"{b.expected_at_random:.1f}",
                    "n/a" if b.ratio is None else f"{b.ratio:.1f}",
                )
                for b in budgets(final.retrieval)
            ],
        ),
        "",
        "## What these numbers are and are not",
        "",
        "- Ground truth is the dataset's own annotation. An image annotated `undefined` for "
        "one label type takes part in no measure of that label type; nothing here says how "
        "good its label is.",
        "- The intervals describe the choice of images within this role. The images of all "
        "roles come from the same dataset; nothing here covers other cameras, places or "
        "annotation rules.",
        "- Macro F1 is the mean over the classes that occur in the ground truth of this "
        "role, each with the same weight; the per-class tables show which classes carry it.",
        "- A rule that accepted nothing has no accuracy. A target counts as shown only when "
        'the last column says "above".',
        "- The script was run once. A probe row with several runs is a mean over fits that "
        "differ in the training images drawn and in the folds its strength was chosen on; "
        "nothing else here is repeated, and the only other randomness is seeded resampling.",
        *(f"- {note}" for note in notes),
        "",
    ]
    return "\n".join(lines)


def summarise(
    final: Final,
    frozen: Frozen,
    *,
    model_id: str,
    prompts: str,
    query_set: QuerySet,
    digest: str,
    retrieval_settings: RetrievalSettings,
) -> dict[str, object]:
    """The numbers of one role as plain JSON, in the layout of the earlier steps' records."""
    labels: dict[str, object] = {}
    for label_type, result in final.labels.items():
        z = result.zero_shot
        scores = metrics.class_scores(z.confusion)
        labels[label_type] = {
            "zero_shot": {
                "n_images": z.n_images,
                "n_undefined": z.n_undefined,
                "classes": list(z.classes),
                "confusion": z.confusion.tolist(),
                "accuracy": z.accuracy,
                "accuracy_interval": list(z.accuracy_ci),
                "macro_f1": z.macro_f1,
                "macro_f1_interval": list(z.macro_f1_ci),
                "balanced_accuracy": z.balanced_accuracy,
                "majority_class": z.majority_class,
                "majority_accuracy": z.majority_accuracy,
                "f1": dict(zip(z.classes, (float(v) for v in scores.f1), strict=True)),
            },
            "scored_differently": result.scored_differently,
            "score_entries_differing": result.score_entries_differing,
            "calibration": {
                "n": result.calibration.n,
                **{k: variant_record(v) for k, v in result.calibration.variants.items()},
            },
            "triage": {
                "accept_all": outcome_record(result.accept_all),
                "chosen_on": {
                    chosen_on: [
                        {
                            "target": target,
                            "rule": rule,
                            "thresholds": {
                                name: None if math.isinf(value) else value
                                for name, value in zip(
                                    z.classes, applied.policy.thresholds, strict=True
                                )
                            },
                            "outcome": outcome_record(applied.outcome),
                            "by_class": {
                                name: outcome_record(outcome)
                                for name, outcome in zip(z.classes, applied.by_class, strict=True)
                            },
                        }
                        for (target, rule), applied in rules.items()
                    ]
                    for chosen_on, rules in result.rules.items()
                },
            },
        }
    return {
        "role": final.role,
        "encoder": model_id,
        "prompts": prompts,
        "native_scale": frozen.native_scale,
        "scales": dict(frozen.scales),
        "labels": labels,
        "probes": None if final.probes is None else probe_report.summarise(final.probes.results),
        "retrieval": retrieval_report.summarise(
            {final.role: final.retrieval},
            retrieval_settings,
            model_id=model_id,
            query_set=query_set,
            digest=digest,
        ),
    }
