"""Markdown report and metrics record of the retrieval evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dsm.reporting import md_table
from dsm.retrieval.evaluate import QueryResult, Settings, budgets
from dsm.retrieval.queries import QuerySet


def _pct(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}"


def _with_interval(value: float, interval: tuple[float, float], scale: float, digits: int) -> str:
    low, high = interval
    return f"{scale * value:.{digits}f} ({scale * low:.{digits}f} to {scale * high:.{digits}f})"


def _condition(result: QueryResult) -> str:
    query = result.query
    parts = [f"{t} is {' or '.join(v)}" for t, v in query.attributes.items()]
    for rule in query.boxes:
        parts.append(f"at least {rule.min_count} box of {' or '.join(rule.any_of)}")
    return "; ".join(parts)


def render(
    results: Mapping[str, Sequence[QueryResult]],
    settings: Settings,
    *,
    model_id: str,
    query_set: QuerySet,
    digest: str,
    sized_like: Mapping[str, str] | None = None,
    figure: str | None = None,
    figure_k: int | None = None,
    notes: Sequence[str] = (),
) -> str:
    """Render the report; ``results`` maps a data role to the results of every query.

    ``sized_like`` names, for a role whose results carry random parts of the pool, the role
    whose pool sizes those parts were given.
    """
    level = f"{100 * settings.level:g}%"
    roles = list(results)
    first = results[roles[0]]
    lines = [
        "# Retrieval of rare scenes by text query",
        "",
        f"Encoder: `{model_id}`. Query set: `{query_set.version}`, {len(query_set.queries)} "
        f"queries (SHA-256 of its definition: `{digest[:16]}`). Pools: "
        f"{', '.join(f'`{role}`' for role in roles)}. The test role is not read.",
        "",
        "Each query is a few sentences. They are embedded with the text encoder and averaged, "
        "and all images of a pool are ranked by cosine similarity with that average. The "
        "ranking is scored against a ground truth put together from the dataset's own "
        "labels: image attributes and the number of 2D boxes per category. Nothing is fitted: "
        "the sentences were written and committed before any score was computed, and no "
        "threshold or weight is chosen on labels.",
        "",
        "- **Precision at k**: the share of the first k results that are relevant.",
        "- **Recall at k**: the share of all relevant images of the pool that are among the "
        "first k results.",
        "- **Lift at k**: precision at k divided by the share of relevant images in the pool. "
        "That share is the precision a random draw of k images has on average, so the lift "
        "says how many times more relevant images the query puts in front of a reviewer than "
        "random sampling does.",
        "",
        "Images with equal scores have no order; where the cut after k results divides such a "
        "group, it counts with its share of relevant images, so a count can be a fraction. "
        "An image is left out of a query's pool when its labels do not answer the query: an "
        "attribute the query asks for is `undefined` and no other condition rules the image "
        "out.",
        "",
        f"Where a pool holds fewer than {settings.min_relevant} relevant images for a query, "
        "only counts are given for it: no share, no rate and no range. A share computed from "
        "a handful of images moves by a large step with each of them.",
        "",
        "## The queries",
        "",
        md_table(
            ["query", "relevant when", "sentences"],
            [
                [
                    f"`{r.query.id}`",
                    _condition(r),
                    "<br>".join(f"“{text}”" for text in r.query.texts),
                ]
                for r in first
            ],
        ),
        "",
    ]
    if figure is not None and figure_k is not None:
        lines += [
            f"![Share of relevant images in the pool and among the first {figure_k} results]"
            f"({figure})",
            "",
            f"Hollow: share of relevant images in the whole pool. Filled: precision of the "
            f"first {figure_k} results, with the central {level} of resampled pools. Rows "
            f"with fewer than {settings.min_relevant} relevant images in the pool carry "
            "their counts only. The axis is logarithmic; a precision of zero is drawn at its "
            "left end.",
            "",
        ]
    for role in roles:
        role_results = results[role]
        ks = [at.k for at in role_results[0].scores.at]
        lines += [
            f"## Pool `{role}`",
            "",
            "### What the first results contain",
            "",
            md_table(
                ["query", "images scored", "left out", "relevant", "share of pool %"]
                + [f"relevant in first {k}" for k in ks]
                + [f"recall at {ks[-1]} %"],
                [
                    [
                        f"`{r.query.id}`",
                        r.scores.n,
                        r.n_unknown,
                        r.scores.n_relevant,
                        _pct(r.scores.prevalence, 3) if r.enough else "n/a",
                        *[f"{at.hits:g}" for at in r.scores.at],
                        _pct(r.scores.at[-1].recall)
                        if r.enough and r.scores.at[-1].recall is not None
                        else "n/a",
                    ]
                    for r in role_results
                ],
            ),
            "",
        ]
        capped = [
            f"`{r.query.id}` ({r.scores.n_relevant})"
            for r in role_results
            if r.scores.n_relevant < ks[-1]
        ]
        if capped:
            lines += [
                f"Fewer than {ks[-1]} relevant images exist for {', '.join(capped)}: no "
                f"ranking can fill the first {ks[-1]} results with them.",
                "",
            ]
        enough = [r for r in role_results if r.intervals is not None]
        lines += [
            f"### Precision and lift (with the central {level} of resampled pools)",
            "",
            md_table(
                ["query"] + [f"precision at {k} %" for k in ks] + [f"lift at {k}" for k in ks],
                [
                    [
                        f"`{r.query.id}`",
                        *[
                            _with_interval(at.precision, interval, 100, 1)
                            for at, interval in zip(r.scores.at, r.intervals.precision, strict=True)
                        ],
                        *(
                            [
                                _with_interval(at.lift or 0.0, interval, 1, 1)
                                for at, interval in zip(r.scores.at, r.intervals.lift, strict=True)
                            ]
                            if r.intervals.lift is not None
                            else [f"{at.lift:.1f}" for at in r.scores.at if at.lift is not None]
                        ),
                    ]
                    for r in enough
                    if r.intervals is not None
                ],
            ),
            "",
        ]
        few = [f"`{r.query.id}` ({r.scores.n_relevant})" for r in role_results if not r.enough]
        if few:
            lines += [
                f"Counts only, fewer than {settings.min_relevant} relevant images in this "
                f"pool: {', '.join(few)}.",
                "",
            ]
        lines += [
            "### All queries together",
            "",
            "A result counts once per query it was returned for, and an image relevant to two "
            "queries counts for both, among the results and in the random draws alike. The "
            "row counts pairs of query and result, not distinct images.",
            "",
            md_table(
                [
                    "first k per query",
                    "results looked at",
                    "relevant results",
                    "expected from random draws",
                    "ratio",
                ],
                [
                    [
                        b.k,
                        b.reviewed,
                        f"{b.found:g}",
                        f"{b.expected_at_random:.1f}",
                        f"{b.ratio:.1f}" if b.ratio is not None else "n/a",
                    ]
                    for b in budgets(list(role_results))
                ],
            ),
            "",
        ]
        parts = [r for r in role_results if r.subsets is not None]
        if parts:
            like = (sized_like or {}).get(role)
            reference = {r.query.id: r for r in results[like]} if like else {}
            lines += [
                "### The same pool, smaller",
                "",
                f"Each query was also scored on {parts[0].subsets.draws:,} random parts of "  # type: ignore[union-attr]
                "its pool"
                + (f", each with as many images as the query's pool in `{like}`" if like else "")
                + ". Scores, labels and source are those of this pool; only the number of "
                f"images changes. Cells give the relevant images among the first k: in the "
                f"whole pool, then the mean over the parts and, in brackets, the nearest "
                f"counts that were drawn around the central {level} of the parts. Queries "
                "with counts only in this pool are left out. The share of relevant images "
                "and the lift of each part were not computed.",
                "",
                md_table(
                    ["query", "images per part"] + [f"first {k}: whole pool, parts" for k in ks],
                    [
                        [
                            f"`{r.query.id}`",
                            r.subsets.size,
                            *[
                                f"{at.hits:g}, {mean:.1f} ({low:g} to {high:g})"
                                for at, mean, (low, high) in zip(
                                    r.scores.at, r.subsets.mean, r.subsets.central, strict=True
                                )
                            ],
                        ]
                        for r in parts
                        if r.subsets is not None
                    ],
                ),
                "",
            ]
            more = [
                sum(r.scores.at[i].hits > r.subsets.mean[i] for r in parts if r.subsets is not None)
                for i in range(len(ks))
            ]
            lines += [
                "Queries with more relevant images among the first k of the whole pool than "
                "in the mean of its parts: "
                + ", ".join(
                    f"{count} of {len(parts)} at k = {k}" for k, count in zip(ks, more, strict=True)
                )
                + ".",
                "",
            ]
            if reference:
                inside = [
                    sum(
                        r.subsets.central[i][0]
                        <= reference[r.query.id].scores.at[i].hits
                        <= r.subsets.central[i][1]
                        for r in parts
                        if r.subsets is not None
                    )
                    for i in range(len(ks))
                ]
                lines += [
                    f"Queries whose count in `{like}` lies within that range of the parts: "
                    + ", ".join(
                        f"{count} of {len(parts)} at k = {k}"
                        for k, count in zip(ks, inside, strict=True)
                    )
                    + f". `{like}` holds other images, so this compares two pools of one "
                    "size, not a pool with itself.",
                    "",
                ]
    lines += [
        "## What these numbers are and are not",
        "",
        "- The first k results are a different fraction of pools of different size. What "
        "that did to the number of relevant images among them here is shown by the random "
        "parts of the larger pool; nothing beyond those counts was measured. Two different "
        "pools also differ in their images and in their shares of relevant images, so a "
        "difference between them is not an effect of size alone.",
        "- The lift at k cannot exceed one over the share of relevant images, and falls short "
        "of it when fewer than k relevant images exist.",
        "- The ground truth is the dataset's labels. A box of a pedestrian a few pixels high "
        "makes an image relevant whether or not a person or a model can see it, and an "
        "unlabeled pedestrian makes a correct result count as wrong. Attribute labels have "
        "their own disagreements, which the zero-shot report describes.",
        f"- The ranges after precision and lift are the central {level} of the values in "
        f"{settings.resamples:,} pools resampled image by image, each ranked and scored on "
        "its own. They show how much a number hangs on which images are in the pool. They "
        "are not checked confidence intervals for a fresh pool: a resample can repeat the "
        "top results it has but cannot contain an image that would rank above them, and at "
        f"k = {settings.ks[0]} one result moves the precision by "
        f"{100 / settings.ks[0]:g} points. No range is given for the lift when a resampled "
        "pool held no relevant image. Other wordings of a query, other queries, and images "
        "from other cameras and places are not covered.",
        f"- The {len(query_set.queries)} queries were picked by hand among combinations the "
        "labels can express. Their mean is not an estimate for queries in general, so none "
        "is given.",
        "- The comparison with random draws says how many more relevant results a reviewer "
        "sees in the same number of results. It is not a statement about cost. Random "
        "draws are the only baseline here; no other way of choosing images was tried.",
        "- These are not final numbers: the single evaluation on the test role comes at the "
        "end of the stage, with this query set unchanged.",
        "",
    ]
    if notes:
        lines += ["## Notes", "", *[f"- {note}" for note in notes], ""]
    return "\n".join(lines)


def summarise(
    results: Mapping[str, Sequence[QueryResult]],
    settings: Settings,
    *,
    model_id: str,
    query_set: QuerySet,
    digest: str,
) -> dict[str, object]:
    """The numbers of the report as a record.

    Below ``Settings.min_relevant`` relevant images a query has counts only: every share and
    rate of it is ``null``.
    """
    out: dict[str, object] = {
        "encoder": model_id,
        "queries": query_set.version,
        "queries_sha256": digest,
        "settings": {
            "ks": list(settings.ks),
            "min_relevant": settings.min_relevant,
            "resamples": settings.resamples,
            "level": settings.level,
            "seed": settings.seed,
            "subset_draws": settings.subset_draws,
        },
    }
    roles: dict[str, object] = {}
    for role, role_results in results.items():
        per_query: dict[str, object] = {}
        for r in role_results:
            at = []
            for position, a in enumerate(r.scores.at):
                at.append(
                    {
                        "k": a.k,
                        "hits": a.hits,
                        "precision": a.precision if r.enough else None,
                        "ceiling": a.ceiling if r.enough else None,
                        "recall": a.recall if r.enough else None,
                        "lift": a.lift if r.enough else None,
                        "precision_interval": list(r.intervals.precision[position])
                        if r.intervals is not None
                        else None,
                        "lift_interval": list(r.intervals.lift[position])
                        if r.intervals is not None and r.intervals.lift is not None
                        else None,
                    }
                )
            per_query[r.query.id] = {
                "n": r.scores.n,
                "n_unknown": r.n_unknown,
                "n_relevant": r.scores.n_relevant,
                "prevalence": r.scores.prevalence if r.enough else None,
                "at": at,
                "subsets": {
                    "size": r.subsets.size,
                    "draws": r.subsets.draws,
                    "hits_mean": list(r.subsets.mean),
                    "hits_central": [list(c) for c in r.subsets.central],
                }
                if r.subsets is not None
                else None,
            }
        roles[role] = {
            "queries": per_query,
            "together": [
                {
                    "k": b.k,
                    "reviewed": b.reviewed,
                    "found": b.found,
                    "expected_at_random": b.expected_at_random,
                    "ratio": b.ratio,
                }
                for b in budgets(list(role_results))
            ],
        }
    out["roles"] = roles
    return out
