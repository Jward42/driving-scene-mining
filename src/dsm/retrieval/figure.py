"""Share of relevant images in the whole pool against the share among the first results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; must be set before pyplot is imported
import matplotlib.pyplot as plt  # noqa: E402

from dsm.retrieval.evaluate import QueryResult  # noqa: E402

TEXT = "#191919"
SECONDARY = "#666666"
GRID = "#e3e3e3"
FOUND = "#257de0"
INTERVAL = "#a8cbf3"  # the same blue, lighter
#: Left end of the logarithmic axis, in percent. A precision of zero is drawn here.
FLOOR = 0.01


def retrieval_figure(
    panels: Mapping[str, Sequence[QueryResult]], path: Path, *, title: str, k: int
) -> None:
    """Write a PNG with one column per pool and one row per query.

    Each row joins the share of relevant images in the pool (hollow) to the precision of the
    first ``k`` results (filled), on a logarithmic axis, with the central range of the
    precision over resampled pools. A row whose pool holds too few relevant images for
    rates carries its counts as text and no mark.
    """
    if not panels or any(not results for results in panels.values()):
        raise ValueError("need at least one panel with at least one query")
    order = [r.query.id for r in next(iter(panels.values()))]
    if any([r.query.id for r in results] != order for results in panels.values()):
        raise ValueError("every panel must show the same queries in the same order")
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(4.6 * len(panels), 0.42 * len(order) + 1.5),
        squeeze=False,
        sharey=True,
        layout="constrained",
    )
    rows = range(len(order) - 1, -1, -1)  # first query on top
    for column, (name, results) in enumerate(panels.items()):
        ax = axes[0, column]
        for y, result in zip(rows, results, strict=True):
            at = next((a for a in result.scores.at if a.k == k), None)
            if at is None:
                raise ValueError(f"no result at k = {k}")
            if not result.enough:
                ax.annotate(
                    f"{at.hits:g} of {k} ({result.scores.n_relevant} relevant in the pool)",
                    (FLOOR, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=SECONDARY,
                )  # fmt: skip
                continue
            share = 100 * result.scores.prevalence
            precision = 100 * at.precision
            shown = max(precision, FLOOR)
            label_at = shown
            ax.plot([max(share, FLOOR), shown], [y, y], color=GRID, linewidth=2, zorder=1)
            if result.intervals is not None:
                low, high = result.intervals.precision[result.scores.at.index(at)]
                ax.plot(
                    [max(100 * low, FLOOR), max(100 * high, FLOOR)],
                    [y, y],
                    color=INTERVAL,
                    linewidth=5,
                    solid_capstyle="butt",
                    zorder=2,
                )
                label_at = max(shown, 100 * high)
            ax.plot(
                [share], [y], marker="o", markersize=7, markerfacecolor="white",
                markeredgecolor=SECONDARY, markeredgewidth=1.5, linestyle="none", zorder=3,
            )  # fmt: skip
            ax.plot(
                [shown], [y], marker="o", markersize=8, color=FOUND,
                markeredgecolor="white", markeredgewidth=1.0, linestyle="none", zorder=4,
            )  # fmt: skip
            label = f"{at.hits:g} of {k}"
            if at.lift is not None:
                label += f", {at.lift:.0f}x"
            ax.annotate(
                label, (label_at, y), xytext=(7, 0), textcoords="offset points",
                va="center", fontsize=8, color=TEXT,
            )  # fmt: skip
        ax.set_xscale("log")
        ax.set_xlim(FLOOR * 0.8, 900)
        ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
        ax.minorticks_off()
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_yticks(list(rows), order)
        ax.set_title(name, fontsize=11, color=TEXT, loc="left")
        ax.set_xlabel("share of relevant images, % (log scale)", color=TEXT)
        ax.grid(True, axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=SECONDARY, labelsize=8, length=0)
        ax.tick_params(axis="y", labelsize=9, labelcolor=TEXT)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        if column == 0:
            ax.plot(
                [], [], marker="o", markersize=7, markerfacecolor="white",
                markeredgecolor=SECONDARY, markeredgewidth=1.5, linestyle="none",
                label="in the whole pool",
            )  # fmt: skip
            ax.plot(
                [], [], marker="o", markersize=8, color=FOUND, markeredgecolor="white",
                linestyle="none", label=f"among the first {k} results",
            )  # fmt: skip
            ax.legend(
                frameon=False, fontsize=8, loc="lower left", labelcolor=TEXT,
                bbox_to_anchor=(0.0, 1.08), ncols=2, borderaxespad=0.0,
            )  # fmt: skip
    fig.suptitle(title, fontsize=12, color=TEXT, x=0.01, ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(fig)
