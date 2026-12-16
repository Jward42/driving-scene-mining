"""Reliability diagram: share of correct labels against confidence, one panel per label type."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; must be set before pyplot is imported
import matplotlib.pyplot as plt  # noqa: E402

from dsm.calib.temperature import Bin  # noqa: E402

TEXT = "#191919"
SECONDARY = "#666666"
GRID = "#e3e3e3"
#: Colour and marker per series, in a fixed order. The marker repeats what the colour says,
#: so the two series stay apart in greyscale and for colour-blind readers.
STYLES = (("#257de0", "o"), ("#f47230", "s"))


def reliability_figure(
    panels: Mapping[str, Mapping[str, Sequence[Bin]]],
    path: Path,
    *,
    title: str,
    min_count: int = 20,
) -> None:
    """Write a PNG with one column per panel and, in each, one line per series.

    ``panels`` maps a panel title to ``{series name: bins}``. Bins with at least
    ``min_count`` images are joined by a line; bins with fewer are drawn as hollow markers
    on their own, because one or two images can put such a point anywhere. Empty bins are
    not drawn. Below each diagram the number of images per bin is shown on a logarithmic
    axis.
    """
    if not panels or any(not 1 <= len(series) <= len(STYLES) for series in panels.values()):
        raise ValueError(f"need at least one panel with one to {len(STYLES)} series each")
    fig, axes = plt.subplots(
        2,
        len(panels),
        figsize=(3.7 * len(panels), 5.2),
        sharex=True,
        squeeze=False,
        layout="constrained",
        gridspec_kw={"height_ratios": [3, 1]},
    )
    for column, (panel, series) in enumerate(panels.items()):
        top, bottom = axes[0, column], axes[1, column]
        top.plot([0, 1], [0, 1], color=SECONDARY, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        width = 0.8 / (len(next(iter(series.values()))) * len(series))
        for index, ((name, bins), (colour, marker)) in enumerate(
            zip(series.items(), STYLES, strict=False)
        ):
            filled = [b for b in bins if b.count]
            solid = [b for b in filled if b.count >= min_count]
            thin = [b for b in filled if b.count < min_count]
            top.plot(
                [b.mean_confidence for b in solid],
                [b.accuracy for b in solid],
                color=colour,
                marker=marker,
                markersize=5,
                markeredgecolor="white",
                markeredgewidth=0.8,
                linewidth=2,
                label=name,
                zorder=3 + index,
            )
            if thin:
                # An empty artist that is not clipped would count as sitting in the corner
                # of the figure and break the layout.
                top.plot(
                    [b.mean_confidence for b in thin],
                    [b.accuracy for b in thin],
                    color=colour,
                    marker=marker,
                    markersize=5,
                    markerfacecolor="white",
                    markeredgewidth=1.2,
                    linestyle="none",
                    clip_on=False,
                    zorder=2,
                )
            offset = (index - (len(series) - 1) / 2) * width
            bottom.bar(
                [(b.low + b.high) / 2 + offset for b in filled],
                [b.count for b in filled],
                width=width,
                color=colour,
                linewidth=0,
            )
        top.set_title(panel, fontsize=11, color=TEXT, loc="left")
        top.set_xlim(0, 1)
        top.set_ylim(0, 1)
        bottom.set_yscale("log")
        bottom.set_ylim(bottom=0.5)
        bottom.set_xlabel("confidence", color=TEXT)
        if column == 0:
            top.set_ylabel("share of labels correct", color=TEXT)
            bottom.set_ylabel("images per bin", color=TEXT)
            top.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=TEXT)
        for ax in (top, bottom):
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(colors=SECONDARY, labelsize=8, length=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
    fig.suptitle(title, fontsize=12, color=TEXT, x=0.01, ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    # The metadata is fixed so that the same data gives the same bytes on the same versions.
    fig.savefig(path, dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(fig)
