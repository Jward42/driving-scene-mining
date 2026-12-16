"""Accuracy of the accepted labels against coverage, one panel per label type."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; must be set before pyplot is imported
import matplotlib.pyplot as plt  # noqa: E402

from dsm.triage.policy import Curve  # noqa: E402

TEXT = "#191919"
SECONDARY = "#666666"
GRID = "#e3e3e3"
#: Colour per line, in a fixed order; the operating points use a third colour and a marker.
LINES = ("#257de0", "#f47230")
POINTS = "#00b894"


@dataclass(frozen=True)
class Panel:
    curves: Mapping[str, Curve]  # line name -> one-threshold sweep
    points: Sequence[tuple[float, float]]  # (coverage, accuracy) of the marked rule
    points_name: str


def triage_figure(
    panels: Mapping[str, Panel],
    path: Path,
    *,
    title: str,
    targets: Sequence[float],
    min_accepted: int = 50,
) -> None:
    """Write a PNG with one column per panel.

    Each curve is drawn from the threshold at which ``min_accepted`` labels are accepted:
    the accuracy of a handful of labels jumps with every single one.
    """
    if not panels or any(not 1 <= len(p.curves) <= len(LINES) for p in panels.values()):
        raise ValueError(f"need at least one panel with one to {len(LINES)} curves each")
    fig, axes = plt.subplots(
        1, len(panels), figsize=(3.7 * len(panels), 3.9), squeeze=False, layout="constrained"
    )
    for column, (name, panel) in enumerate(panels.items()):
        ax = axes[0, column]
        lowest = min(targets)
        for target in targets:
            ax.axhline(target, color=SECONDARY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        for (label, curve), colour in zip(panel.curves.items(), LINES, strict=False):
            shown = curve.accepted >= min_accepted
            total = curve.accepted[-1] if len(curve.accepted) else 1
            accuracy = curve.correct[shown] / curve.accepted[shown]
            ax.plot(
                curve.accepted[shown] / total,
                accuracy,
                color=colour,
                linewidth=2,
                label=label,
                zorder=2,
            )
            if len(accuracy):
                lowest = min(lowest, float(accuracy.min()))
        if panel.points:
            ax.plot(
                [c for c, _ in panel.points],
                [a for _, a in panel.points],
                linestyle="none",
                marker="D",
                markersize=7,
                color=POINTS,
                markeredgecolor="white",
                markeredgewidth=1.0,
                label=panel.points_name,
                zorder=3,
            )
            lowest = min(lowest, min(a for _, a in panel.points))
        ax.set_title(name, fontsize=11, color=TEXT, loc="left")
        ax.set_xlim(0, 1)
        ax.set_ylim(max(0.0, lowest - 0.03), 1.005)
        ax.set_xlabel("coverage (share of labels accepted)", color=TEXT)
        if column == 0:
            ax.set_ylabel("accuracy of the accepted labels", color=TEXT)
            ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=TEXT)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=SECONDARY, labelsize=8, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    fig.suptitle(title, fontsize=12, color=TEXT, x=0.01, ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(fig)
