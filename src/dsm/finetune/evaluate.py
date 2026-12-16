"""Score a model's image embeddings with the zero-shot classifier, and compare two arms.

The scoring is the pipeline's own (:func:`dsm.label.evaluate.evaluate` on cosine
similarities with the class vectors of the frozen prompt set), so a fine-tuned model and
the frozen pipeline are measured by the same code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from dsm.embed.encoder import ImageEncoder
from dsm.embed.extract import ImageFiles
from dsm.eval import metrics
from dsm.finetune.config import ARMS
from dsm.label import evaluate as zero_shot
from dsm.label.zeroshot import similarities
from dsm.reporting import md_table

ClassMatrices = Mapping[str, tuple[Sequence[str], np.ndarray]]


def embed(
    encoder: ImageEncoder, paths: Sequence[Path], *, batch_size: int, workers: int
) -> np.ndarray:
    """One unit row per file, in the order of ``paths``, preprocessed as the pipeline does."""
    loader = DataLoader(
        ImageFiles(paths, encoder.preprocess),
        batch_size=batch_size,
        num_workers=workers,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )
    rows = [encoder.encode_images(batch) for batch in loader]
    out = np.concatenate(rows) if rows else np.empty((0, encoder.dim), dtype=np.float32)
    if out.shape != (len(paths), encoder.dim) or not np.isfinite(out).all():
        raise ValueError(f"embeddings of shape {out.shape} for {len(paths)} files, or not finite")
    return out


def score(
    embeddings: np.ndarray,
    truth: Mapping[str, Sequence[str]],
    matrices: ClassMatrices,
    reference_truth: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """label type -> accuracy, macro F1 and per-class F1 with the number of true images."""
    out: dict[str, Any] = {}
    for label_type, (classes, matrix) in matrices.items():
        result = zero_shot.evaluate(
            label_type,
            classes,
            similarities(embeddings, matrix),
            truth[label_type],
            reference_truth[label_type],
        )
        per_class = metrics.class_scores(result.confusion)
        out[label_type] = {
            "n_scored": result.n_scored,
            "accuracy": result.accuracy,
            "macro_f1": result.macro_f1,
            "classes": {
                name: {"f1": float(per_class.f1[i]), "support": int(per_class.support[i])}
                for i, name in enumerate(classes)
            },
        }
    return out


def _spread(values: Sequence[float]) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values))}


def _at(node: Any, path: Sequence[str]) -> float:
    for key in path:
        node = node[key]
    return float(node)


def compare(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per label type: each arm's macro F1 and per-class F1 over its seeds, and the difference.

    ``runs`` are ``{"arm", "seed", "scores"}`` with ``scores`` from :func:`score`. Both
    arms must have been run with the same seeds. The difference is the mean of the second
    arm minus the mean of the first, with the per-seed differences next to it: with three
    seeds there is no interval worth the name, so the three numbers are shown instead.
    """
    by_arm = {
        arm: sorted((r for r in runs if r["arm"] == arm), key=lambda r: r["seed"]) for arm in ARMS
    }
    seeds = [[r["seed"] for r in by_arm[arm]] for arm in ARMS]
    if len(runs) != sum(map(len, seeds)) or seeds[0] != seeds[1] or not seeds[0]:
        raise ValueError(
            f"both arms need the same seeds, got {dict(zip(ARMS, seeds, strict=True))}"
        )
    if len(set(seeds[0])) != len(seeds[0]):
        raise ValueError("a seed appears twice in one arm")
    out: dict[str, Any] = {"seeds": seeds[0], "label_types": {}}
    for label_type in runs[0]["scores"]:

        def values(arm: str, *path: str, of: str = label_type) -> list[float]:
            return [_at(r["scores"][of], path) for r in by_arm[arm]]

        first, second = values(ARMS[0], "macro_f1"), values(ARMS[1], "macro_f1")
        classes = runs[0]["scores"][label_type]["classes"]
        out["label_types"][label_type] = {
            "macro_f1": {ARMS[0]: _spread(first), ARMS[1]: _spread(second)},
            "accuracy": {arm: _spread(values(arm, "accuracy")) for arm in ARMS},
            "difference": float(np.mean(second) - np.mean(first)),
            "difference_per_seed": [b - a for a, b in zip(first, second, strict=True)],
            "classes": {
                name: {
                    "support": classes[name]["support"],
                    **{arm: _spread(values(arm, "classes", name, "f1")) for arm in ARMS},
                }
                for name in classes
            },
        }
    return out


def _pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def _pp(value: float) -> str:
    return f"{100 * value:+.2f} pp"


def _cell(spread: Mapping[str, float]) -> str:
    return f"{_pct(spread['mean'])} ({_pct(spread['min'])} to {_pct(spread['max'])})"


def render_comparison(
    comparison: Mapping[str, Any], baselines: Mapping[str, Mapping[str, float]]
) -> str:
    """Two tables: macro F1 per label type next to the baselines, and F1 per class.

    ``baselines`` maps a row name (zero-shot, linear probe) to macro F1 per label type.
    """
    types = list(comparison["label_types"])
    rows: list[list[object]] = [
        [name, *(_pct(values[t]) for t in types)] for name, values in baselines.items()
    ]
    for arm in ARMS:
        rows.append(
            [f"LoRA, {arm}", *(_cell(comparison["label_types"][t]["macro_f1"][arm]) for t in types)]
        )
    rows.append(
        [
            f"{ARMS[1]} minus {ARMS[0]}",
            *(
                f"{_pp(comparison['label_types'][t]['difference'])} (per seed: "
                + ", ".join(_pp(d) for d in comparison["label_types"][t]["difference_per_seed"])
                + ")"
                for t in types
            ),
        ]
    )
    parts = [md_table(["macro F1", *types], rows), ""]
    for label_type in types:
        classes = comparison["label_types"][label_type]["classes"]
        parts += [
            f"### {label_type}: F1 per class",
            "",
            md_table(
                ["class", "true images", *(f"LoRA, {arm}" for arm in ARMS)],
                [
                    [name, entry["support"], *(_cell(entry[arm]) for arm in ARMS)]
                    for name, entry in classes.items()
                ],
            ),
            "",
        ]
    return "\n".join(parts)


def _share(entry: Mapping[str, int]) -> float:
    return entry["synthetic_draws"] / entry["draws"]


def render_report(record: Mapping[str, Any]) -> str:
    """The report of one evaluation of all trained models on one role."""
    role, comparison = record["role"], record["comparison"]
    seeds = comparison["seeds"]
    lines = [
        f"# LoRA fine-tuning on the {role} role: real images against real plus synthetic",
        "",
        f"{record['images']:,} images of the `{role}` role, all real. Encoder "
        f"`{record['encoder']}` with low-rank adapters on its image tower; the classifier is "
        f"the class vectors of prompt set `{record['prompts']}`, whose text tower was not "
        f"trained. Settings: `{record['config']}`, fixed before the first run.",
        "",
        f"Two arms, {len(seeds)} seeds each (seeds {', '.join(map(str, seeds))}). Both arms "
        "draw every class equally often and train for the same number of steps; in the "
        f"arm `{ARMS[1]}` part of the draws of a class go to synthetic frames of that class.",
        "",
    ]
    if role == "test":
        lines += [
            "The test labels were read once for this report, for all models together, after "
            "the same script had been run on the dev role. No setting was changed afterwards.",
            "",
        ]
    else:
        ruler = record["ruler"]
        here = ", ".join(f"{t} {_pct(v)}" for t, v in ruler["macro_f1_here"].items())
        lines += [
            "This run exists to check the script before it is used on the test role. No "
            "setting was chosen from it. With the untouched encoder the script gives macro "
            f"F1 {here}; the committed evaluation of the frozen pipeline gives the same "
            f"values to within {100 * ruler['tolerance']:.1f} pp.",
            "",
        ]
    lines += [
        "## Macro F1",
        "",
        "LoRA rows: mean over the seeds (lowest to highest seed). The baseline rows are the "
        f"values of `reports/final_{role}.md`, scored by the same code on the same images.",
        "",
        render_comparison(comparison, record["baselines"]),
        "## What each model was trained on",
        "",
        md_table(
            ["model", "real images", "synthetic frames", "draws", "synthetic draws", "steps"],
            [
                [
                    name,
                    entry["real_images"],
                    entry["synthetic_images"],
                    entry["draws"],
                    f"{entry['synthetic_draws']:,} ({_pct(_share(entry))})",
                    entry["steps"],
                ]
                for name, entry in record["training"].items()
            ],
        ),
        "",
        "## Reading these numbers",
        "",
        f"- {len(seeds)} seeds per arm are few. A difference between the arms that is smaller "
        "than the spread between the seeds of one arm is not evidence of an effect.",
        "- A rare class has few true images here (column *true images*), so its F1 moves in "
        "large steps and pulls the macro F1 with it.",
        "- The linear probe keeps the embeddings and fits a new classifier on all labels of "
        "the training pool. LoRA changes the embeddings and keeps the zero-shot classifier. "
        "They answer different questions and are listed for scale only.",
        "- One dataset. Nothing here says how the models behave on other cameras or regions.",
        "",
    ]
    return "\n".join(lines)
