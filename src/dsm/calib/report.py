"""Markdown report and metrics record of a calibration run."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict

from dsm.calib.evaluate import (
    CROSS_FITTED,
    FITTED,
    IN_SAMPLE,
    NATIVE,
    Calibration,
    RoleResult,
    Settings,
    Variant,
)
from dsm.reporting import md_table

NAMES = {
    NATIVE: "encoder's own scale",
    IN_SAMPLE: "fitted on these images",
    CROSS_FITTED: "cross-fitted",
    FITTED: "fitted on the other role",
}


def _pct(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{100 * value:.2f}"


def _scales(variant: Variant) -> str:
    if len(variant.scales) == 1:
        return f"{variant.scales[0]:.2f}"
    return f"{min(variant.scales):.2f} to {max(variant.scales):.2f}"


def _summary_rows(role: str, result: RoleResult) -> list[list[object]]:
    rows = []
    for key, variant in result.variants.items():
        s = variant.summary
        low, high = variant.ece_interval
        change = "n/a"
        if variant.ece_change is not None:
            point, c_low, c_high = variant.ece_change
            change = f"{100 * point:+.2f} ({100 * c_low:+.2f} to {100 * c_high:+.2f})"
        rows.append(
            [
                role,
                result.n,
                NAMES[key],
                _scales(variant),
                _pct(s.accuracy),
                _pct(s.mean_confidence),
                f"{_pct(s.ece)} ({_pct(low)} to {_pct(high)})",
                change,
                _pct(s.ece_equal_mass),
                f"{s.nll:.4f}",
                f"{s.brier:.4f}",
            ]
        )
    return rows


def _bin_rows(before: Variant, after: Variant) -> list[list[object]]:
    rows = []
    for b, a in zip(before.bins, after.bins, strict=True):
        if b.count == 0 and a.count == 0:
            continue
        rows.append(
            [
                f"{b.low:.3f} to {b.high:.3f}",
                b.count,
                _pct(b.mean_confidence),
                _pct(b.accuracy),
                a.count,
                _pct(a.mean_confidence),
                _pct(a.accuracy),
            ]
        )
    return rows


def _class_rows(before: Variant, after: Variant) -> list[list[object]]:
    rows = []
    for b, a in zip(before.by_predicted, after.by_predicted, strict=True):
        gap_before = b.mean_confidence - b.precision
        gap_after = a.mean_confidence - a.precision
        rows.append(
            [
                b.name,
                b.count,
                _pct(b.precision),
                _pct(b.mean_confidence),
                "n/a" if b.count == 0 else f"{100 * gap_before:+.2f}",
                _pct(a.mean_confidence),
                "n/a" if a.count == 0 else f"{100 * gap_after:+.2f}",
            ]
        )
    return rows


def render(
    results: Mapping[str, Calibration],
    settings: Settings,
    *,
    model_id: str,
    prompt_version: str,
    fit_role: str,
    check_role: str | None,
    figure: str | None = None,
    figure_min_count: int = 20,
    notes: Sequence[str] = (),
) -> str:
    level = f"{100 * settings.level:g}%"
    lines = [
        "# Confidence calibration of the zero-shot labels",
        "",
        f"Encoder `{model_id}`, prompt set `{prompt_version}`. A zero-shot label is the class "
        "whose prompts an image is most similar to; its confidence is the largest value of "
        "`softmax(scale * cosine similarity)` over the classes of that label type. This "
        "report asks whether that confidence can be read as a probability: of the labels "
        "given with confidence 0.9, are about nine in ten right?",
        "",
        "One scale per label type is fitted by maximum likelihood (temperature scaling) on "
        f"the `{fit_role}` role. Multiplying every score of an image by the same positive "
        "number cannot change which class scores highest, so within a role the labels and the "
        "accuracy are the same in every row of a table below; the script stops if they are "
        "not. Images "
        "whose ground truth is `undefined` are left out of fitting and scoring.",
        "",
        "## Fitted scales",
        "",
        f'The search range was {settings.low:g} to {settings.high:g}. "Relative temperature" '
        "is the encoder's scale divided by the fitted one. It gives the direction of the "
        "rescaling: above 1 the fit flattens the probabilities and lowers every confidence, "
        "below 1 it sharpens them and raises every confidence.",
        "",
    ]
    scale_rows = []
    for label_type, result in results.items():
        folds = result.fit.variants[CROSS_FITTED].scales
        scale_rows.append(
            [
                label_type,
                result.fit.n,
                f"{settings.native_scale:g}",
                f"{result.scale:.2f}",
                f"{settings.native_scale / result.scale:.3f}",
                f"{min(folds):.2f} to {max(folds):.2f}",
            ]
        )
    lines += [
        md_table(
            [
                "label type",
                f"{fit_role} images",
                "encoder's scale",
                "fitted scale",
                "relative temperature",
                f"scales of the {settings.folds} folds",
            ],
            scale_rows,
        ),
        "",
        "## Before and after",
        "",
        f"ECE is the expected calibration error with {settings.bins} equal-width confidence "
        "bins: per bin, the absolute difference between mean confidence and the share of "
        "correct labels, averaged with the bins weighted by their number of images. It is "
        f"given in percentage points with a {level} percentile interval from "
        f"{settings.resamples:,} resamples of the scored images (scale held fixed). "
        '"Change" is the ECE of a row minus that of the encoder\'s own scale on the same '
        'images, with an interval from the same resamples. "Equal-mass ECE" uses bins with '
        "equally many images. NLL is the mean negative log-likelihood in nats, Brier the mean "
        "squared distance between the probabilities and the truth; lower is better for both.",
        "",
        "- *encoder's own scale*: what the confidences are without any fitting.",
        "- *fitted on these images*: the scale fitted on all images of the role and scored on "
        "the same images. It has the lowest NLL one scale can reach there; the fit does not "
        "minimise ECE or Brier, and the row is not an estimate for other images.",
        f"- *cross-fitted*: the role is cut into {settings.folds} folds with every class "
        "spread evenly; each fold is scored with a scale fitted on the other folds.",
    ]
    if check_role is not None:
        lines.append(
            f"- *fitted on the other role*: the scale fitted on `{fit_role}` applied to the "
            f"`{check_role}` role. Encoder and prompts were ranked by their `{fit_role}` "
            f"scores and the scale was fitted on `{fit_role}`; the `{check_role}` labels were "
            "read by those earlier steps only to name the majority class of a baseline. "
            "(The linear probes were trained on them, but the probes play no part here.)"
        )
    lines.append("")
    headers = [
        "role",
        "images",
        "scale",
        "value",
        "accuracy %",
        "mean confidence %",
        f"ECE ({level} interval)",
        "change",
        "equal-mass ECE",
        "NLL",
        "Brier",
    ]
    for label_type, result in results.items():
        rows = _summary_rows(fit_role, result.fit)
        if result.held_out is not None and check_role is not None:
            rows += _summary_rows(check_role, result.held_out)
        lines += [f"### {label_type}", "", md_table(headers, rows), ""]
    if figure is not None:
        lines += [
            f"![Share of correct labels against mean confidence per bin, {fit_role} role]"
            f"({figure})",
            "",
            f"Each point is one confidence bin of the `{fit_role}` role; on the diagonal, "
            "confidence and accuracy agree. Bins with fewer than "
            f"{figure_min_count} images are drawn as hollow markers and not joined to the "
            "line, because a handful of images can put such a point anywhere. The lower "
            "panels show how many images each bin holds, on a logarithmic axis.",
            "",
        ]
    lines += [
        "## Reliability by confidence bin",
        "",
        f"The `{fit_role}` role, with the encoder's own scale and cross-fitted. Empty bins are "
        "left out. Confidence and share correct in percent.",
        "",
    ]
    for label_type, result in results.items():
        variants = result.fit.variants
        lines += [
            f"### {label_type}",
            "",
            md_table(
                [
                    "confidence bin",
                    "images (encoder's scale)",
                    "mean confidence",
                    "share correct",
                    "images (cross-fitted)",
                    "mean confidence",
                    "share correct",
                ],
                _bin_rows(variants[NATIVE], variants[CROSS_FITTED]),
            ),
            "",
        ]
    by_class_role = check_role if check_role is not None else fit_role
    lines += [
        "## By predicted class",
        "",
        "One scale moves all confidences of a label type together. It cannot make the model "
        "less sure of one class and more sure of another: where one class is too confident "
        "and another not confident enough, the two need opposite adjustments and no single "
        "scale closes both gaps. The table groups the "
        f'images of the `{by_class_role}` role by the label they were given. "Gap" is mean '
        "confidence minus the share of those labels that are correct, in percentage points: "
        "positive means too sure.",
        "",
    ]
    for label_type, result in results.items():
        if result.held_out is not None:
            before, after = result.held_out.variants[NATIVE], result.held_out.variants[FITTED]
        else:
            before, after = result.fit.variants[NATIVE], result.fit.variants[CROSS_FITTED]
        lines += [
            f"### {label_type}",
            "",
            md_table(
                [
                    "predicted class",
                    "images given this label",
                    "share correct %",
                    "mean confidence % (encoder's scale)",
                    "gap",
                    "mean confidence % (fitted scale)",
                    "gap",
                ],
                _class_rows(before, after),
            ),
            "",
        ]
    lines += [
        "## What these numbers are and are not",
        "",
        "- The test role took no part. One final evaluation of the models on its labels is "
        "planned, after every setting of the later steps is fixed; the scales in the first "
        "table are the ones used then.",
        f"- The prompts were tuned on the `{fit_role}` role, so its accuracy is a tuned "
        "number, and the scales were fitted there too. "
        + (
            f"The `{check_role}` rows show the fitted scale on images whose labels neither "
            "choice was scored on; they come from the same dataset and the same kind of "
            "camera and say nothing about data from elsewhere."
            if check_role is not None
            else "The cross-fitted rows hold the scale out, not the prompts."
        ),
        "- ECE looks at the top label only and depends on the binning. It is an average of "
        "absolute gaps, so sampling noise alone can make it positive: a perfectly calibrated "
        "model need not score zero on a finite sample, and with fewer images noise alone can "
        "produce a larger value. Resampling adds noise of the same kind once "
        "more, which is why an interval can sit mostly above its own point value. The "
        "interval says how far the number moves with the choice of images. It is not a test "
        "of perfect calibration, and it does not cover the uncertainty of the fitted scale. "
        "The scales of the folds are a sensitivity check on that, not an interval: the fits "
        "behind them share most of their images.",
        "- A small ECE over all images does not make every group calibrated. The tables by "
        "predicted class show the groups one scale leaves over- or under-confident.",
        "- Images with `undefined` ground truth still get a label and a confidence when the "
        "labels are used; nothing here says how good those are.",
        "- Calibration says how far a confidence can be trusted, not how good the labels are. "
        "Accuracy is unchanged by construction.",
        *(f"- {note}" for note in notes),
        "",
    ]
    return "\n".join(lines)


def variant_record(variant: Variant) -> dict[str, object]:
    return {
        "scales": list(variant.scales),
        **asdict(variant.summary),
        "ece_interval": list(variant.ece_interval),
        "ece_change": None if variant.ece_change is None else list(variant.ece_change),
    }


def summarise(
    results: Mapping[str, Calibration], settings: Settings, *, model_id: str, prompt_version: str
) -> dict[str, object]:
    """The record later steps read the fitted scales from.

    It names the encoder and the prompt set the scales belong to, so that a later step can
    refuse scales fitted for other scores.
    """
    out: dict[str, object] = {
        "encoder": model_id,
        "prompts": prompt_version,
        "settings": asdict(settings),
    }
    for label_type, result in results.items():
        record: dict[str, object] = {
            "scale": result.scale,
            "fit": {
                "n": result.fit.n,
                **{k: variant_record(v) for k, v in result.fit.variants.items()},
            },
        }
        if result.held_out is not None:
            record["held_out"] = {
                "n": result.held_out.n,
                **{k: variant_record(v) for k, v in result.held_out.variants.items()},
            }
        out[label_type] = record
    return out
