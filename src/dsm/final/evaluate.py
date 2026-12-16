"""Apply the frozen prompts, scales and thresholds to the images of one role.

Every number comes from functions the earlier steps already use; what differs is that
nothing is chosen here. A role that took part in an earlier step therefore has to give that
step's numbers again, which is how this code is checked before it is run on the test role.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from dsm.calib import temperature
from dsm.calib.evaluate import FITTED, NATIVE, RoleResult
from dsm.calib.evaluate import measure as measure_calibration
from dsm.final.frozen import Frozen
from dsm.label import evaluate as zero_shot
from dsm.label.evaluate import LabelTypeResult
from dsm.label.probe import Run
from dsm.label.zeroshot import predict, similarities
from dsm.retrieval.evaluate import QueryResult
from dsm.triage import policy
from dsm.triage.evaluate import Labels
from dsm.triage.evaluate import measure as measure_rule
from dsm.triage.policy import Outcome, Policy


@dataclass(frozen=True)
class Applied:
    """One frozen rule on the evaluated role."""

    policy: Policy
    outcome: Outcome
    by_class: tuple[Outcome, ...]  # among the labels of each predicted class


@dataclass(frozen=True)
class LabelTypeFinal:
    zero_shot: LabelTypeResult
    calibration: RoleResult  # under the encoder's scale and under the fitted one
    accept_all: Outcome
    #: Role the thresholds were chosen on -> (target, rule) -> what they accept here.
    rules: dict[str, dict[tuple[float, str], Applied]]
    #: The label given (an index into the classes) and its confidence under the fitted
    #: scale, one pair per image of the role, images with an undefined truth included.
    #: Where a truth is defined the pair is the one the rules were applied to.
    predicted: np.ndarray
    confidence: np.ndarray
    #: Images with a defined truth whose label differs between the two scorings below, and
    #: entries of their score matrices that differ at all.
    scored_differently: int
    score_entries_differing: int


@dataclass(frozen=True)
class Final:
    role: str
    labels: dict[str, LabelTypeFinal]
    retrieval: list[QueryResult]
    probes: Run | None  # None when the role is the one the probes are fitted on


def label_type(
    name: str,
    classes: Sequence[str],
    embeddings: np.ndarray,
    class_matrix: np.ndarray,
    truth: Sequence[str],
    reference_truth: Sequence[str],
    frozen: Frozen,
) -> LabelTypeFinal:
    """Everything about one label type: labels, their confidence, and what the rules accept.

    ``embeddings`` holds one row per image of the role and ``truth`` its ground truth, with
    ``undefined`` where the dataset gives none; those images get a label and a confidence
    but take part in no measure. ``reference_truth`` are training-pool labels, which only
    name the class the majority baseline predicts.

    The images are scored twice, each time as the step that is repeated scored them: all
    images at once for the zero-shot measures, and the images with a defined truth on their
    own for calibration and acceptance, whose scales and thresholds were fitted to scores
    made that way. A matrix product of some of the rows need not equal the same rows of the
    whole product to the last bit, and a threshold is an exact comparison.
    """
    all_scores = similarities(embeddings, class_matrix)
    result = zero_shot.evaluate(name, classes, all_scores, truth, reference_truth)
    keep = result.truth_index >= 0
    y = result.truth_index[keep]
    scores = similarities(embeddings[keep], class_matrix)
    predicted = predict(scores)
    scale = frozen.scales[name]

    def top_confidence(of: np.ndarray, labels: np.ndarray) -> np.ndarray:
        probs = np.exp(temperature.log_probabilities(of, scale))
        top: np.ndarray = probs[np.arange(len(labels)), labels]
        return top

    labels = Labels(
        confidence=top_confidence(scores, predicted), predicted=predicted, correct=predicted == y
    )
    # Images without a defined truth are scored with all the others; where a truth is
    # defined, label and confidence are the pair the rules were applied to.
    given = result.predicted_index.copy()
    given[keep] = predicted
    confidence = top_confidence(all_scores, result.predicted_index)
    confidence[keep] = labels.confidence
    z = policy.z_two_sided(frozen.triage.interval_level)
    rules = {
        chosen_on: {
            key: Applied(rule, *measure_rule(rule, labels, len(classes), z))
            for key, rule in chosen.policies[name].items()
        }
        for chosen_on, chosen in frozen.thresholds.items()
    }
    return LabelTypeFinal(
        zero_shot=result,
        calibration=measure_calibration(
            scores, y, classes, {NATIVE: frozen.native_scale, FITTED: scale}, frozen.calibration
        ),
        accept_all=policy.outcome(np.ones(len(y), dtype=bool), labels.correct, z),
        rules=rules,
        predicted=given,
        confidence=confidence,
        scored_differently=int((predicted != result.predicted_index[keep]).sum()),
        score_entries_differing=int((scores != all_scores[keep]).sum()),
    )


def predictions(
    ids: Sequence[str], truth: Mapping[str, Sequence[str]], labels: Mapping[str, LabelTypeFinal]
) -> pa.Table:
    """One row per image and label type: the truth, the label given and its confidence.

    What an error analysis samples from. Label and confidence belong together: where the
    two scorings of ``label_type`` disagree on an image with a defined truth, the row holds
    the label the acceptance rules saw, which is then not the one the zero-shot table
    counts. For a locked role this table is derived from its labels and is to be kept where
    those are kept.
    """
    columns: dict[str, list[object]] = {
        "image_id": [],
        "label_type": [],
        "truth": [],
        "predicted": [],
        "confidence": [],
    }
    for label_type, result in labels.items():
        classes = result.zero_shot.classes
        if (
            not len(ids)
            == len(truth[label_type])
            == len(result.confidence)
            == len(result.predicted)
        ):
            raise ValueError(f"{label_type}: one truth and one label per image")
        columns["image_id"] += list(ids)
        columns["label_type"] += [label_type] * len(ids)
        columns["truth"] += list(truth[label_type])
        columns["predicted"] += [classes[i] for i in result.predicted]
        columns["confidence"] += [float(c) for c in result.confidence]
    return pa.table(
        columns,
        schema=pa.schema(
            [
                ("image_id", pa.string()),
                ("label_type", pa.string()),
                ("truth", pa.string()),
                ("predicted", pa.string()),
                ("confidence", pa.float64()),
            ]
        ),
    )
