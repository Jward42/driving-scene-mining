"""What the final evaluation takes as given: the scales and thresholds of earlier steps.

Nothing here is fitted. The records written by the calibration and the triage are read back
and checked against each other, so that a threshold is never applied to confidences it was
not chosen for: a threshold is a value of the confidence under one scale, for the scores of
one encoder and one prompt set.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dsm.calib.evaluate import Settings as CalibrationSettings
from dsm.triage.evaluate import RULES
from dsm.triage.evaluate import Settings as TriageSettings
from dsm.triage.policy import Policy


@dataclass(frozen=True)
class ThresholdSet:
    """The thresholds of one triage record."""

    fit_role: str  # the role whose labels chose them
    check_role: str  # the role they were then applied to
    policies: dict[str, dict[tuple[float, str], Policy]]  # label type -> (target, rule)


@dataclass(frozen=True)
class Frozen:
    native_scale: float  # the scale the encoder was trained with
    scales: dict[str, float]  # label type -> fitted scale
    calibration: CalibrationSettings  # bins and resampling of the calibration measures
    triage: TriageSettings
    thresholds: dict[str, ThresholdSet]  # by the role they were chosen on


def _fitted_for(record: Mapping[str, Any], name: str, model_id: str, prompts: str) -> None:
    fitted_for = (record.get("encoder"), record.get("prompts"))
    if fitted_for != (model_id, prompts):
        raise ValueError(
            f"the {name} record was made for {fitted_for}, not for {(model_id, prompts)}"
        )


def _policies(
    rules: Sequence[Mapping[str, Any]], classes: Sequence[str], targets: Sequence[float]
) -> dict[tuple[float, str], Policy]:
    out: dict[tuple[float, str], Policy] = {}
    for rule in rules:
        key = (float(rule["target"]), str(rule["rule"]))
        if key[1] not in RULES:
            raise ValueError(f"unknown rule {key[1]!r}")
        if key in out:
            raise ValueError(f"rule {key} is recorded twice")
        thresholds = rule["thresholds"]
        if set(thresholds) != set(classes) or len(thresholds) != len(classes):
            raise ValueError(f"rule {key} holds thresholds for other classes than {list(classes)}")
        per_class, guarded = RULES[key[1]]
        # ``null`` is "accept no label of this class".
        values = tuple(
            math.inf if thresholds[name] is None else float(thresholds[name]) for name in classes
        )
        if not per_class and len(set(values)) != 1:
            raise ValueError(f"rule {key} has one threshold, but the record holds several")
        out[key] = Policy(target=key[0], per_class=per_class, guarded=guarded, thresholds=values)
    expected = {(float(target), name) for target in targets for name in RULES}
    if set(out) != expected:
        raise ValueError("the triage record does not hold every rule at every target once")
    return out


def load(
    calibration: Mapping[str, Any],
    triage: Sequence[Mapping[str, Any]],
    classes: Mapping[str, Sequence[str]],
    *,
    model_id: str,
    prompts: str,
) -> Frozen:
    """Scales and thresholds from the records, for the label types of ``classes``.

    ``triage`` holds one record per set of thresholds; a set goes by the role it was chosen
    on. Refuses records made for another encoder or prompt set, thresholds chosen under
    other scales than the calibration record holds, two sets chosen on the same role, and
    sets with different targets or levels, which one table could not show side by side.
    """
    _fitted_for(calibration, "calibration", model_id, prompts)
    scales = {t: float(calibration[t]["scale"]) for t in classes}
    settings = CalibrationSettings(**calibration["settings"])
    if not triage:
        raise ValueError("no triage record")
    thresholds: dict[str, ThresholdSet] = {}
    triage_settings = None
    for record in triage:
        _fitted_for(record, "triage", model_id, prompts)
        chosen_under = {t: float(record["scales"][t]) for t in classes}
        if chosen_under != scales or float(record["native_scale"]) != settings.native_scale:
            raise ValueError(
                "the thresholds of the triage record were chosen under other scales than the "
                "calibration record holds"
            )
        own = TriageSettings(
            targets=tuple(float(t) for t in record["settings"]["targets"]),
            guard_level=float(record["settings"]["guard_level"]),
            interval_level=float(record["settings"]["interval_level"]),
        )
        if triage_settings is not None and own != triage_settings:
            raise ValueError("the triage records were made with different targets or levels")
        triage_settings = own
        fit_role, check_role = str(record["fit_role"]), str(record["check_role"])
        if fit_role in thresholds:
            raise ValueError(f"two triage records hold thresholds chosen on {fit_role}")
        thresholds[fit_role] = ThresholdSet(
            fit_role=fit_role,
            check_role=check_role,
            policies={t: _policies(record[t]["rules"], classes[t], own.targets) for t in classes},
        )
    assert triage_settings is not None
    return Frozen(
        native_scale=settings.native_scale,
        scales=scales,
        calibration=settings,
        triage=triage_settings,
        thresholds=thresholds,
    )


def file_digests(paths: Iterable[Path]) -> dict[str, str]:
    """SHA-256 of every file, keyed by its path as given."""
    return {path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def code_digest(roots: Iterable[Path], relative_to: Path) -> str:
    """One digest of every Python file under ``roots`` (files or directories).

    Two runs with the same digest ran the same code of this repository; the libraries are
    pinned separately, by the lock file.
    """
    files: set[Path] = set()
    for root in roots:
        files.update(root.rglob("*.py") if root.is_dir() else [root])
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(relative_to).as_posix()):
        digest.update(path.relative_to(relative_to).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
