"""Check the final evaluation against numbers that earlier steps already recorded.

Two roles are open. Scales were fitted on one and checked on the other, and each set of
thresholds was chosen on one and checked on the other. The final evaluation of either role
has to give the earlier records' numbers again, value for value, because it applies the
same frozen choices to the same images. A difference means the final evaluation does
something else than the steps it claims to repeat, and that is found here and not on the
test role, where nothing can be compared.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from dsm.calib.evaluate import FITTED, IN_SAMPLE, NATIVE

Part = Literal["fit", "check"]

#: What the calibration record calls the role, and the fitted scale applied to it.
_CALIBRATION: dict[str, tuple[str, str]] = {
    "fit": ("fit", IN_SAMPLE),
    "check": ("held_out", FITTED),
}


@dataclass(frozen=True)
class Reference:
    """A value an earlier record holds, and where the final record must hold it too."""

    path: tuple[str | int, ...]
    value: object  # a number, a text, ``None``, or lists and mappings of them
    digits: int | None = None  # the earlier record rounded to this many decimals
    #: Keys below ``value`` that hold settings handed on, not results: they are compared
    #: like everything else and left out of the count of values that agreed.
    handed_on: frozenset[str] = frozenset()


def references(
    part: Part,
    role: str,
    label_types: Sequence[str],
    *,
    calibration: Mapping[str, Any],
    triage: Sequence[Mapping[str, Any]],
    retrieval: Mapping[str, Any],
    tuning: Mapping[str, Any] | None = None,
    probes: Mapping[str, Any] | None = None,
) -> list[Reference]:
    """Everything the earlier records say about ``role``.

    ``part`` is what the role was to the calibration: the one the scales were fitted on, or
    the one they were checked on. Every triage record names its two roles itself. ``tuning``
    (the scores of the frozen prompt set) and ``probes`` exist for one role only; pass them
    for that role. Left out is what the final evaluation reads from these same records and
    hands on unchanged (scales, thresholds, targets and rule names, retrieval settings):
    comparing a value with itself shows nothing.
    """
    calibration_role, fitted_name = _CALIBRATION[part]
    out: list[Reference] = []
    for t in label_types:
        measured = calibration[t][calibration_role]
        base: tuple[str | int, ...] = ("labels", t)
        out.append(Reference((*base, "calibration", "n"), measured["n"]))
        for name, earlier_name in ((NATIVE, NATIVE), (FITTED, fitted_name)):
            for key, value in measured[earlier_name].items():
                # The scale is what was applied, not something computed again.
                if key != "scales":
                    out.append(Reference((*base, "calibration", name, key), value))
        for index, record in enumerate(triage):
            if role == record["fit_role"]:
                outcome_name = "fit"
            elif role == record["check_role"]:
                outcome_name = "check"
            else:
                raise ValueError(f"a triage record says nothing about {role}")
            # What accepting everything gives does not depend on the thresholds: once.
            if index == 0:
                everything = record[t][f"accept_all_{outcome_name}"]
                out.append(Reference((*base, "triage", "accept_all"), everything))
            # Rules are matched by their place in the list, the order they are read in.
            for position, rule in enumerate(record[t]["rules"]):
                at = (*base, "triage", "chosen_on", record["fit_role"], position, "outcome")
                out.append(Reference(at, rule[outcome_name]))
        if tuning is not None:
            for name in ("accuracy", "macro_f1", "balanced_accuracy"):
                out.append(Reference((*base, "zero_shot", name), tuning[t][name], digits=6))
    # The k of a cut-off and the size and number of the random parts are settings.
    out.append(
        Reference(
            ("retrieval", "roles", role),
            retrieval["roles"][role],
            handed_on=frozenset({"k", "size", "draws"}),
        )
    )
    if probes is not None:
        out.append(Reference(("probes",), probes))
    return out


def _differences(
    actual: object,
    expected: object,
    digits: int | None,
    where: str,
    out: list[str],
    handed_on: frozenset[str] = frozenset(),
) -> int:
    """Append one line per differing value to ``out``; return how many values were counted."""
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping) or set(actual) != set(expected):
            out.append(f"{where}: other keys than the earlier record")
            return 1
        counted = 0
        for key, value in expected.items():
            n = _differences(actual[key], value, digits, f"{where}.{key}", out, handed_on)
            counted += 0 if key in handed_on else n
        return counted
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            out.append(f"{where}: another number of entries than the earlier record")
            return 1
        return sum(
            _differences(a, e, digits, f"{where}[{i}]", out, handed_on)
            for i, (a, e) in enumerate(zip(actual, expected, strict=True))
        )
    shown = actual
    if digits is not None and isinstance(actual, float):
        shown = round(actual, digits)
    # Same type too: 1 is not True, and a count that became a float has changed.
    if type(shown) is not type(expected) or shown != expected:
        out.append(f"{where}: {actual!r}, earlier {expected!r}")
    return 1


@dataclass(frozen=True)
class Rehearsal:
    compared: int  # single values that are results, not records and not settings handed on
    differences: tuple[str, ...]


def compare(record: Mapping[str, Any], expected: Sequence[Reference]) -> Rehearsal:
    """Compare ``record`` with every reference, exactly.

    Both sides were computed on one machine by the same functions from the same inputs, so
    they must agree to the last digit; a tolerance would hide a change of method.
    """
    # As the record reads once written: lists for tuples, plain numbers.
    written = json.loads(json.dumps(record, allow_nan=False))
    differences: list[str] = []
    compared = 0
    for reference in expected:
        actual: Any = written
        where = ".".join(str(part) for part in reference.path)
        try:
            for part in reference.path:
                actual = actual[part]
        except (KeyError, IndexError, TypeError):
            differences.append(f"{where}: missing")
            compared += 1
            continue
        compared += _differences(
            actual, reference.value, reference.digits, where, differences, reference.handed_on
        )
    return Rehearsal(compared=compared, differences=tuple(differences))
