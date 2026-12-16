"""The settings of the scene-label table (configs/catalog.yaml), checked when read.

The script that labels images fails here, before doing any work, on a setting the rest of
the pipeline is not written for.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from dsm.data import splits
from dsm.label.prompts import LABEL_TYPES

#: What the label table of a BDD100K role names as its source.
BDD_SOURCE = "bdd100k/{role}"


@dataclass(frozen=True)
class Acceptance:
    """Which of the measured acceptance rules fills ``auto_accepted``."""

    chosen_on: str  # the open role whose labels the thresholds were chosen on
    target: float
    rule: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class Settings:
    acceptance: Acceptance
    overrides: dict[str, Acceptance]

    def for_label(self, name: str) -> Acceptance:
        return self.overrides.get(name, self.acceptance)


def _rule(raw: dict[str, Any], path: Path) -> Acceptance:
    """Read and check the settings.

    The thresholds have to come from an open role: nothing is chosen on the test role.
    """
    try:
        acceptance = Acceptance(
            chosen_on=str(raw["chosen_on"]),
            target=float(raw["target"]),
            rule=str(raw["rule"]),
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path}: missing setting {error}") from error
    if set(raw) != {"chosen_on", "target", "rule"}:
        raise ValueError(f"{path}: holds settings that nothing reads")
    if acceptance.chosen_on not in splits.OPEN_ROLES:
        raise ValueError(
            f"{path}: thresholds are chosen on one of {splits.OPEN_ROLES}, "
            f"not on {acceptance.chosen_on!r}"
        )
    return acceptance


def load(path: Path) -> Settings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "acceptance" not in raw:
        raise ValueError(f"{path}: missing setting acceptance")
    overrides = raw.get("overrides", {})
    if (
        set(raw) - {"acceptance", "overrides"}
        or not isinstance(overrides, dict)
        or set(overrides) - set(LABEL_TYPES)
    ):
        raise ValueError(f"{path}: holds settings that nothing reads")
    return Settings(
        _rule(raw["acceptance"], path),
        {name: _rule(value, path) for name, value in overrides.items()},
    )
