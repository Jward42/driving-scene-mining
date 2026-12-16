"""The fixed settings of a fine-tuning run (configs/lora.<version>.yaml)."""

from __future__ import annotations

import math
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

#: The two things compared. They differ in the images a class is drawn from, nothing else.
ARMS: tuple[str, ...] = ("real", "real+synth")


class Config(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(pattern=r"^[a-z0-9]+$")
    prompts: str
    synth: Path
    rank: int = Field(gt=0)
    alpha: float = Field(gt=0)
    gamma: float = Field(ge=0)
    logit_scale: float = Field(gt=0)
    steps: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    warmup_steps: int = Field(ge=0)
    class_power: float = Field(ge=0, le=1)
    synthetic_cap: float = Field(ge=0, lt=1)
    flip: bool
    crop_min_area: float = Field(gt=0, le=1)
    seeds: list[int] = Field(min_length=1)
    validation_images: int = Field(gt=0)
    validation_every: int = Field(gt=0)

    def learning_rate_at(self, step: int) -> float:
        """Linear warm-up, then half a cosine down to zero at the last step."""
        if not 0 <= step < self.steps:
            raise ValueError(f"step {step} is outside the run of {self.steps} steps")
        if step < self.warmup_steps:
            return self.learning_rate * (step + 1) / self.warmup_steps
        progress = (step - self.warmup_steps) / max(1, self.steps - self.warmup_steps)
        return self.learning_rate * 0.5 * (1 + math.cos(math.pi * progress))


def load(path: Path) -> Config:
    config = Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if len(set(config.seeds)) != len(config.seeds):
        raise ValueError("duplicate seeds")
    if config.warmup_steps >= config.steps:
        raise ValueError("the warm-up must end before the run does")
    if config.version not in path.stem.split("."):
        raise ValueError(f"{path} declares version {config.version!r}, not found in its name")
    return config


def run_name(arm: str, seed: int) -> str:
    """Directory name of one trained model."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    return f"{arm.replace('+', '-')}-seed{seed}"
