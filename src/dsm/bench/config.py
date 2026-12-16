"""What the throughput benchmark measures: validated description of its runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# A run name is a directory name under the output root: no dots, so neither "." nor ".."
# nor the name of a file the benchmark writes there.
_NAME = r"^[A-Za-z0-9]+([_-][A-Za-z0-9]+)*$"

#: Batches a loader holds prepared or in work per worker (the default of PyTorch).
PREFETCH_PER_WORKER = 2
#: Rounds (one batch per worker) left out and at least timed when the loader runs alone.
LOADER_SKIP_ROUNDS = 1
LOADER_MIN_ROUNDS = 2

BackendName = Literal["torch", "onnxruntime", "tensorrt"]
CompileMode = Literal["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"]


class RunSpec(BaseModel):
    """One measured way of turning image files into embeddings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=_NAME)
    backend: BackendName = "torch"
    precision: Literal["fp16", "fp32"]
    batch_size: int = Field(gt=0)
    workers: int = Field(gt=0)
    compile: CompileMode | None = None
    env: Literal["main", "accel"] = Field(
        default="main", description="the locked environment the run is started in"
    )
    control: bool = Field(
        default=False, description="not a rung of the ladder: a run that checks the method"
    )
    note: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.compile is not None and self.backend != "torch":
            raise ValueError(f"{self.name}: only the torch backend can be compiled")
        if self.backend != "torch" and self.env != "accel":
            raise ValueError(f"{self.name}: {self.backend} is installed in env accel only")
        return self

    def settings(self) -> dict[str, Any]:
        """What decides the numbers of the run, without what only describes it."""
        return self.model_dump(exclude={"name", "note", "control"})


class LoaderSpec(BaseModel):
    """One setting of the loader measured without a model behind it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    batch_size: int = Field(gt=0)
    workers: int = Field(gt=0)


class QuietSpec(BaseModel):
    """How idle the GPU has to be before a run may start (``dsm.bench.gpu.wait_until_quiet``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_utilisation: float = Field(
        ge=0, le=100, description="largest mean utilisation of the idle device, in percent"
    )
    wait_seconds: float = Field(
        default=600.0, ge=0, description="how long a run waits for that before it gives up"
    )


class BenchConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    images: int = Field(gt=0, description="images in the stream of every run")
    shard_size: int = Field(gt=0)
    warmup_shards: int = Field(ge=1, description="shards at the start of a pass, not timed")
    repeats: int = Field(ge=1)
    model_only_images: int = Field(gt=0)
    loader: tuple[LoaderSpec, ...] = ()
    loader_repeats: int = Field(default=1, ge=1)
    quiet: QuietSpec | None = Field(
        default=None, description="None: a run starts whatever else uses the device"
    )
    baseline: str
    runs: tuple[RunSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        names = [run.name for run in self.runs]
        if len(set(names)) != len(names):
            raise ValueError("run names must be unique")
        if self.baseline not in names:
            raise ValueError(f"baseline {self.baseline!r} is not one of the runs")
        if self.run(self.baseline).control:
            raise ValueError("the baseline is the first rung of the ladder, not a control")
        if self.images % self.shard_size:
            raise ValueError("images must be a multiple of shard_size")
        if self.warmup_shards >= self.images // self.shard_size:
            raise ValueError("no shard is left to time after the warm-up shards")
        # Every batch of every run is full. A short last batch would be a second input
        # shape, and a backend that specialises on shapes would pay for it inside the
        # timed part of some runs and not of others.
        for size in [*(run.batch_size for run in self.runs), *(s.batch_size for s in self.loader)]:
            if self.shard_size % size:
                raise ValueError(f"shard_size must be a multiple of the batch size {size}")
        # When a pass starts, the workers prepare batches that nothing consumes yet. The
        # timed window must not open on that stock.
        for run in self.runs:
            if self.warmup_images < PREFETCH_PER_WORKER * run.workers * run.batch_size:
                raise ValueError(f"{run.name}: the warm-up is shorter than what its workers hold")
        # Without a model to wait for, batches arrive in rounds of one per worker; the
        # loader alone is timed over whole rounds, and one round is not a rate.
        for spec in self.loader:
            rounds = (self.images // spec.batch_size) // spec.workers - LOADER_SKIP_ROUNDS
            if rounds < LOADER_MIN_ROUNDS:
                raise ValueError(
                    f"the stream holds too few rounds of {spec.workers} workers at batch "
                    f"size {spec.batch_size} to time the loader alone"
                )
        return self

    @property
    def warmup_images(self) -> int:
        return self.warmup_shards * self.shard_size

    @property
    def timed_images(self) -> int:
        return self.images - self.warmup_images

    def run(self, name: str) -> RunSpec:
        for run in self.runs:
            if run.name == name:
                return run
        raise KeyError(f"no run named {name!r}")

    def skip_batches(self, run: RunSpec) -> int:
        """Batches of ``run`` in front of the timed window: the warm-up shards."""
        return self.warmup_images // run.batch_size

    def settings(self, run: RunSpec) -> dict[str, Any]:
        """Everything a stored result must have been measured with to count as this run."""
        settings: dict[str, Any] = {
            "run": run.settings(),
            "images": self.images,
            "shard_size": self.shard_size,
            "warmup_shards": self.warmup_shards,
            "repeats": self.repeats,
            "model_only_images": self.model_only_images,
        }
        # Only when asked for, so that a result measured before the check existed still
        # counts for a config that does not ask for it.
        if self.quiet is not None:
            settings["quiet"] = self.quiet.model_dump()
        return settings

    def loader_settings(self) -> dict[str, Any]:
        """Everything a stored measurement of the loader alone must have been made with."""
        return {
            "images": self.images,
            "loader": [entry.model_dump() for entry in self.loader],
            "loader_repeats": self.loader_repeats,
        }


def load_config(path: Path) -> BenchConfig:
    return BenchConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))


def stream_ids(dev_ids: list[str], pool_ids: list[str], images: int) -> list[str]:
    """The ids every run embeds, sorted: the dev role first, then filled from the pool.

    The dev images are in the stream so that the labels a run produces can be compared with
    the labels of the baseline run on images whose ground truth may be read. The pool only
    makes the stream long enough to time. The test role is never part of it.
    """
    if images <= len(dev_ids):
        return sorted(dev_ids)[:images]
    extra = images - len(dev_ids)
    if extra > len(pool_ids):
        raise ValueError(f"{images} images asked for, the two roles hold fewer")
    chosen = dev_ids + sorted(pool_ids)[:extra]
    if len(set(chosen)) != len(chosen):
        raise ValueError("the two roles share image ids")
    return sorted(chosen)
