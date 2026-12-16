"""Experiment tracking with MLflow, kept on the local disk.

Runs are recorded in a SQLite file under ``mlruns/`` in the repository root (ignored by
git). No tracking server and no external service is involved. To browse them::

    uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# MLflow prints hints aimed at coding agents unless told otherwise; they are noise in logs.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

TRACKING_DIR = Path("mlruns")


def _flatten(prefix: str, value: Any) -> Iterator[tuple[str, Any]]:
    if isinstance(value, Mapping):
        for key, inner in value.items():
            yield from _flatten(f"{prefix}.{key}" if prefix else str(key), inner)
    else:
        yield prefix, value


def flatten(params: Mapping[str, Any]) -> dict[str, Any]:
    """Turn nested settings into ``a.b.c`` keys, the flat form MLflow stores."""
    return dict(_flatten("", params))


@contextmanager
def run(
    experiment: str, name: str, params: Mapping[str, Any], tracking_dir: Path = TRACKING_DIR
) -> Iterator[Any]:
    """Start an MLflow run in the local store; yields the ``mlflow`` module for logging."""
    import mlflow  # deferred: slow to import, and only entry points need it

    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(tracking_dir / 'mlflow.db').resolve()}")
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name):
        mlflow.log_params(flatten(params))
        yield mlflow
