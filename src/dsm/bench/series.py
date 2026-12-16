"""Keeping the runs of a series consistent: where a run lives and when it counts.

A run is measured into a staging directory and moved to its place only when it is
complete. Its timings and the embeddings they are compared by are therefore always of the
same measurement: a run that fails half-way leaves the previous result as it was, store
and all, not a new store next to old timings.

A stored result carries a fingerprint of where it came from: the code, the machine, the
image files and the locked environment. A series is continued only with results whose
fingerprint is the present one, and a report refuses to put results of two machines or of
two sets of files into one table.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from dsm.bench.config import BenchConfig, RunSpec

RESULT = "result.json"
#: How a run of each environment is started; the second environment has its own lock.
ACCEL_PYTHON: tuple[str, ...] = ("uv", "run", "--project", "envs/accel", "--locked", "python")
#: Names the interpreter of the second environment directly. For a container image, which
#: was built from that environment's lock and has neither a network nor a reason to let uv
#: check the environment against the lock again at every start.
ACCEL_PYTHON_VARIABLE = "DSM_ACCEL_PYTHON"
#: The lock file each environment is installed from.
LOCKS: dict[str, Path] = {"main": Path("uv.lock"), "accel": Path("envs/accel/uv.lock")}
#: Packages that only the second environment installs. A run records the version of each
#: it could import, so a result shows which environment the process really ran in.
ACCEL_ONLY_PACKAGES: tuple[str, ...] = ("onnx", "onnxscript", "onnxruntime-gpu", "tensorrt-cu13")
#: The parts of a fingerprint that two results must share to stand in one table.
SAME_FOR_ALL = ("gpu", "cpu", "logical_cores", "stream_bytes")


def run_dir(out: Path, name: str) -> Path:
    """Where the published result of a run lives: a direct child of ``out``, or an error."""
    path = out / name
    if path.resolve().parent != out.resolve():
        raise ValueError(f"{name!r} does not name a directory directly under {out}")
    return path


def staging_dir(out: Path, name: str) -> Path:
    return run_dir(out, name).with_name(name + ".partial")


def _previous(final: Path) -> Path:
    return final.with_name(final.name + ".previous")


@contextmanager
def exclusive(out: Path, name: str) -> Iterator[None]:
    """Hold the run ``name`` for one writer; a second one is refused, not queued.

    Two measurements of the same run would share a staging directory and a GPU. The lock
    is the operating system's, so a writer that died holds nothing.
    """
    out.mkdir(parents=True, exist_ok=True)
    with open(run_dir(out, name).with_name(name + ".lock"), "w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another process is measuring {name}") from None
        yield


def publish(staging: Path, final: Path) -> None:
    """Replace the published run by the staged one, result and store together.

    The published run is renamed aside, the staged one renamed into place, and only then
    is the old one deleted: at every moment one complete run exists under one of the two
    names, and :func:`restore` brings it back if the swap was cut short.
    """
    if not (staging / RESULT).is_file():
        raise ValueError(f"{staging} holds no finished run")
    restore(final)
    previous = _previous(final)
    shutil.rmtree(previous, ignore_errors=True)
    if final.exists():
        os.replace(final, previous)
    os.replace(staging, final)
    shutil.rmtree(previous, ignore_errors=True)


def restore(final: Path) -> None:
    """Undo a swap that stopped between its two renames."""
    previous = _previous(final)
    if previous.is_dir() and not final.exists():
        os.replace(previous, final)


def load_result(out: Path, name: str) -> dict[str, Any] | None:
    final = run_dir(out, name)
    restore(final)
    path = final / RESULT
    if not path.is_file():
        return None
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def fingerprint(environment: Mapping[str, Any], stream_bytes: int, lock: Path) -> dict[str, Any]:
    """Where a measurement comes from: code, machine, image files, locked packages.

    ``stream_bytes`` is the size of all image files together: with the digest of their
    ids it tells one set of files from another re-encoding of the same images.
    """
    return {
        "git_commit": environment.get("git_commit"),
        "git_dirty": environment.get("git_dirty"),
        "gpu": environment.get("gpu"),
        "cpu": environment.get("cpu"),
        "logical_cores": environment.get("logical_cores"),
        "stream_bytes": stream_bytes,
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
    }


def wrong_environment(env: str, extra_packages: Mapping[str, Any]) -> str | None:
    """Why a process that sees ``extra_packages`` is not environment ``env``; None if it is.

    The lock in a fingerprint is the one the run's configuration names, read from disk: it
    says what the run should have been started in, not what it was started in. What the
    process could import says the second. ``extra_packages`` maps each package of
    :data:`ACCEL_ONLY_PACKAGES` to its installed version, or to None where it is absent.
    """
    present = sorted(name for name in ACCEL_ONLY_PACKAGES if extra_packages.get(name))
    absent = sorted(name for name in ACCEL_ONLY_PACKAGES if not extra_packages.get(name))
    if env == "accel" and absent:
        return f"started outside the second environment ({', '.join(absent)} not installed)"
    if env == "main" and present:
        return f"started outside the main environment ({', '.join(present)} installed)"
    return None


def stale_reason(
    result: Mapping[str, Any],
    config: BenchConfig,
    run: RunSpec,
    stream_digest: str,
    model_id: str,
    present: Mapping[str, Any] | None = None,
) -> str | None:
    """Why a stored result is not a measurement of ``run`` as now configured; None if it is.

    With ``present``, the fingerprint a measurement made now would carry, the result must
    also come from this code, this machine, these files and this lock. Code with
    uncommitted changes has no name, so a result measured from it never counts as present.

    A result that records what its process could import must also have been measured in
    the environment the run names, whatever lock its fingerprint carries.
    """
    if result.get("settings") != config.settings(run):
        return "measured with other settings"
    if result.get("stream_ids_sha256") != stream_digest:
        return "measured on another stream of images"
    if result.get("model_id") != model_id:
        return "measured with another encoder"
    extra = (result.get("environment") or {}).get("extra_packages")
    if extra is not None:
        misplaced = wrong_environment(run.env, extra)
        if misplaced:
            return misplaced
    if present is not None:
        stored = result.get("fingerprint") or {}
        if stored.get("git_dirty") or present.get("git_dirty"):
            return "measured from, or to be compared with, code with uncommitted changes"
        for key, value in present.items():
            if stored.get(key) != value:
                return f"measured with another {key.replace('_', ' ')}"
    return None


def mixed_series(fingerprints: Mapping[str, Mapping[str, Any]], envs: Mapping[str, str]) -> None:
    """Raise if results that are to stand in one table do not belong together.

    ``fingerprints`` and ``envs`` are keyed by run name. All runs must share the machine
    and the image files; runs of one environment must share its lock. The code may differ
    from run to run: the report then says which run is of which commit.
    """
    names = list(fingerprints)
    for key in SAME_FOR_ALL:
        values = {json.dumps(fingerprints[name].get(key), sort_keys=True) for name in names}
        if len(values) > 1:
            raise ValueError(f"the runs were not all measured with the same {key}")
    for env in set(envs.values()):
        locks = {fingerprints[name].get("lock_sha256") for name in names if envs[name] == env}
        if len(locks) > 1:
            raise ValueError(f"the runs of environment {env} were measured from different locks")


def accel_python() -> list[str]:
    """How to start the interpreter of the second environment."""
    named = os.environ.get(ACCEL_PYTHON_VARIABLE)
    return [named] if named else list(ACCEL_PYTHON)


def child_command(
    run: RunSpec, script: Path, main_python: Sequence[str], passthrough: Sequence[str]
) -> list[str]:
    """The command that measures ``run`` in a process, and an environment, of its own."""
    python = list(main_python) if run.env == "main" else accel_python()
    return [*python, str(script), "run", "--name", run.name, "--force", *passthrough]


def pass_plan(repeats: int) -> list[bool]:
    """The order of a run's passes; True is a pass with the stage clock.

    The two kinds alternate and each repeat starts with the other kind, so neither kind
    sits systematically later in a run that slows down as the device warms up. The first
    pass is one without the clock: its embeddings are the ones the run is judged by.
    """
    plan: list[bool] = []
    for repeat in range(repeats):
        plan += [False, True] if repeat % 2 == 0 else [True, False]
    return plan


def measure_all(
    config: BenchConfig,
    is_current: Callable[[RunSpec], bool],
    launch: Callable[[RunSpec], int],
    *,
    force: bool,
    report: Callable[[str], None] = print,
) -> list[str]:
    """Measure every run that has no current result; return the names of those that failed.

    A failed run does not stop the series, but it is reported, so that the caller can end
    with an error instead of a quietly shorter report.
    """
    failed = []
    for run in config.runs:
        if not force and is_current(run):
            report(f"{run.name}: already measured")
            continue
        code = launch(run)
        if code != 0:
            failed.append(run.name)
            report(f"{run.name}: FAILED with exit code {code}, continuing with the next run")
    return failed
