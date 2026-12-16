"""Measure how fast image files become embeddings, one configuration at a time.

Not a pipeline stage: timings differ from run to run, so the report is written when this
script is run by hand and states the conditions it was measured under.

    uv run python scripts/bench_throughput.py run --name fp16-b256-w16
    uv run python scripts/bench_throughput.py all        # every run without a current result
    uv run python scripts/bench_throughput.py loader     # the loader alone
    uv run python scripts/bench_throughput.py report     # reports/throughput.{md,json}

Each ``run`` is its own process and builds what it needs from nothing (compiled code, an
exported model, an engine), so that no run inherits anything from another and a set-up
time is always that of a cold start. It is measured into ``artifacts/bench/<name>.partial``
and moved to ``artifacts/bench/<name>`` when complete; the embeddings of its first pass
stay there, and the report compares them with the baseline run's. The runs read images of
the dev role and of the training pool only.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from dsm import runinfo
from dsm.bench import series
from dsm.bench.backends import TorchBackend, image_tower, input_size, release
from dsm.bench.config import LOADER_SKIP_ROUNDS, BenchConfig, RunSpec, load_config, stream_ids
from dsm.bench.gpu import BusyDevice, GpuSampler, GpuUsage, query, wait_until_quiet
from dsm.bench.passes import (
    Encoder,
    PassResult,
    ShardSink,
    loader_pass,
    make_loader,
    model_pass,
    read_files,
    stored_pass,
)
from dsm.data import splits
from dsm.embed import store
from dsm.embed.encoder import OpenClipEncoder
from dsm.embed.spec import ModelSpec

#: Roles whose images may be embedded here. The test role is left out on purpose.
OPEN_ROLES = ("dev", "probe_train")
WARMUP_BATCHES = 3


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown CPU"


def extra_packages() -> dict[str, str | None]:
    """The version of each package of the second environment this process can import."""
    extra: dict[str, str | None] = {}
    for name in series.ACCEL_ONLY_PACKAGES:
        try:
            extra[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            extra[name] = None
    return extra


def environment() -> dict[str, Any]:
    info = runinfo.collect()
    info["extra_packages"] = extra_packages()
    info["cpu"] = cpu_model()
    info["logical_cores"] = os.cpu_count()
    info["torch_threads"] = torch.get_num_threads()
    return info


def stream(config: BenchConfig, images_root: Path) -> tuple[list[str], list[Path]]:
    dev = splits.load_ids("dev")
    pool = splits.load_ids("probe_train")
    ids = stream_ids(dev, pool, config.images)
    role_of = {**dict.fromkeys(pool, "probe_train"), **dict.fromkeys(dev, "dev")}
    paths = [images_root / splits.ROLE_TO_OFFICIAL[role_of[i]] / f"{i}.jpg" for i in ids]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} image files are missing, e.g. {missing[0]}")
    return ids, paths


def selected_encoder(args: argparse.Namespace) -> ModelSpec:
    return ModelSpec(**yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"])


def sampling_command() -> tuple[str, ...]:
    """Sample the card the runs use and no other one of the machine."""
    return query(f"GPU-{torch.cuda.get_device_properties(0).uuid}")


def usage_dict(usage: GpuUsage) -> dict[str, Any]:
    return {
        "samples": usage.samples,
        "utilisation_mean": usage.utilisation_mean,
        "utilisation_max": usage.utilisation_max,
        "memory_max_mib": usage.memory_max_mib,
    }


def pass_dict(result: PassResult, *, staged: bool) -> dict[str, Any]:
    """One pass as it is stored. Stage times exist only if the pass waited for the device."""
    out: dict[str, Any] = {
        "images": result.images,
        "seconds": result.seconds,
        "images_per_second": result.images_per_second,
        "half_images_per_second": list(result.half_images_per_second),
        "startup_seconds": result.startup_seconds,
        "skipped_batches": result.skipped_batches,
    }
    if staged:
        out["stages"] = result.stages
        out["unaccounted_seconds"] = result.unaccounted_seconds
        out["model_batch_ms"] = [1000 * s for s in result.model_batch_seconds]
    return out


def build_backend(
    run: RunSpec, encoder: OpenClipEncoder, models_dir: Path
) -> tuple[Encoder, dict[str, float]]:
    tower = image_tower(encoder)
    if run.backend == "torch":
        # torch.compile compiles at the first call: that time is in the warm-up.
        return TorchBackend(tower, run.precision, run.compile), {}
    # Imported here: these runtimes are installed in the environment under envs/accel only.
    from dsm.bench import accel

    backend, seconds = accel.build(run.backend, tower, run.precision, run.batch_size, models_dir)
    # The runtime holds its own copy of the weights now.
    release(encoder)
    return backend, seconds


#: Compiled code is cached between processes, locally and, where configured, remotely.
#: A run starts with the local caches empty and the remote ones off, so that what it
#: reports as set-up is a compilation from nothing, whatever ran on this machine before.
REMOTE_COMPILE_CACHES = (
    "TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE",
    "TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE",
    "TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE",
)


def isolate_compile_caches(directory: Path) -> None:
    """Point the compiler at empty caches. Must run before the first compilation: the
    compiler reads these when it is first used, not when torch is imported."""
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(directory)
    os.environ["TRITON_CACHE_DIR"] = str(directory / "triton")
    for name in REMOTE_COMPILE_CACHES:
        os.environ[name] = "0"


def command_run(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    run = config.run(args.name)
    with series.exclusive(args.out, run.name):
        measure(args, config, run)


def measure(args: argparse.Namespace, config: BenchConfig, run: RunSpec) -> None:
    # Before anything is measured: a run started in the other environment would be stored
    # under this run's name and, carrying the lock its configuration names, pass for it.
    misplaced = series.wrong_environment(run.env, extra_packages())
    if misplaced:
        raise SystemExit(
            f"{run.name} is a run of the {run.env} environment, but this process was "
            f"{misplaced}; the `all` command starts each run in its own environment"
        )
    spec = selected_encoder(args)
    ids, paths = stream(config, args.images_root)
    digest = store.ids_digest(ids)
    final = series.run_dir(args.out, run.name)
    previous = series.load_result(args.out, run.name)
    if previous is not None and not args.force:
        reason = series.stale_reason(previous, config, run, digest, spec.model_id)
        raise SystemExit(
            f"{final} holds a result"
            + (f" ({reason})" if reason else "")
            + "; pass --force to measure again"
        )
    staging = series.staging_dir(args.out, run.name)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    compile_cache = staging / "compile-cache"
    isolate_compile_caches(compile_cache)
    device = torch.device("cuda")
    sampling = sampling_command()

    bytes_read = read_files(paths)  # the first run must not pay for a cold disk alone

    # What the device is doing before this process touches it: someone else's load would
    # be in every number below.
    def sample_idle() -> GpuUsage:
        with GpuSampler(command=sampling) as sampler:
            time.sleep(3.0)
        return sampler.usage()

    if config.quiet is None:
        idle, idle_checks = sample_idle(), 1
    else:
        try:
            idle, idle_checks = wait_until_quiet(
                sample_idle, config.quiet.max_utilisation, config.quiet.wait_seconds
            )
        except BusyDevice as busy:
            raise SystemExit(f"{run.name}: not measured, {busy}") from busy

    setup: dict[str, float] = {}
    started = time.perf_counter()
    encoder = OpenClipEncoder(spec, precision=run.precision)
    setup["model_load_seconds"] = time.perf_counter() - started
    backend, built = build_backend(run, encoder, staging / "models")
    setup.update(built)
    height, width = input_size(image_tower(encoder))
    warm = time.perf_counter()
    example = torch.randn(run.batch_size, 3, height, width)
    for _ in range(WARMUP_BATCHES):  # compilation, kernel selection and allocation happen here
        backend.encode(example.to(device))
    torch.cuda.synchronize()
    setup["warmup_seconds"] = time.perf_counter() - warm
    total = time.perf_counter() - started
    # What lies between the timed steps: taking the PyTorch model off the device, glue.
    setup["other_seconds"] = total - sum(setup.values())
    setup["total_seconds"] = total
    torch.cuda.reset_peak_memory_stats()

    plain: list[dict[str, Any]] = []
    staged: list[dict[str, Any]] = []
    differences: list[float] = []
    identical: list[bool] = []
    first: np.ndarray | None = None
    for number, with_clock in enumerate(series.pass_plan(config.repeats), start=1):
        store_dir = staging / ("store" if first is None else "store-again")
        shutil.rmtree(store_dir, ignore_errors=True)
        result, usage = stored_pass(
            make_loader(paths, encoder.preprocess, run.batch_size, run.workers),
            backend,
            ShardSink(store_dir, spec.model_id, encoder.dim, ids, config.shard_size),
            GpuSampler(command=sampling),
            skip_batches=config.skip_batches(run),
            device=device,
            settle=torch.cuda.synchronize if with_clock else None,
        )
        entry = {**pass_dict(result, staged=with_clock), "gpu": usage_dict(usage), "order": number}
        (staged if with_clock else plain).append(entry)
        _, rows = store.load(store_dir, model_id=spec.model_id)
        if first is None:
            first = rows
        else:
            differences.append(float(np.abs(rows - first).max()))
            identical.append(rows.tobytes() == first.tobytes())
            shutil.rmtree(store_dir)
        kind = "with the stage clock" if with_clock else "plain"
        print(f"{run.name} pass {number} ({kind}): {result.images_per_second:.1f} images/s")
        sys.stdout.flush()

    # The peak of the passes; the pass on random pixels below is not part of it.
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    alone = model_pass(
        torch.randn(run.batch_size, 3, height, width).pin_memory(),
        backend,
        n_batches=max(1, config.model_only_images // run.batch_size),
        device=device,
        settle=torch.cuda.synchronize,
    )
    compiled_files = sum(1 for p in compile_cache.rglob("*") if p.is_file())
    env = environment()
    write_json(
        staging / series.RESULT,
        {
            "name": run.name,
            "run": run.model_dump(),
            "settings": config.settings(run),
            "model_id": spec.model_id,
            "stream_images": len(ids),
            "stream_ids_sha256": digest,
            "fingerprint": series.fingerprint(env, bytes_read, series.LOCKS[run.env]),
            "idle_gpu": usage_dict(idle),
            "idle_checks": idle_checks,
            "setup": setup,
            "compile_cache_files": compiled_files,
            "plain_passes": plain,
            "instrumented_passes": staged,
            "max_abs_difference_to_first_pass": differences,
            "identical_to_first_pass": identical,
            "model_alone": {
                "images": alone.images,
                "seconds": alone.seconds,
                "images_per_second": alone.images_per_second,
            },
            "torch_peak_allocated_mib_in_passes": peak_mib,
            "environment": env,
        },
    )
    # Exported models, engines and compiled code are large and of this measurement only.
    shutil.rmtree(staging / "models", ignore_errors=True)
    shutil.rmtree(compile_cache, ignore_errors=True)
    series.publish(staging, final)
    print(f"{run.name}: model path alone {alone.images_per_second:.1f} images/s -> {final}")


def command_loader(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    spec = selected_encoder(args)
    ids, paths = stream(config, args.images_root)
    # Only the preprocessing of the encoder is needed; it is built on the CPU.
    preprocess = OpenClipEncoder(spec, device="cpu", precision="fp32").preprocess
    bytes_read = read_files(paths)
    rows = []
    for entry in config.loader:
        rates, startups, images = [], [], 0
        for _ in range(config.loader_repeats):
            loader = make_loader(paths, preprocess, entry.batch_size, entry.workers)
            images, seconds, startup = loader_pass(
                loader,
                skip_batches=LOADER_SKIP_ROUNDS * entry.workers,
                round_batches=entry.workers,
            )
            rates.append(images / seconds)
            startups.append(startup)
        rows.append(
            {
                "batch_size": entry.batch_size,
                "workers": entry.workers,
                "images": images,
                "passes": rates,
                "images_per_second": {
                    "median": statistics.median(rates),
                    "min": min(rates),
                    "max": max(rates),
                },
                "startup_seconds": statistics.median(startups),
            }
        )
        print(
            f"batch {entry.batch_size}, {entry.workers} workers: "
            f"{statistics.median(rates):.1f} images/s",
            flush=True,
        )
    env = environment()
    write_json(
        args.out / "loader.json",
        {
            "rows": rows,
            "settings": config.loader_settings(),
            "model_id": spec.model_id,
            "stream_ids_sha256": store.ids_digest(ids),
            "fingerprint": series.fingerprint(env, bytes_read, series.LOCKS["main"]),
            "environment": env,
        },
    )


def command_all(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    spec = selected_encoder(args)
    ids, paths = stream(config, args.images_root)
    digest = store.ids_digest(ids)
    env = environment()
    stream_bytes = sum(path.stat().st_size for path in paths)
    # Everything that decides what a run reads is handed on; a child falling back to its
    # defaults would measure something else under the same name.
    passthrough = ["--config", str(args.config), "--out", str(args.out)]
    passthrough += ["--encoder", str(args.encoder), "--images-root", str(args.images_root)]

    def is_current(run: RunSpec) -> bool:
        """A complete result of this code, this machine, these files and this lock."""
        result = series.load_result(args.out, run.name)
        if result is None or not store.is_complete(args.out / run.name / "store"):
            return False
        present = series.fingerprint(env, stream_bytes, series.LOCKS[run.env])
        reason = series.stale_reason(result, config, run, digest, spec.model_id, present)
        if reason:
            print(f"{run.name}: stored result was {reason}; measuring again", flush=True)
        return reason is None

    def launch(run: RunSpec) -> int:
        command = series.child_command(run, Path(__file__), [sys.executable], passthrough)
        return subprocess.run(command, check=False).returncode

    failed = series.measure_all(config, is_current, launch, force=args.force)
    if failed:
        raise SystemExit(f"{len(failed)} runs failed: {', '.join(failed)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("command", choices=["run", "all", "loader", "report"])
    parser.add_argument("--name", help="the run to measure (command run)")
    parser.add_argument("--config", type=Path, default=Path("configs/bench.yaml"))
    parser.add_argument("--encoder", type=Path, default=Path("configs/embed.yaml"))
    parser.add_argument("--labeling", type=Path, default=Path("configs/labeling.yaml"))
    parser.add_argument("--prompts-dir", type=Path, default=Path("configs/prompts"))
    parser.add_argument("--text-root", type=Path, default=Path("artifacts/text_embeddings"))
    parser.add_argument("--embeddings-root", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--images-root", type=Path, default=Path("data/raw/bdd100k/images/100k"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/bench"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.command == "run":
        if not args.name:
            parser.error("run needs --name")
        command_run(args)
    elif args.command == "all":
        command_all(args)
    elif args.command == "loader":
        command_loader(args)
    else:
        from dsm.bench.report import write_reports

        write_reports(args)


if __name__ == "__main__":
    main()
