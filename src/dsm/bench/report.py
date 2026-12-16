"""Turn the results of the benchmark runs into one record and one Markdown report."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from dsm.bench.clock import percentile
from dsm.bench.config import BenchConfig, load_config, stream_ids
from dsm.bench.passes import STAGES
from dsm.bench.quality import compare_labels, cosine_stats, worst_accuracy_drop
from dsm.bench.series import load_result, mixed_series, stale_reason
from dsm.data import splits
from dsm.embed import store
from dsm.embed.spec import EmbedConfig, ModelSpec
from dsm.label import textstore
from dsm.label.prompts import LABEL_TYPES, load_prompt_set
from dsm.reporting import md_table

#: A faster run may cost this much accuracy on a label type, in points, and no more.
ACCURACY_BUDGET_POINTS = 0.5


def _spread(values: Sequence[float]) -> dict[str, float]:
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def summarise_run(result: Mapping[str, Any]) -> dict[str, Any]:
    """The numbers of one run that the report shows, from its ``result.json``.

    The rate of a run is that of its passes without the stage clock, which is how the
    pipeline runs the loop. The passes with the clock say where the time went.
    """
    plain: Sequence[Mapping[str, Any]] = result["plain_passes"]
    staged: Sequence[Mapping[str, Any]] = result["instrumented_passes"]
    seconds = sum(p["seconds"] for p in staged)
    shares = {stage: 100 * sum(p["stages"][stage] for p in staged) / seconds for stage in STAGES}
    shares["unaccounted"] = 100 * sum(p["unaccounted_seconds"] for p in staged) / seconds
    utilisation = [p["gpu"]["utilisation_mean"] for p in plain]
    memory = [p["gpu"]["memory_max_mib"] for p in [*plain, *staged]]
    run = result["run"]
    # Every batch of every pass with the clock, as one sample: a percentile of
    # percentiles would be decided by the pass with the slowest tail.
    laps = [ms for p in staged for ms in p["model_batch_ms"]]
    batch_ms = statistics.median(laps)
    env = result.get("environment", {})
    return {
        "name": result["name"],
        "run": run,
        "passes": len(plain),
        "images_per_pass": plain[0]["images"],
        "images_per_second": _spread([p["images_per_second"] for p in plain]),
        "instrumented_images_per_second": _spread([p["images_per_second"] for p in staged]),
        "half_images_per_second": {
            "first": statistics.median(p["half_images_per_second"][0] for p in plain),
            "second": statistics.median(p["half_images_per_second"][1] for p in plain),
        },
        "stage_share_percent": shares,
        "model_path_alone_images_per_second": result["model_alone"]["images_per_second"],
        "model_batch_ms": {
            "batches": len(laps),
            "median": batch_ms,
            "p99": percentile(laps, 99),
            "per_image": batch_ms / run["batch_size"],
        },
        "gpu_utilisation_mean": None
        if any(u is None for u in utilisation)
        else statistics.mean(utilisation),
        "device_memory_peak_mib": None if any(m is None for m in memory) else max(memory),
        "idle_gpu": result["idle_gpu"],
        # What the run was told to wait for before it started, and how many samples of the
        # idle device that took. None: measured without that check.
        "quiet": (result.get("settings") or {}).get("quiet"),
        "idle_checks": result.get("idle_checks"),
        "torch_peak_allocated_mib_in_passes": result["torch_peak_allocated_mib_in_passes"],
        "setup": dict(result["setup"]),
        "startup_seconds_median": statistics.median(p["startup_seconds"] for p in plain),
        "max_abs_difference_to_first_pass": max(
            result["max_abs_difference_to_first_pass"], default=None
        ),
        # None when the run made a single pass: there is nothing to be identical to.
        "identical_to_first_pass": all(result["identical_to_first_pass"])
        if result["identical_to_first_pass"]
        else None,
        "code": {"git_commit": env.get("git_commit"), "git_dirty": env.get("git_dirty")},
        "extra_packages": env.get("extra_packages") or {},
    }


def _range(value: Mapping[str, float], digits: int = 0) -> str:
    return f"{value['median']:.{digits}f} ({value['min']:.{digits}f} to {value['max']:.{digits}f})"


def _span(values: Sequence[float | None]) -> str:
    known = [v for v in values if v is not None]
    return "an unknown amount of" if not known else f"{min(known):.0f} to {max(known):.0f}"


def _optional(value: float | None, digits: int = 0) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _seconds(setup: Mapping[str, float], key: str) -> str:
    return f"{setup[key]:.1f}" if key in setup else "-"


def _code(code: Mapping[str, Any]) -> str:
    return f"commit `{code['git_commit']}`" + (
        " with uncommitted changes" if code["git_dirty"] else ""
    )


def _above_model_path(runs: Sequence[Mapping[str, Any]]) -> str:
    """Name the runs whose rate is above that of their model path alone, if any."""
    above = [
        f"`{r['name']}` ({r['images_per_second']['median']:.0f} against "
        f"{r['model_path_alone_images_per_second']:.0f})"
        for r in runs
        if r["images_per_second"]["median"] > r["model_path_alone_images_per_second"]
    ]
    return " Above their model path alone here: " + ", ".join(above) + "." if above else ""


UNEVEN_PASSES = 1.2  # highest pass of a loader row over its median, from where it is named


def _uneven_loader_rows(loader: Sequence[Mapping[str, Any]]) -> str:
    """Name the loader rows one of whose passes is far above the median, if any."""
    uneven = [
        f"{row['workers']} processes at batches of {row['batch_size']} "
        f"({row['images_per_second']['max']:.0f} against "
        f"{row['images_per_second']['median']:.0f})"
        for row in loader
        if row["images_per_second"]["max"] > UNEVEN_PASSES * row["images_per_second"]["median"]
    ]
    return (
        " The highest pass is far above the median of its row for "
        + ", ".join(uneven)
        + ": such a row says little beyond its order of magnitude."
        if uneven
        else ""
    )


def _loader_rate(
    loader: Sequence[Mapping[str, Any]], run: Mapping[str, Any]
) -> Mapping[str, float] | None:
    for row in loader:
        if (row["batch_size"], row["workers"]) == (run["batch_size"], run["workers"]):
            rate: Mapping[str, float] = row["images_per_second"]
            return rate
    return None


def _idle_sentence(runs: Sequence[Mapping[str, Any]]) -> str:
    """What the device was doing before the runs started, and whether a run waited for it.

    Load of another user of the card lowers the rates, and not by the same amount for every
    run, so a series that did not wait for an idle card says so next to its ratios.
    """
    known = [u for u in (r["idle_gpu"]["utilisation_mean"] for r in runs) if u is not None]
    if not known:
        return "The utilisation of the device before the runs is not known."
    seen = (
        "In the three seconds before a run started the device showed a mean utilisation of "
        f"{min(known):.0f}% to {max(known):.0f}%, depending on the run: the load of whatever "
        "else used the card."
    )
    limits: list[float | None] = [(r.get("quiet") or {}).get("max_utilisation") for r in runs]
    guarded = [(r, limit) for r, limit in zip(runs, limits, strict=True) if limit is not None]
    for run, limit in guarded:
        mean = run["idle_gpu"]["utilisation_mean"]
        if mean is None or mean > limit:
            raise ValueError(
                f"{run['name']} was to start at a mean utilisation of at most {limit:.0f}% "
                f"and its result shows {mean}"
            )
    if not guarded:
        return (
            seen + " No run waited for the card to be idle, so the rates carry that load, "
            "each run what it met, and so do the ratios between them."
        )
    waited = sum(1 for r, _ in guarded if (r.get("idle_checks") or 1) > 1)
    late = (
        " Load that arrives during a run is not caught by this and would show as passes "
        "that differ."
    )
    if len(guarded) == len(runs):
        return (
            seen + f" A run started only once that mean was at most "
            f"{max(limit for _, limit in guarded):.0f}%; {waited} of the {len(runs)} runs had "
            "to wait for it." + late
        )
    return (
        seen + f" {len(guarded)} of the {len(runs)} runs started only once that mean was at "
        f"most {max(limit for _, limit in guarded):.0f}% ({waited} of them had to wait for "
        "it); the others started on the card as it was, so their rates, and every ratio "
        "that involves one of them, carry the load they met." + late
    )


def render(record: Mapping[str, Any]) -> str:
    runs: Sequence[Mapping[str, Any]] = record["runs"]
    ladder = [r for r in runs if not r["run"]["control"]]
    controls = [r for r in runs if r["run"]["control"]]
    by_name = {r["name"]: r for r in runs}
    base_rate = by_name[record["baseline"]]["images_per_second"]["median"]
    pipeline = record.get("pipeline_run")
    pipeline_rate = by_name[pipeline]["images_per_second"]["median"] if pipeline else None
    env = record["environment"]
    gpu = env.get("gpu") or {}
    loader: Sequence[Mapping[str, Any]] = record.get("loader") or []
    passes = runs[0]["passes"]
    extra = {
        name: version
        for r in runs
        if r["run"]["env"] == "accel"
        for name, version in r["extra_packages"].items()
        if version
    }

    def ladder_row(r: Mapping[str, Any]) -> tuple[object, ...]:
        rate = r["images_per_second"]["median"]
        return (
            f"`{r['name']}`",
            r["run"]["note"],
            _range(r["images_per_second"]),
            f"{rate / base_rate:.2f}",
            "n/a" if pipeline_rate is None else f"{rate / pipeline_rate:.2f}",
            _optional(r["gpu_utilisation_mean"]),
            _optional(r["device_memory_peak_mib"]),
        )

    ladder_head = [
        "run",
        "what it is",
        "images/s",
        f"times `{record['baseline']}`",
        f"times `{pipeline}`" if pipeline else "times the pipeline's setting",
        "GPU busy %",
        "device memory, largest sample, MiB",
    ]
    lines = [
        "# Throughput of the image-embedding step",
        "",
        "<!-- Generated by scripts/bench_throughput.py report. Do not edit by hand. -->",
        "",
        f"Encoder `{record['model_id']}`. Every pass of every run embeds the same "
        f"{record['stream_images']:,} image files (the `dev` role and the first images of "
        "`probe_train`, in id order) from JPEG to rows in an embedding store. The first "
        f"{record['warmup_images']:,} images of a pass are not timed: starting the worker "
        "processes and the batches they prepared before anything consumed them are behind "
        f"the loop by then. The timed window is the remaining {record['timed_images']:,} "
        "images, the same images for every run, and it opens and closes on a boundary "
        "between two files of the store, so the writes inside it are those of the images "
        "counted in it.",
        "",
        f"A run makes {passes} passes the way the pipeline runs the loop and {passes} "
        "passes with a clock on every stage, which waits for the device at every stage "
        "end; the two kinds alternate. The rates below are of the first kind, the second "
        "kind says where the time went, and the rate of both is shown. Every run is a "
        "process of its own that compiles, exports and builds what it needs into empty "
        "local caches and reuses nothing of another run. Every run read all image files "
        "once before timing anything, so that no run pays alone for a cold disk; the "
        "files are then normally served from memory, which nothing here enforces.",
        "",
        f"Measured on {record['measured_on']}: {gpu.get('name', 'unknown GPU')} "
        f"({gpu.get('memory_mib', 0):,} MiB, CUDA {gpu.get('cuda', 'n/a')}), {env['cpu']}, "
        f"{env['logical_cores']} logical cores, torch {env['packages']['torch']}. "
        + _idle_sentence(runs),
        "",
        "## The ladder",
        "",
        "Each rung differs from the rung above it by what its description says. Images per "
        f"second is the median of the {passes} passes, with the lowest and the highest. "
        f"Two comparisons are given, because they answer different questions: against "
        f"`{record['baseline']}`, a deliberately plain first version, and against "
        + (
            f"`{pipeline}`, the setting the pipeline of this repository runs with."
            if pipeline
            else "the setting of the pipeline, which was not measured."
        )
        + " A ratio compares the windows of two runs of this table and nothing else: "
        "full batches only, start-up left out.",
        "",
        md_table(ladder_head, [ladder_row(r) for r in ladder]),
        "",
        "GPU busy is the utilisation `nvidia-smi` reports for the whole device, the share "
        "of a sampling period in which it ran anything, averaged over the samples of the "
        "timed windows. Device memory is the largest value it showed for the whole card "
        "in a window, whoever held it; before a run the largest value was "
        + _span([r["idle_gpu"]["memory_max_mib"] for r in runs])
        + " MiB, depending on the run. In the runs of another runtime the PyTorch model "
        "is taken off the device "
        "once the runtime holds its own copy.",
        "",
    ]
    if extra:
        lines += [
            "Runs of another runtime, and controls said to run in the second environment, "
            "start in a second locked environment (`envs/accel`) that pins every package it "
            "shares with the main one to the same version and adds "
            + ", ".join(f"{name} {version}" for name, version in sorted(extra.items()))
            + ".",
            "",
        ]
    if controls:
        lines += [
            "## Controls",
            "",
            "Runs that are not rungs: each checks something about the method.",
            "",
            md_table(ladder_head, [ladder_row(r) for r in controls]),
            "",
        ]
    lines += [
        "## Where the time goes",
        "",
        "Share of the timed window per stage, in percent, from the passes with the stage "
        "clock. `wait_data` is the loop blocked on the next batch: near zero means the "
        "batch was ready whenever the loop asked. The rate of these passes is given next "
        "to the shares; it differs from the rate in the tables above by the waits for the "
        "device and by whatever else differed between two passes of a run.",
        "",
        "A loader slightly slower than the model can hide behind the batches it holds "
        "prepared (two per worker). The last two columns are the rate of the first and of "
        "the second half of the window without the clock, as observed. A run that uses "
        "up its stock inside the window may be slower in the second half; a stock that "
        "lasts through both halves, or one used up before the window, would not show "
        "here. Nothing records when the stock of a run ran out.",
        "",
        md_table(
            [
                "run",
                *[f"`{s}`" for s in STAGES],
                "outside any stage",
                "images/s with the clock",
                "first half, images/s",
                "second half, images/s",
            ],
            [
                (
                    f"`{r['name']}`",
                    *[f"{r['stage_share_percent'][s]:.1f}" for s in STAGES],
                    f"{r['stage_share_percent']['unaccounted']:.2f}",
                    _range(r["instrumented_images_per_second"]),
                    f"{r['half_images_per_second']['first']:.0f}",
                    f"{r['half_images_per_second']['second']:.0f}",
                )
                for r in runs
            ],
        ),
        "",
        "## Each side alone",
        "",
        "Two measurements of one side without the other. *Model path alone* feeds one "
        "prepared batch of random pixels through the loop again and again: the copy to the "
        "device, the forward pass, normalising and the copy back, with the stage clock, no "
        "image to read and no row to write. *Loader alone* drains the loader with no model "
        "behind it: "
        "decoding, preprocessing, collating, handing batches from the workers to the loop "
        "and pinning them"
        + (
            ", at the batch size and with the worker count of the run."
            if loader
            else "; it has not been measured for this report."
        )
        + " Neither is a ceiling in a strict sense. Each is a separate measurement with "
        "its own variation, and a run can come out a little above one of them."
        + _above_model_path(runs),
        "",
        md_table(
            ["run", "images/s", "model path alone, images/s", "loader alone, images/s"],
            [
                (
                    f"`{r['name']}`",
                    f"{r['images_per_second']['median']:.0f}",
                    f"{r['model_path_alone_images_per_second']:.0f}",
                    "not measured"
                    if _loader_rate(loader, r["run"]) is None
                    else _range(_loader_rate(loader, r["run"]) or {}),
                )
                for r in runs
            ],
        ),
        "",
    ]
    if loader:
        lines += [
            "The loader alone, every setting measured. A row is the median of its passes "
            "with the lowest and the highest. A pass is timed from the arrival of the "
            "last batch of the first round of workers over as many batches as every "
            "worker delivered equally many of; the images in that window are given. With "
            "many workers and large batches that is a short window, and it says what the "
            "loader delivered in it, not what it sustains for hours." + _uneven_loader_rows(loader),
            "",
            md_table(
                [
                    "batch size",
                    "worker processes",
                    "images/s",
                    "passes",
                    "images timed per pass",
                    "start-up s",
                ],
                [
                    (
                        row["batch_size"],
                        row["workers"],
                        _range(row["images_per_second"]),
                        len(row["passes"]),
                        f"{row['images']:,}",
                        f"{row['startup_seconds']:.1f}",
                    )
                    for row in loader
                ],
            ),
            "",
        ]
    lines += [
        "## Latency of a batch",
        "",
        "Throughput is images per second over a long run; latency here is how long one "
        "batch spends in the model stage, over all batches of all passes with the stage "
        "clock. The last column is that time divided by the batch size: what an image "
        "costs, not how long an image waits, which is the whole batch.",
        "",
        md_table(
            [
                "run",
                "batch size",
                "batches",
                "ms per batch, median",
                "ms per batch, 99th percentile",
                "model ms per image, amortised",
            ],
            [
                (
                    f"`{r['name']}`",
                    r["run"]["batch_size"],
                    r["model_batch_ms"]["batches"],
                    f"{r['model_batch_ms']['median']:.1f}",
                    f"{r['model_batch_ms']['p99']:.1f}",
                    f"{r['model_batch_ms']['per_image']:.2f}",
                )
                for r in runs
            ],
        ),
        "",
        "## Set-up when everything is built fresh",
        "",
        "Seconds before the first pass, once per process, and the start of the worker "
        "processes, once per pass. Warm-up is three batches; `torch.compile` compiles "
        "during the first of them, so its compilation is in that column. Every run "
        "exported, built and compiled from nothing: local compile caches were empty and "
        "remote ones switched off. A deployment that keeps an exported model, an engine "
        "or a compile cache between jobs pays less than this. None of it is in the rates "
        "above.",
        "",
        md_table(
            [
                "run",
                "load the model",
                "export to ONNX",
                "build the engine",
                "start the runtime",
                "warm-up",
                "everything else",
                "total",
                "start the workers, per pass",
            ],
            [
                (
                    f"`{r['name']}`",
                    _seconds(r["setup"], "model_load_seconds"),
                    _seconds(r["setup"], "export_seconds"),
                    _seconds(r["setup"], "engine_build_seconds"),
                    _seconds(r["setup"], "runtime_load_seconds"),
                    _seconds(r["setup"], "warmup_seconds"),
                    _seconds(r["setup"], "other_seconds"),
                    _seconds(r["setup"], "total_seconds"),
                    f"{r['startup_seconds_median']:.1f}",
                )
                for r in runs
            ],
        ),
        "",
        "## What the faster runs did to the output",
        "",
        f"Against the embeddings of `{record['baseline']}`: cosine similarity image by image "
        f"over the whole stream, and the zero-shot labels of the {record['dev_images']:,} "
        f"`dev` images with the frozen prompts `{record['prompt_version']}`. Labels are "
        "compared image by image; the change in accuracy is in points, over the images with "
        f"a defined ground truth. A run passes if no label type loses more than "
        f"{ACCURACY_BUDGET_POINTS} points. The change in accuracy is a net figure: labels "
        "that became right and labels that became wrong cancel in it, which is why the "
        "number of changed labels stands next to it. A net change of a few hundredths of a "
        "point in either direction is not a better or a worse model. The last two columns "
        "compare the later passes of a run with its first.",
        "",
        md_table(
            [
                "run",
                "cosine, lowest",
                "cosine, 1st percentile",
                "cosine, median",
                *[f"{t}: labels changed" for t in LABEL_TYPES],
                *[f"{t}: accuracy change" for t in LABEL_TYPES],
                "passes",
                "largest absolute difference from the first pass",
                "every pass identical to the first, bit for bit",
            ],
            [
                (
                    f"`{r['name']}`",
                    f"{r['quality']['cosine']['minimum']:.6f}",
                    f"{r['quality']['cosine']['first_percentile']:.6f}",
                    f"{r['quality']['cosine']['median']:.6f}",
                    *[
                        f"{r['quality']['labels'][t]['changed']:,} of "
                        f"{r['quality']['labels'][t]['n_scored']:,}"
                        for t in LABEL_TYPES
                    ],
                    *[
                        f"{r['quality']['labels'][t]['accuracy_change_points']:+.2f}"
                        for t in LABEL_TYPES
                    ],
                    "yes" if r["quality"]["within_budget"] else "NO",
                    "n/a"
                    if r["max_abs_difference_to_first_pass"] is None
                    else f"{r['max_abs_difference_to_first_pass']:.1e}",
                    {None: "n/a", True: "yes", False: "no"}[r["identical_to_first_pass"]],
                )
                for r in runs
            ],
        ),
        "",
    ]
    reference = record.get("pipeline_store")
    if reference:
        lines += [
            "The store the pipeline wrote for the `dev` role gives accuracies of "
            + ", ".join(f"{100 * reference['accuracy'][t]:.2f}% ({t})" for t in LABEL_TYPES)
            + f" with this code; the lowest cosine similarity between it and "
            f"`{reference['compared_run']}` is {reference['cosine']['minimum']:.6f}.",
            "",
        ]
    codes = record["code"]
    lines += [
        "## What these numbers are and are not",
        "",
        "- They are measurements on one machine in the state described above. The passes of "
        "a run show how much one run varies; nothing here says how much a number would "
        "move on another day or another card.",
        "- The rungs differ in more than one way where a runtime changes. The model files "
        "of the other runtimes were exported with weights and input in half precision, "
        "while autocast keeps some operations in full precision, and they run in the "
        "second environment. The difference to the PyTorch rungs is that of the whole "
        "arrangement, not of the runtime alone.",
        "- A window is tens of batches long for the large batch sizes. A low `wait_data` "
        "says that the batch was ready whenever the loop asked in that window. Nothing "
        "here was run for hours.",
        "- Every batch here is full. The extraction of the pipeline writes files of 5,000 "
        "rows and ends each on a shorter batch, which this does not time.",
        "- The files were read before timing and not from a cold disk or from network "
        "storage; what those would add is not measured.",
        "- The accuracy comparison is against the first run of the ladder, on the `dev` "
        "role. No label of the `test` role is read, and no setting of the pipeline is "
        "changed by this report.",
        "- Code: "
        + (
            "every run was measured from " + _code(codes[0]) + "."
            if len(codes) == 1
            else "the runs were not all measured from the same code: "
            + "; ".join(f"`{r['name']}` {_code(r['code'])}" for r in runs)
            + "."
        )
        + " The comparison of the outputs and the wording are those of the version of "
        "the report command that wrote this file.",
    ]
    if record.get("missing_runs"):
        lines.append(
            "- Not measured, and therefore missing above: "
            + ", ".join(f"`{name}`" for name in record["missing_runs"])
            + "."
        )
    lines.append("")
    return "\n".join(lines)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def build_record(
    config: BenchConfig,
    results: Mapping[str, Mapping[str, Any]],
    embeddings: Mapping[str, tuple[list[str], np.ndarray]],
    stream: Sequence[str],
    dev_ids: Sequence[str],
    truth: Mapping[str, Sequence[str]],
    class_matrices: Mapping[str, tuple[Sequence[str], np.ndarray]],
    *,
    model_id: str,
    prompt_version: str,
    loader: Mapping[str, Any] | None = None,
    pipeline_dev_rows: np.ndarray | None = None,
) -> dict[str, Any]:
    """Everything the report shows, from what the runs left behind.

    ``results`` and ``embeddings`` are keyed by run name. ``stream`` holds the ids the
    configuration and the data roles select now; ``truth`` one label per id of ``dev_ids``
    and label type. ``loader`` is the stored measurement of the loader alone.
    ``pipeline_dev_rows`` are the rows of the store the pipeline wrote for ``dev_ids``, if
    the stream holds the whole dev role.

    Nothing is taken on trust from the stored results: each must have been measured with
    the settings its run has now, on the stream selected now, with this encoder, and all
    of them on one machine from one set of files. A result that fails this would stand in
    the report under a name that means something else, so it is an error.
    """
    if config.baseline not in results:
        raise ValueError(f"the baseline run {config.baseline} has not been measured")
    stream = list(stream)
    if len(stream) != config.images:
        raise ValueError(f"the stream holds {len(stream)} images, not {config.images}")
    digest = store.ids_digest(stream)
    measured = [run for run in config.runs if run.name in results]
    for run in measured:
        reason = stale_reason(results[run.name], config, run, digest, model_id)
        if reason:
            raise ValueError(f"{run.name} was {reason}; measure it again")
        if embeddings[run.name][0] != stream:
            raise ValueError(f"the store of {run.name} holds other images than its result names")
    fingerprints = {run.name: results[run.name]["fingerprint"] for run in measured}
    envs = {run.name: run.env for run in measured}
    if loader is not None:
        if loader.get("settings") != config.loader_settings():
            raise ValueError("the loader alone was measured with other settings")
        if (loader.get("stream_ids_sha256"), loader.get("model_id")) != (digest, model_id):
            raise ValueError("the loader alone was measured on another stream or encoder")
        fingerprints["the loader alone"] = loader["fingerprint"]
        envs["the loader alone"] = "main"
    mixed_series(fingerprints, envs)

    base_rows = embeddings[config.baseline][1]
    row_of = {image_id: row for row, image_id in enumerate(stream)}
    dev_rows = [row_of[i] for i in dev_ids if i in row_of]
    dev_truth = {
        t: [label for i, label in zip(dev_ids, truth[t], strict=True) if i in row_of]
        for t in LABEL_TYPES
    }

    def labels_against(rows: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
        return {
            t: compare_labels(
                t, class_matrices[t][0], class_matrices[t][1], dev_truth[t], rows, reference
            )
            for t in LABEL_TYPES
        }

    runs = []
    for run in measured:
        rows = embeddings[run.name][1]
        comparisons = labels_against(rows[dev_rows], base_rows[dev_rows])
        summary = summarise_run(results[run.name])
        # The description is the configuration's as it reads now; the settings, which
        # decide the numbers, were just checked to be the ones measured.
        summary["run"] = run.model_dump()
        summary["fingerprint"] = dict(results[run.name]["fingerprint"])
        summary["quality"] = {
            "cosine": asdict(cosine_stats(rows, base_rows)),
            "labels": {
                t: {**asdict(c), "accuracy_change_points": c.accuracy_change_points}
                for t, c in comparisons.items()
            },
            "within_budget": worst_accuracy_drop(comparisons) <= ACCURACY_BUDGET_POINTS,
        }
        runs.append(summary)

    environment = results[config.baseline]["environment"]
    codes = sorted(
        {(r["code"]["git_commit"], r["code"]["git_dirty"]) for r in runs},
        key=lambda code: (str(code[0]), bool(code[1])),
    )
    like_pipeline = pipeline_like_run(config, results)
    record: dict[str, Any] = {
        "model_id": model_id,
        "prompt_version": prompt_version,
        "baseline": config.baseline,
        "pipeline_run": like_pipeline,
        "stream_images": len(stream),
        "stream_ids_sha256": digest,
        "warmup_images": config.warmup_images,
        "timed_images": config.timed_images,
        "dev_images": len(dev_rows),
        "measured_on": environment["utc"][:10],
        "environment": environment,
        "code": [{"git_commit": commit, "git_dirty": dirty} for commit, dirty in codes],
        "runs": runs,
        "missing_runs": [run.name for run in config.runs if run.name not in results],
    }
    if loader is not None:
        record["loader"] = list(loader["rows"])
        record["loader_fingerprint"] = dict(loader["fingerprint"])

    # The store the pipeline itself wrote: its dev accuracies are published elsewhere, so
    # reproducing them here checks this comparison code, and its distance to the run with
    # the pipeline's settings checks that the benchmark runs what the pipeline runs.
    if (
        pipeline_dev_rows is not None
        and like_pipeline is not None
        and len(dev_rows) == len(dev_ids)
    ):
        own = labels_against(pipeline_dev_rows, pipeline_dev_rows)
        record["pipeline_store"] = {
            "accuracy": {t: own[t].accuracy for t in LABEL_TYPES},
            "compared_run": like_pipeline,
            "cosine": asdict(
                cosine_stats(embeddings[like_pipeline][1][dev_rows], pipeline_dev_rows)
            ),
        }
    return record


def pipeline_like_run(config: BenchConfig, measured: Mapping[str, Any]) -> str | None:
    """The measured rung with the extraction's own settings, if there is one."""
    defaults = EmbedConfig(encoder=ModelSpec(name="any", pretrained="any", resize_mode="longest"))
    as_pipeline = ("torch", defaults.precision, defaults.batch_size, defaults.workers, None)
    for run in config.runs:
        settings = (run.backend, run.precision, run.batch_size, run.workers, run.compile)
        if run.name in measured and not run.control and run.env == "main":
            if settings == as_pipeline:
                return run.name
    return None


def write_reports(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    spec = ModelSpec(**yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"])
    version = yaml.safe_load(args.labeling.read_text(encoding="utf-8"))["frozen_prompts"]
    prompt_set = load_prompt_set(args.prompts_dir / f"{version}.yaml")
    text_path = textstore.text_store_path(args.text_root, spec.text_slug, version)
    matrices = {
        t: textstore.read_class_matrix(text_path, prompt_set, t, spec.text_model_id)
        for t in LABEL_TYPES
    }
    labels = splits.load_labels("image_labels", "dev")
    dev_ids = labels["image_id"].to_pylist()
    truth = {t: labels[t].to_pylist() for t in LABEL_TYPES}
    # The stream as the data roles and the configuration select it now, not as a stored
    # result remembers it.
    stream = stream_ids(splits.load_ids("dev"), splits.load_ids("probe_train"), config.images)

    results = {}
    embeddings = {}
    for run in config.runs:
        result = load_result(args.out, run.name)
        if result is not None:
            results[run.name] = result
            embeddings[run.name] = store.load(args.out / run.name / "store", model_id=spec.model_id)
    loader_path = args.out / "loader.json"
    loader = json.loads(loader_path.read_text(encoding="utf-8")) if loader_path.is_file() else None
    pipeline_dir = args.embeddings_root / spec.slug / "dev"
    pipeline_rows = (
        store.load(pipeline_dir, dev_ids, model_id=spec.model_id)[1]
        if pipeline_dir.is_dir()
        else None
    )
    try:
        record = build_record(
            config,
            results,
            embeddings,
            stream,
            dev_ids,
            truth,
            matrices,
            model_id=spec.model_id,
            prompt_version=version,
            loader=loader,
            pipeline_dev_rows=pipeline_rows,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    _write(args.reports / "throughput.json", json.dumps(record, indent=2, sort_keys=True) + "\n")
    _write(args.reports / "throughput.md", render(record))
    print(f"{len(record['runs'])} runs -> {args.reports / 'throughput.md'}")
