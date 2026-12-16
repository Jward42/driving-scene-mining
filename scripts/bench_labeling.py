"""Time zero-shot labeling of one role from its stored embeddings, on the CPU.

Not a pipeline stage: timings differ from run to run, so the report is written when this
script is run by hand and states the conditions it was measured under. No label is read and
no prediction is stored; only the time is kept.

Usage:
    uv run python scripts/bench_labeling.py --role probe_train
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

#: Roles whose images may be labeled here. The test role is left out on purpose: nothing
#: is to be computed from it before its one evaluation.
OPEN_ROLES = ("probe_train", "dev")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def measure(args: argparse.Namespace) -> dict[str, object]:
    """Run the labeling ``args.repeats`` times in this process and return the timings."""
    # Imported here: the thread limits above must be in the environment before numpy loads.
    import numpy as np
    import yaml

    from dsm.data import splits
    from dsm.embed import store
    from dsm.embed.spec import ModelSpec
    from dsm.label import textstore
    from dsm.label.prompts import LABEL_TYPES, load_prompt_set
    from dsm.label.zeroshot import predict, similarities

    spec = ModelSpec(**yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"])
    version = yaml.safe_load(args.labeling.read_text(encoding="utf-8"))["frozen_prompts"]
    prompt_set = load_prompt_set(args.prompts_dir / f"{version}.yaml")
    store_dir = args.embeddings_root / spec.slug / args.role
    text_path = textstore.text_store_path(args.text_root, spec.text_slug, version)

    expected_ids = splits.load_ids(args.role)
    rounds = []
    checksum = None
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        # The directory name is not evidence of what the store holds: the encoder is checked
        # while loading, the images against the role's list right after the clock stops.
        ids, images = store.load(store_dir, model_id=spec.model_id)
        t1 = time.perf_counter()
        matrices = {
            t: textstore.read_class_matrix(text_path, prompt_set, t, spec.text_model_id)[1]
            for t in LABEL_TYPES
        }
        t2 = time.perf_counter()
        predicted = [predict(similarities(images, matrices[t])) for t in LABEL_TYPES]
        t3 = time.perf_counter()
        rounds.append({"load": t1 - t0, "prompts": t2 - t1, "score": t3 - t2, "total": t3 - t0})
        if ids != expected_ids:
            raise SystemExit(f"{store_dir} does not hold the images of the {args.role} role")
        # Every round must have produced the same labels, or the timings are not comparable.
        digest = hashlib.sha256(np.stack(predicted).astype(np.int64).tobytes()).hexdigest()
        if checksum not in (None, digest):
            raise RuntimeError("two repeats of the same labeling produced different labels")
        checksum = digest
    return {
        "threads": args.threads,
        "n_images": len(ids),
        "dim": int(images.shape[1]),
        "n_classes": {t: int(matrices[t].shape[0]) for t in LABEL_TYPES},
        "model_id": spec.model_id,
        "prompt_version": version,
        "numpy": np.__version__,
        "labels_sha256": checksum,
        "rounds": rounds,
    }


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown CPU"


def render(results: list[dict[str, object]], role: str, repeats: int, load: float) -> str:
    first = results[0]
    n = int(first["n_images"])  # type: ignore[call-overload]
    lines = [
        "# Labeling speed on the CPU",
        "",
        f"Zero-shot labeling of the `{role}` role ({n:,} images) from stored embeddings "
        f"(`{first['model_id']}`, {first['dim']} numbers per image) with prompt set "
        f"`{first['prompt_version']}`: three label types with "
        f"{', '.join(str(v) for v in first['n_classes'].values())} classes.",  # type: ignore[attr-defined]
        "The embeddings of the images and of the prompts already exist; no GPU is used, no "
        "label is read and no prediction is stored. Starting the process and importing the "
        "libraries is not timed.",
        "",
        f"Measured on {time.strftime('%Y-%m-%d')}. CPU: {cpu_model()}, "
        f"{os.cpu_count()} logical cores; numpy {first['numpy']}. Each row is "
        f"{repeats} repeats in one process; the table gives the median and, in brackets, "
        f"the fastest and slowest repeat. The one-minute load average before the first "
        f"run was {load:.1f}, so other work on the machine may be included.",
        "",
        "| BLAS threads | read embeddings (s) | read prompts (s) | score and pick (s) | "
        "total (s) | images/s, scoring only | images/s, total |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    def cell(values: list[float], digits: int) -> str:
        return (
            f"{statistics.median(values):.{digits}f} "
            f"({min(values):.{digits}f} to {max(values):.{digits}f})"
        )

    for result in results:
        rounds: list[dict[str, float]] = result["rounds"]  # type: ignore[assignment]
        score = statistics.median(r["score"] for r in rounds)
        total = statistics.median(r["total"] for r in rounds)
        lines.append(
            f"| {result['threads'] or 'library default'} "
            f"| {cell([r['load'] for r in rounds], 3)} "
            f"| {cell([r['prompts'] for r in rounds], 3)} "
            f"| {cell([r['score'] for r in rounds], 4)} "
            f"| {cell([r['total'] for r in rounds], 3)} "
            f"| {n / score:,.0f} | {n / total:,.0f} |"
        )
    lines += [
        "",
        "`read embeddings` includes checking every shard file against its recorded SHA-256 "
        "and decoding the Parquet files; whether the files were already in the operating "
        "system's cache was not controlled. "
        "`score and pick` is one matrix product per label type and taking the largest "
        "entry per image. Rates are computed from the medians. Within a row every repeat "
        "produced the same labels for every image; across the rows the labels are "
        + ("the same." if len({r["labels_sha256"] for r in results}) == 1 else "not all the same."),
        "",
        "What this shows: once the embeddings of the images and of a prompt set exist, "
        "labeling this role takes the time in the `total` column on a CPU, most of it spent "
        "reading and verifying files. What it does not show: the cost of producing the "
        "image embeddings, which needs the GPU and is far larger; the cost of embedding a "
        "new prompt set, which needs the text encoder; writing the labels somewhere; and "
        "how this behaves for a store that does not fit in memory.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--role", default="probe_train", choices=OPEN_ROLES)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--encoder", type=Path, default=Path("configs/embed.yaml"))
    parser.add_argument("--labeling", type=Path, default=Path("configs/labeling.yaml"))
    parser.add_argument("--prompts-dir", type=Path, default=Path("configs/prompts"))
    parser.add_argument("--embeddings-root", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--text-root", type=Path, default=Path("artifacts/text_embeddings"))
    parser.add_argument("--report", type=Path, default=Path("reports/labeling_speed.md"))
    parser.add_argument("--threads", type=int, help=argparse.SUPPRESS)  # set by the parent run
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        print(json.dumps(measure(args)))
        return

    load = os.getloadavg()[0]
    results = []
    for threads in (1, None):
        # One process per thread setting: a BLAS library reads its limit when it is loaded.
        env = dict(os.environ)
        for name in THREAD_VARIABLES:
            env.pop(name, None)
            if threads is not None:
                env[name] = str(threads)
        command = [sys.executable, __file__, "--worker", "--role", args.role]
        command += ["--repeats", str(args.repeats), "--encoder", str(args.encoder)]
        command += ["--labeling", str(args.labeling), "--prompts-dir", str(args.prompts_dir)]
        command += ["--embeddings-root", str(args.embeddings_root)]
        command += ["--text-root", str(args.text_root)]
        if threads is not None:
            command += ["--threads", str(threads)]
        out = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
        results.append(json.loads(out.stdout.strip().splitlines()[-1]))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render(results, args.role, args.repeats, load), encoding="utf-8")
    print(args.report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
