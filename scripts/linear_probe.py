"""Fit linear probes on the training-pool embeddings and score them on the dev role.

Needs the embeddings of both roles for the selected encoder (scripts/embed_images.py) and
the embeddings of the frozen prompts (scripts/embed_prompts.py) for the zero-shot row.
Runs on a CPU. The evaluation result of every finished probe is kept under --cache-root
and reused by the next run if procedure, settings and arrays are the same.

Usage:
    uv run python scripts/linear_probe.py
"""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version as installed
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from dsm.data import splits, training
from dsm.embed import store
from dsm.embed.spec import ModelSpec
from dsm.eval import metrics
from dsm.label import probe, probe_report, textstore
from dsm.label.prompts import LABEL_TYPES, UNDEFINED, load_prompt_set, scoreable_classes
from dsm.label.zeroshot import predict, similarities

TRAIN_ROLE = "probe_train"
EVAL_ROLE = "dev"  # the test role is evaluated once, later, with everything frozen


def labeled(role: str, store_dir: Path, spec: ModelSpec) -> tuple[np.ndarray, dict[str, list[str]]]:
    """Embeddings of a role and its labels per label type, row-aligned."""
    # The directory name is not evidence: a store of another encoder or resize mode has the
    # same ids and the same width.
    ids, embeddings = store.load(store_dir, model_id=spec.model_id)
    table = splits.load_labels("image_labels", role)
    if table["image_id"].to_pylist() != ids:
        raise SystemExit(f"{store_dir} and the {role} labels list different images")
    if role == TRAIN_ROLE:
        keep = np.array([training.eligible(i) for i in ids])
        embeddings, table = embeddings[keep], table.filter(keep)
    return embeddings, {t: table[t].to_pylist() for t in LABEL_TYPES}


def defined(
    embeddings: np.ndarray, labels: list[str], classes: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Drop images whose ground truth is ``undefined`` and encode the rest."""
    keep = np.array([label != UNDEFINED for label in labels], dtype=bool)
    y = metrics.encode([label for label in labels if label != UNDEFINED], classes)
    return embeddings[keep], y


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--encoder", type=Path, default=Path("configs/embed.yaml"))
    parser.add_argument("--labeling", type=Path, default=Path("configs/labeling.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/probe.yaml"))
    parser.add_argument("--prompts-dir", type=Path, default=Path("configs/prompts"))
    parser.add_argument("--embeddings-root", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--text-root", type=Path, default=Path("artifacts/text_embeddings"))
    parser.add_argument("--cache-root", type=Path, default=Path("artifacts/probe"))
    parser.add_argument("--report", type=Path, default=Path("reports/linear_probe.md"))
    parser.add_argument("--metrics", type=Path, default=Path("reports/linear_probe.json"))
    parser.add_argument("--units", type=Path, default=Path("reports/linear_probe_units.json"))
    parser.add_argument(
        "--threads", type=int, help="threads of the numeric libraries, instead of the config's"
    )
    parser.add_argument(
        "--no-comparison",
        action="store_true",
        help="leave the config's reference run aside, e.g. while making that reference",
    )
    args = parser.parse_args(argv)

    spec = ModelSpec(**yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"])
    version = yaml.safe_load(args.labeling.read_text(encoding="utf-8"))["frozen_prompts"]
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config = probe.ProbeConfig(
        budgets=tuple(raw["budgets"]),
        seeds=raw["seeds"],
        alphas=tuple(float(a) for a in raw["alphas"]),
        folds=raw["folds"],
        tol=float(raw["tolerance"]),
        threads=args.threads or raw["threads"],
    )
    # Read before anything is fitted: a missing or malformed reference should not cost a run.
    reference = None
    if "sensitivity" in raw and not args.no_comparison:
        reference = probe.run_from_record(
            json.loads(Path(raw["sensitivity"]["units"]).read_text(encoding="utf-8"))
        )
    train_dir = args.embeddings_root / spec.slug / TRAIN_ROLE
    eval_dir = args.embeddings_root / spec.slug / EVAL_ROLE
    x_train, train_labels = labeled(TRAIN_ROLE, train_dir, spec)
    x_eval, eval_labels = labeled(EVAL_ROLE, eval_dir, spec)

    prompt_set = load_prompt_set(args.prompts_dir / f"{version}.yaml")
    text_path = textstore.text_store_path(args.text_root, spec.text_slug, version)
    classes = {t: list(scoreable_classes(t)) for t in LABEL_TYPES}
    data = {}
    zero_shot = {}
    for t in LABEL_TYPES:
        train = defined(x_train, train_labels[t], classes[t])
        evaluation = defined(x_eval, eval_labels[t], classes[t])
        data[t] = (len(classes[t]), train, evaluation)
        stored_classes, matrix = textstore.read_class_matrix(
            text_path, prompt_set, t, spec.text_model_id
        )
        assert stored_classes == classes[t]
        zero_shot[t] = metrics.confusion_matrix(
            evaluation[1], predict(similarities(evaluation[0], matrix)), len(classes[t])
        )

    planned = probe.units(config, LABEL_TYPES)
    computed = 0
    with tqdm(total=len(planned), unit="probe", desc="linear probes") as bar:

        def on_unit(was_computed: bool) -> None:
            nonlocal computed
            computed += was_computed
            bar.update(1)

        run = probe.run_all(data, config, args.cache_root / spec.slug, on_unit=on_unit)
    results = run.results

    for path in (args.report, args.metrics, args.units):
        path.parent.mkdir(parents=True, exist_ok=True)
    comparison = None if reference is None else probe_report.compare(run, reference)
    environment = (
        "This run used "
        + ", ".join(f"{name} {installed(name)}" for name in probe.LIBRARIES)
        + " and these thread pools: "
        + "; ".join(run.identity["conditions"])  # type: ignore[arg-type]
        + "."
    )
    args.report.write_text(
        probe_report.render(
            results,
            classes,
            probe_report.ZeroShotReference(version, zero_shot),
            config,
            spec.model_id,
            TRAIN_ROLE,
            EVAL_ROLE,
            {t: int(data[t][2][1].size) for t in LABEL_TYPES},
            notes=[*raw.get("notes", []), environment],
            comparison=comparison,
        ),
        encoding="utf-8",
    )
    args.metrics.write_text(
        json.dumps(probe_report.summarise(results), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    args.units.write_text(
        json.dumps(probe.run_record(run), indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"{len(results)} probes ({computed} computed, {len(results) - computed} reused) "
        f"-> {args.report}, {args.metrics}, {args.units}"
    )


if __name__ == "__main__":
    main()
