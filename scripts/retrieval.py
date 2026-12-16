"""Score text queries for rare scenes against the dataset's labels.

Needs the embeddings of the dev role and of the training pool for the selected encoder
(scripts/embed_images.py) and the embeddings of the query sentences
(scripts/embed_queries.py). Nothing is fitted, so the two roles are simply two pools of
different size. Runs on a CPU. The test role is not read.

Usage:
    uv run python scripts/retrieval.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

from dsm.data import splits
from dsm.embed import store as image_store
from dsm.embed.spec import ModelSpec
from dsm.retrieval import evaluate, figure, report, store
from dsm.retrieval.queries import digest, load_query_set

#: The pools, smallest first. The test role is evaluated once, later, with everything frozen.
ROLES = ("dev", "probe_train")
FIGURE_K = 50


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--encoder", type=Path, default=Path("configs/embed.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/retrieval.yaml"))
    parser.add_argument("--queries-dir", type=Path, default=Path("configs/queries"))
    parser.add_argument("--embeddings-root", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--text-root", type=Path, default=Path("artifacts/text_embeddings"))
    parser.add_argument("--report", type=Path, default=Path("reports/retrieval.md"))
    parser.add_argument("--metrics", type=Path, default=Path("reports/retrieval.json"))
    parser.add_argument("--figure", type=Path, default=Path("reports/figures/retrieval.png"))
    args = parser.parse_args(argv)

    spec = ModelSpec(**yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"])
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = evaluate.Settings(
        ks=tuple(int(k) for k in raw["ks"]),
        min_relevant=int(raw["min_relevant"]),
        resamples=int(raw["bootstrap"]["resamples"]),
        level=float(raw["bootstrap"]["level"]),
        seed=int(raw["seed"]),
        subset_draws=int(raw["subsets"]["draws"]),
    )
    if FIGURE_K not in settings.ks:
        raise SystemExit(f"{args.config} must list k = {FIGURE_K}, which the figure shows")
    query_set = load_query_set(args.queries_dir / f"{raw['queries']}.yaml")
    # A scored set is frozen: the config pins what it defined before the first score.
    if digest(query_set) != raw["queries_sha256"]:
        raise SystemExit(
            f"query set {query_set.version} is not the one {args.config} pins "
            f"({digest(query_set)}); a changed set needs a new version"
        )
    query_matrix = store.read_query_matrix(
        store.query_store_path(args.text_root, spec.text_slug, query_set.version),
        query_set,
        spec.text_model_id,
    )

    results, sizes = {}, {}
    for role in ROLES:
        store_dir = args.embeddings_root / spec.slug / role
        ids, images = image_store.load(store_dir, model_id=spec.model_id)
        table = splits.load_labels("image_labels", role)
        # A directory name is not evidence that the store lists the images of the table.
        if table["image_id"].to_pylist() != ids:
            raise SystemExit(f"{store_dir} and the {role} labels list different images")
        # Every pool after the first is also scored in random parts of the first one's size.
        subset_sizes = (
            {r.query.id: r.scores.n for r in results[ROLES[0]]} if role != ROLES[0] else None
        )
        results[role] = evaluate.run(query_set, query_matrix, images, table, settings, subset_sizes)
        sizes[role] = table.num_rows

    figure.retrieval_figure(
        {f"{role} ({sizes[role]:,} images)": r for role, r in results.items()},
        args.figure,
        title=f"Relevant images in the pool and among the first {FIGURE_K} results",
        k=FIGURE_K,
    )
    for path in (args.report, args.metrics):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        report.render(
            results,
            settings,
            model_id=spec.model_id,
            query_set=query_set,
            digest=digest(query_set),
            sized_like={role: ROLES[0] for role in ROLES[1:]},
            figure=Path(os.path.relpath(args.figure, args.report.parent)).as_posix(),
            figure_k=FIGURE_K,
            notes=raw.get("notes", []),
        ),
        encoding="utf-8",
    )
    args.metrics.write_text(
        json.dumps(
            report.summarise(
                results,
                settings,
                model_id=spec.model_id,
                query_set=query_set,
                digest=digest(query_set),
            ),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{len(query_set.queries)} queries, {len(ROLES)} pools -> {args.report}")


if __name__ == "__main__":
    main()
