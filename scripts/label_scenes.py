"""Write the automatic scene labels of one set of images as a table.

One row per image and label type: the zero-shot label, its confidence under the fitted
scale, and whether the acceptance rule of configs/catalog.yaml takes it without review.
Everything applied here was fixed by earlier steps; nothing is fitted. The images are those
of an open BDD100K role. The test role is not offered: a table of its labels would invite
another look at it.

Usage:
    uv run python scripts/label_scenes.py --images dev
    uv run python scripts/label_scenes.py --images probe_train
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from dsm.catalog import settings
from dsm.catalog.semantics import LabelType, label_images
from dsm.data import splits
from dsm.embed import store
from dsm.embed.spec import ModelSpec
from dsm.final import frozen
from dsm.label import textstore
from dsm.label.prompts import LABEL_TYPES, load_prompt_set, scoreable_classes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--images", required=True, choices=[*splits.OPEN_ROLES])
    parser.add_argument("--encoder", type=Path, default=Path("configs/embed.yaml"))
    parser.add_argument("--labeling", type=Path, default=Path("configs/labeling.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/catalog.yaml"))
    parser.add_argument("--prompts-dir", type=Path, default=Path("configs/prompts"))
    parser.add_argument("--embeddings-root", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--text-root", type=Path, default=Path("artifacts/text_embeddings"))
    parser.add_argument("--calibration", type=Path, default=Path("reports/calibration.json"))
    parser.add_argument(
        "--triage",
        type=Path,
        nargs="+",
        default=[Path("reports/triage.json"), Path("reports/triage_pool.json")],
    )
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/semantics"))
    args = parser.parse_args(argv)

    spec = ModelSpec(**yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"])
    version = yaml.safe_load(args.labeling.read_text(encoding="utf-8"))["frozen_prompts"]
    try:
        config = settings.load(args.config)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    rules = {t: config.for_label(t) for t in LABEL_TYPES}
    classes = {t: list(scoreable_classes(t)) for t in LABEL_TYPES}
    try:
        given = frozen.load(
            json.loads(args.calibration.read_text(encoding="utf-8")),
            [json.loads(path.read_text(encoding="utf-8")) for path in args.triage],
            classes,
            model_id=spec.model_id,
            prompts=version,
        )
        policies = {
            t: given.thresholds[rule.chosen_on].policies[t][(rule.target, rule.rule)]
            for t, rule in rules.items()
        }
    except (ValueError, KeyError) as error:
        raise SystemExit(f"the frozen records do not hold the configured rule: {error}") from error

    source = settings.BDD_SOURCE.format(role=args.images)
    ids, embeddings = store.load(
        args.embeddings_root / spec.slug / args.images, model_id=spec.model_id
    )
    prompt_set = load_prompt_set(args.prompts_dir / f"{version}.yaml")
    text_path = textstore.text_store_path(args.text_root, spec.text_slug, version)
    label_types = {}
    for t in LABEL_TYPES:
        stored, matrix = textstore.read_class_matrix(text_path, prompt_set, t, spec.text_model_id)
        if stored != classes[t]:
            raise SystemExit(f"{text_path} lists other {t} classes than the label tables")
        label_types[t] = LabelType(classes[t], matrix, given.scales[t], policies[t])
    table = label_images(
        ids, embeddings, label_types, model_id=spec.model_id, prompt_version=version
    )
    table = table.replace_schema_metadata(
        {
            "source": source,
            "acceptance": json.dumps(
                {t: rule.as_dict() for t, rule in rules.items()}, sort_keys=True
            ),
            "scales": json.dumps(given.scales, sort_keys=True),
            # The thresholds that were applied, per class in the order of the label tables;
            # null where no label of the class is accepted. The name of a rule does not say
            # which numbers it stood for when the labels were written.
            "thresholds": json.dumps(
                {
                    t: [None if math.isinf(x) else x for x in policies[t].thresholds]
                    for t in LABEL_TYPES
                },
                sort_keys=True,
            ),
        }
    )
    out = args.out_dir / (source.replace("/", "-") + ".parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    try:
        pq.write_table(table, tmp)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    accepted = sum(table["auto_accepted"].to_pylist())
    print(
        f"{source}: {len(ids):,} images, {table.num_rows:,} labels, {accepted:,} accepted -> {out}"
    )


if __name__ == "__main__":
    main()
