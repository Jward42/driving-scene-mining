"""Score the fine-tuned models on one role with the zero-shot classifier of the pipeline.

For every trained model: load the adapters, merge them into the weights of the image
tower, embed the images of the role, and score the embeddings against the class vectors
of the frozen prompt set with the code that scores the frozen pipeline.

`--role dev` comes first. It also embeds the images with the untouched encoder and
requires the macro F1 of that to equal the committed evaluation of the frozen pipeline
(reports/final_dev.json): if the two differ, this script measures something else than
the pipeline does and its numbers could not be compared with the pipeline's.

`--role test` reads the test labels. It runs once, for all models together, and only
after the dev run of the same adapters; it refuses to run a second time.

Usage:
    uv run python scripts/eval_lora.py --config configs/lora.l1.yaml --role dev
    uv run python scripts/eval_lora.py --config configs/lora.l1.yaml --role test --unlock-test
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors.torch import load

from dsm import runinfo
from dsm.data import folds, splits
from dsm.embed.encoder import OpenClipEncoder
from dsm.embed.spec import ModelSpec
from dsm.finetune import config as finetune_config
from dsm.finetune import evaluate, lora, records
from dsm.label import textstore
from dsm.label.prompts import LABEL_TYPES, load_prompt_set

IMAGES = Path("data/raw/bdd100k/images/100k")
MODELS = records.MODELS
#: Largest difference in macro F1 the check against the committed evaluation lets pass.
#: Embeddings computed again differ in the last bits; a different measure differs by more.
TOLERANCE = 1e-3


def report_paths(role: str) -> tuple[Path, Path]:
    return Path(f"reports/lora_{role}.md"), Path(f"reports/lora_{role}.json")


def baselines(final: dict[str, Any]) -> dict[str, dict[str, float]]:
    rows = {
        "zero-shot, frozen pipeline": {
            t: final["labels"][t]["zero_shot"]["macro_f1"] for t in LABEL_TYPES
        }
    }
    if final.get("probes"):
        rows["linear probe on all labels of the training pool"] = {
            t: final["probes"][t]["all"]["macro_f1_mean"] for t in LABEL_TYPES
        }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--role", choices=["dev", "test"], required=True)
    parser.add_argument("--unlock-test", action="store_true")
    parser.add_argument("--encoder", type=Path, default=Path("configs/embed.yaml"))
    parser.add_argument("--text-root", type=Path, default=Path("artifacts/text_embeddings"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    cfg = finetune_config.load(args.config)
    role = args.role
    report_md, report_json = report_paths(role)
    runs = [(arm, seed) for arm in finetune_config.ARMS for seed in cfg.seeds]
    if role == "test":
        if not args.unlock_test:
            raise SystemExit("the test role requires --unlock-test")
        records.check_available(report_json)

    spec = ModelSpec(**yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"])
    prompt_set = load_prompt_set(Path("configs/prompts") / f"{cfg.prompts}.yaml")
    text_path = textstore.text_store_path(args.text_root, spec.text_slug, cfg.prompts)
    fit_ids = folds.split(splits.load_ids(folds.ROLE))["fit"]
    inputs = {
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "fit_sha256": splits.checksum(fit_ids),
        "text_sha256": hashlib.sha256(text_path.read_bytes()).hexdigest(),
    }
    trainings, payloads, adapters = {}, {}, {}
    for arm, seed in runs:
        name = finetune_config.run_name(arm, seed)
        record, payload = records.load_adapter(
            MODELS / cfg.version / name,
            {
                **inputs,
                "arm": arm,
                "seed": seed,
                "encoder": spec.model_id,
                "real_images": len(fit_ids),
                "steps": cfg.steps,
            },
        )
        trainings[(arm, seed)] = record
        payloads[name] = payload
        adapters[name] = hashlib.sha256(payload).hexdigest()
    synth_runs = {trainings[("real+synth", seed)].get("synth_sha256") for seed in cfg.seeds}
    if len(synth_runs) != 1 or None in synth_runs:
        raise SystemExit("synthetic training runs must share one verified check")
    inputs.update(encoder=spec.model_id, synth_sha256=synth_runs.pop())
    if role == "test":
        records.require_dev(report_paths("dev")[1], adapters, inputs)
    matrices = {
        t: textstore.read_class_matrix(text_path, prompt_set, t, spec.text_model_id)
        for t in LABEL_TYPES
    }
    final = json.loads(Path(f"reports/final_{role}.json").read_text(encoding="utf-8"))
    if final["prompts"] != cfg.prompts or final["encoder"] != spec.model_id:
        raise SystemExit(f"reports/final_{role}.json is about another encoder or prompt set")

    pool = splits.load_labels("image_labels", folds.ROLE).select(["image_id", *LABEL_TYPES])
    fit = set(fit_ids)
    reference = {
        t: [
            v
            for i, v in zip(pool["image_id"].to_pylist(), pool[t].to_pylist(), strict=True)
            if i in fit
        ]
        for t in LABEL_TYPES
    }
    # Image ids are not protected (dsm.data.splits); every model embeds the images before
    # any label of the role is read, so a failure on the GPU cannot spend the read.
    ids = splits.load_ids(role)
    paths = [IMAGES / splits.ROLE_TO_OFFICIAL[role] / f"{i}.jpg" for i in ids]

    def embed_with(adapter: bytes | None) -> Any:
        encoder = OpenClipEncoder(spec, device="cuda", precision="fp16")
        if adapter is not None:
            lora.attach(lora.image_tower(encoder), rank=cfg.rank, alpha=cfg.alpha, seed=0)
            lora.load(lora.image_tower(encoder), load(adapter))
            lora.merge(lora.image_tower(encoder))
        out = evaluate.embed(encoder, paths, batch_size=args.batch_size, workers=args.workers)
        del encoder
        gc.collect()
        torch.cuda.empty_cache()
        return out

    untouched = embed_with(None) if role == "dev" else None
    embedded = {}
    for arm, seed in runs:
        name = finetune_config.run_name(arm, seed)
        embedded[(arm, seed)] = embed_with(payloads[name])
        print(f"embedded {len(ids):,} images with {name}", flush=True)

    # The one place the labels of the role are read. For the test role this is the read
    # that the access log records.
    info = runinfo.collect()
    if role == "test":
        records.claim_test(
            report_json,
            {
                "purpose": records.PURPOSE,
                "inputs": inputs,
                "adapters": adapters,
                "run": info,
            },
        )
    labels = splits.load_labels(
        "image_labels",
        role,
        unlock_test=role == "test",
        purpose=records.PURPOSE if role == "test" else None,
    ).select(["image_id", *LABEL_TYPES])
    row_of = {image_id: n for n, image_id in enumerate(labels["image_id"].to_pylist())}
    if set(row_of) != set(ids):
        raise SystemExit("the labels are not those of the embedded images")
    truth = {t: [labels[t][row_of[i]].as_py() for i in ids] for t in LABEL_TYPES}

    ruler: dict[str, Any] | None = None
    if untouched is not None:
        again = evaluate.score(untouched, truth, matrices, reference)
        differences = {
            t: again[t]["macro_f1"] - final["labels"][t]["zero_shot"]["macro_f1"]
            for t in LABEL_TYPES
        }
        ruler = {
            "macro_f1_here": {t: again[t]["macro_f1"] for t in LABEL_TYPES},
            "macro_f1_committed": {
                t: final["labels"][t]["zero_shot"]["macro_f1"] for t in LABEL_TYPES
            },
            "tolerance": TOLERANCE,
            "passed": all(abs(d) <= TOLERANCE for d in differences.values()),
        }
        print(f"untouched encoder against the committed evaluation: {json.dumps(differences)}")
        if not ruler["passed"]:
            raise SystemExit("this script does not reproduce the committed zero-shot numbers")

    scored = []
    for arm, seed in runs:
        scores = evaluate.score(embedded[(arm, seed)], truth, matrices, reference)
        scored.append({"arm": arm, "seed": seed, "scores": scores})
        name = finetune_config.run_name(arm, seed)
        print(name, {t: round(scores[t]["macro_f1"], 4) for t in LABEL_TYPES}, flush=True)

    comparison = evaluate.compare(scored)
    record = {
        "role": role,
        "config": str(args.config),
        "encoder": spec.model_id,
        "prompts": cfg.prompts,
        "images": len(ids),
        "adapters": adapters,
        "inputs": inputs,
        "ruler": ruler,
        "baselines": baselines(final),
        "comparison": comparison,
        "runs": scored,
        "training": {
            finetune_config.run_name(arm, seed): {
                key: trainings[(arm, seed)][key]
                for key in ("real_images", "synthetic_images", "synthetic_draws", "draws", "steps")
            }
            for arm, seed in runs
        },
        "run": info,
    }
    payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
    records.publish(report_md, evaluate.render_report(record))
    records.publish(report_json, payload)
    print(f"wrote {report_md}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from exc
