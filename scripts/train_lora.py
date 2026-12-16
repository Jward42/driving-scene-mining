"""Fine-tune the image tower with low-rank adapters, one model per arm and seed.

Trains on the `fit` fold of the training pool; the arm `real+synth` adds the synthetic
frames that passed their check. The text tower is not touched: the classifier is the class
vectors of the frozen prompt set. Neither the dev nor the test role is read here. The loss
on part of the validation fold is logged, to see that training does what it should.

Resume skips a model only after checking its training inputs and adapter checksum.

Usage:
    uv run python scripts/train_lora.py --config configs/lora.l1.yaml             # all six
    uv run python scripts/train_lora.py --config configs/lora.l1.yaml --arm real --seed 0
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset

from dsm import runinfo, tracking
from dsm.data import folds, splits
from dsm.embed.encoder import OpenClipEncoder, Preprocess
from dsm.embed.spec import ModelSpec
from dsm.finetune import config as finetune_config
from dsm.finetune import evaluate, lora, records
from dsm.finetune.loss import IGNORE, focal_loss
from dsm.finetune.sampling import ClassSampler
from dsm.label import textstore
from dsm.label.prompts import LABEL_TYPES, load_prompt_set
from dsm.locking import exclusive_lock
from dsm.synth import cache, recipe

IMAGES = Path("data/raw/bdd100k/images/100k")
SYNTH = cache.ROOT
OUT = records.MODELS
COLUMNS = ["image_id", *LABEL_TYPES]


class TrainImages(Dataset[tuple[torch.Tensor, int]]):
    """Decode, augment and preprocess; returns the image and its index among the examples."""

    def __init__(self, paths: Sequence[Path], preprocess: Preprocess, flip: bool, min_area: float):
        self._paths, self._preprocess = list(paths), preprocess
        self._flip, self._min_area = flip, min_area

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self._paths[index]) as opened:
            image = opened.convert("RGB")
        # A crop of the same aspect ratio that keeps at least `min_area` of the frame.
        side = float(torch.empty(1).uniform_(self._min_area, 1.0).sqrt())
        width, height = round(image.width * side), round(image.height * side)
        left = int(torch.randint(0, image.width - width + 1, (1,)))
        top = int(torch.randint(0, image.height - height + 1, (1,)))
        image = image.crop((left, top, left + width, top + height))
        if self._flip and bool(torch.rand(1) < 0.5):
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return self._preprocess(image), index


def targets(
    examples: Sequence[dict[str, str]], classes: dict[str, list[str]]
) -> dict[str, torch.Tensor]:
    """label type -> class index per example, IGNORE where the label is not a class."""
    return {
        label_type: torch.tensor(
            [names.index(ex[label_type]) if ex[label_type] in names else IGNORE for ex in examples]
        )
        for label_type, names in classes.items()
    }


def validation_subset(ids: Sequence[str], n: int) -> list[str]:
    """The same ``n`` validation images for every run: those with the smallest id hashes."""
    return sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())[:n]


def train_one(
    cfg: finetune_config.Config,
    spec: ModelSpec,
    arm: str,
    seed: int,
    out: Path,
    data: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    real, synthetic = data["real"], (data["synthetic"] if arm == "real+synth" else [])
    examples = [*real, *synthetic]
    sampler = ClassSampler(
        [ex["labels"] for ex in real],
        [ex["labels"] for ex in synthetic],
        power=cfg.class_power,
        synthetic_cap=cfg.synthetic_cap,
    )
    steps = args.steps or cfg.steps
    order, _ = sampler.draw(np.random.default_rng(seed), steps * cfg.batch_size)

    torch.manual_seed(seed)
    encoder = OpenClipEncoder(spec, device="cuda", precision="fp16")
    tower = lora.image_tower(encoder)
    layers = lora.attach(tower, rank=cfg.rank, alpha=cfg.alpha, seed=seed)
    trained = lora.parameters(tower)
    optimizer = torch.optim.AdamW(trained, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda")

    classes = {t: list(names) for t, (names, _) in data["matrices"].items()}
    vectors = {t: torch.from_numpy(m).cuda() for t, (_, m) in data["matrices"].items()}
    goal = {t: v.cuda() for t, v in targets([ex["labels"] for ex in examples], classes).items()}

    loader = DataLoader(
        TrainImages(
            [ex["path"] for ex in examples], encoder.preprocess, cfg.flip, cfg.crop_min_area
        ),
        batch_size=cfg.batch_size,
        sampler=order.tolist(),
        num_workers=args.workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(seed),
        persistent_workers=False,
    )

    def loss_of(
        features: torch.Tensor, index: torch.Tensor, goals: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        unit = F.normalize(features.float(), dim=-1)
        return torch.stack(
            [
                focal_loss(cfg.logit_scale * unit @ vectors[t].T, goals[t][index], gamma=cfg.gamma)
                for t in LABEL_TYPES
            ]
        ).sum()

    val = data["validation"]
    val_goal = targets([ex["labels"] for ex in val], classes)
    val_truth = {t: [ex["labels"][t] for ex in val] for t in LABEL_TYPES}

    def validate(step: int) -> dict[str, Any]:
        embeddings = evaluate.embed(
            encoder, [ex["path"] for ex in val], batch_size=256, workers=args.workers
        )
        with torch.no_grad():
            loss = loss_of(
                torch.from_numpy(embeddings).cuda(),
                torch.arange(len(val)).cuda(),
                {t: v.cuda() for t, v in val_goal.items()},
            )
        scores = evaluate.score(embeddings, val_truth, data["matrices"], data["reference"])
        entry = {
            "step": step,
            "loss": float(loss),
            **{f"macro_f1_{t}": scores[t]["macro_f1"] for t in LABEL_TYPES},
        }
        print(f"  [{arm} seed {seed}] validation {json.dumps(entry)}", flush=True)
        return entry

    params = {"arm": arm, "seed": seed, "steps": steps, **cfg.model_dump(mode="json")}
    with tracking.run("lora", out.name, params) as mlflow:
        history = [validate(0)]
        losses: list[float] = []
        running: list[float] = []
        started = time.monotonic()
        for step, (images, index) in enumerate(loader):
            for group in optimizer.param_groups:
                group["lr"] = (
                    cfg.learning_rate_at(step) if steps == cfg.steps else cfg.learning_rate
                )
            with torch.autocast("cuda", dtype=torch.float16):
                features = tower(images.cuda(non_blocking=True))
            loss = loss_of(features, index.cuda(), goal)
            if not torch.isfinite(loss):
                raise SystemExit(f"the loss is {loss.item()} at step {step}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running.append(loss.detach().item())
            if (step + 1) % 50 == 0:
                losses.append(float(np.mean(running)))
                running = []
                rate = (step + 1) * cfg.batch_size / (time.monotonic() - started)
                print(
                    f"  [{arm} seed {seed}] step {step + 1}/{steps} "
                    f"loss {losses[-1]:.4f} ({rate:.0f} images/s)",
                    flush=True,
                )
                mlflow.log_metric("train_loss", losses[-1], step=step + 1)
            if (step + 1) % cfg.validation_every == 0 or step + 1 == steps:
                history.append(validate(step + 1))
                for key, value in history[-1].items():
                    if key != "step":
                        mlflow.log_metric(f"val_{key}", value, step=step + 1)
        seconds = time.monotonic() - started

    out.mkdir(parents=True, exist_ok=True)
    adapter = out / "adapter.safetensors"
    save_file(lora.state(tower), str(adapter))
    record = {
        "arm": arm,
        "seed": seed,
        "config": cfg.model_dump(mode="json"),
        **data["inputs"],
        "synth_sha256": data["synth_sha256"] if arm == "real+synth" else None,
        "encoder": spec.model_id,
        "steps": steps,
        "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
        "adapted_layers": layers,
        "trained_parameters": sum(p.numel() for p in trained),
        "real_images": len(real),
        "synthetic_images": len(synthetic),
        "class_probabilities": sampler.class_probabilities(),
        "synthetic_share": {
            t: {name: sampler.synthetic_share(t, name) for name in probs}
            for t, probs in sampler.class_probabilities().items()
        },
        "synthetic_draws": int((order >= len(real)).sum()),
        "draws": int(order.size),
        "train_loss_per_50_steps": losses,
        "validation": history,
        "seconds": seconds,
        "run": runinfo.collect(),
    }
    records.publish(out / "training.json", json.dumps(record, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--arm", choices=finetune_config.ARMS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--encoder", type=Path, default=Path("configs/embed.yaml"))
    parser.add_argument("--labeling", type=Path, default=Path("configs/labeling.yaml"))
    parser.add_argument("--text-root", type=Path, default=Path("artifacts/text_embeddings"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--steps", type=int, help="a short trial run; writes under --out only")
    parser.add_argument("--out", type=Path, help=f"default: {OUT}/<version>")
    args = parser.parse_args()

    cfg = finetune_config.load(args.config)
    if args.steps and not args.out:
        raise SystemExit("a trial run needs --out, so that it cannot be taken for a model")
    spec = ModelSpec(**yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"])
    frozen = yaml.safe_load(args.labeling.read_text(encoding="utf-8"))["frozen_prompts"]
    if cfg.prompts != frozen:
        raise SystemExit(f"the config names prompts {cfg.prompts!r}, the frozen set is {frozen!r}")
    prompt_set = load_prompt_set(Path("configs/prompts") / f"{cfg.prompts}.yaml")
    text_path = textstore.text_store_path(args.text_root, spec.text_slug, cfg.prompts)
    matrices = {
        t: textstore.read_class_matrix(text_path, prompt_set, t, spec.text_model_id)
        for t in LABEL_TYPES
    }

    rows = {
        row["image_id"]: row
        for row in splits.load_labels("image_labels", folds.ROLE).select(COLUMNS).to_pylist()
    }
    made = folds.split(splits.load_ids(folds.ROLE))
    official = IMAGES / splits.ROLE_TO_OFFICIAL[folds.ROLE]

    def example(image_id: str) -> dict[str, Any]:
        return {
            "path": official / f"{image_id}.jpg",
            "labels": {t: rows[image_id][t] for t in LABEL_TYPES},
        }

    synth_dir = SYNTH / recipe.load(cfg.synth).version
    kept = []
    synth_sha256 = None
    if args.arm != "real":
        with exclusive_lock(synth_dir.with_name(synth_dir.name + ".lock")):
            kept = cache.verified_kept(synth_dir, cfg.synth).to_pylist()
            synth_sha256 = cache.sha(synth_dir / "check.json")
    if not set(row["source_id"] for row in kept) <= set(made["fit"]):
        raise SystemExit("a synthetic frame has a source outside the fit fold")
    data = {
        "inputs": {
            "config_sha256": cache.sha(args.config),
            "fit_sha256": splits.checksum(made["fit"]),
            "text_sha256": cache.sha(text_path),
        },
        "synth_sha256": synth_sha256,
        "real": [example(i) for i in made["fit"]],
        "synthetic": [
            {
                "path": synth_dir / "images" / f"{row['synth_id']}.jpg",
                "labels": {t: row[t] for t in LABEL_TYPES},
            }
            for row in kept
        ],
        "validation": [example(i) for i in validation_subset(made["val"], cfg.validation_images)],
        "matrices": matrices,
        "reference": {t: [rows[i][t] for i in made["fit"]] for t in LABEL_TYPES},
    }
    print(
        f"{len(data['real']):,} real images, {len(data['synthetic']):,} synthetic frames, "
        f"{len(data['validation']):,} validation images",
        flush=True,
    )

    out_root = args.out or OUT / cfg.version
    arms = [args.arm] if args.arm else list(finetune_config.ARMS)
    seeds = [args.seed] if args.seed is not None else cfg.seeds
    for seed in seeds:
        for arm in arms:
            out = out_root / finetune_config.run_name(arm, seed)
            if (out / "training.json").exists():
                records.load_adapter(
                    out,
                    {
                        **data["inputs"],
                        "arm": arm,
                        "seed": seed,
                        "encoder": spec.model_id,
                        "steps": args.steps or cfg.steps,
                        "synth_sha256": synth_sha256 if arm == "real+synth" else None,
                    },
                )
                print(f"{out} verified, not trained again", flush=True)
                continue
            print(f"training {out}", flush=True)
            train_one(cfg, spec, arm, seed, out, data, args)
            # The model of one run must be gone before the next one is built.
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
