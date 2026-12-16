"""Generate the synthetic frames a recipe file asks for.

For every job of the plan: read the source image, estimate its depth, extract its edges,
and let a diffusion model steered by both render the prompt. Runs in the environment
under envs/gen. Resume verifies the plan, source files and model revisions before
skipping frames whose checksums match the generation record.

Sources are drawn from the `fit` fold of the training pool only (src/dsm/data/folds.py).

Usage:
    uv run --project envs/gen --locked python scripts/synthesize.py --config configs/synth.s1.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Weights come from the local cache (scripts/synthesize.py --fetch fills it); a run sends
# nothing to the hub.
if "--fetch" not in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import cv2
import numpy as np
import torch
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler
from PIL import Image
from transformers import pipeline as transformers_pipeline

from dsm.data import folds, splits
from dsm.locking import exclusive_lock
from dsm.synth import cache, recipe

IMAGES = cache.SOURCES
OUT = cache.ROOT
COLUMNS = ["image_id", "weather", "timeofday", "scene"]


def edges(image: Image.Image, low: int, high: int) -> Image.Image:
    found = cv2.Canny(np.asarray(image.convert("L")), low, high)
    return Image.fromarray(np.stack([found] * 3, axis=-1))


class Generator:
    def __init__(self, config: recipe.Config, revisions: dict[str, str] | None = None) -> None:
        revisions = revisions or {}
        self.config = config
        dtype = torch.float16
        nets = [
            ControlNetModel.from_pretrained(
                net.model, revision=revisions.get(net.model), torch_dtype=dtype, variant="fp16"
            )
            for net in (config.depth, config.canny)
        ]
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            config.base_model,
            revision=revisions.get(config.base_model),
            controlnet=nets,
            torch_dtype=dtype,
            variant="fp16",
            safety_checker=None,
            requires_safety_checker=False,
        )
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe.to("cuda")
        self.depth = transformers_pipeline(
            "depth-estimation",
            model=config.depth_model,
            revision=revisions.get(config.depth_model),
            device="cuda",
        )

    def controls(self, source: Image.Image) -> tuple[Image.Image, Image.Image]:
        """The depth map (near is bright) and the edge map of a source, at output size."""
        size = (self.config.width, self.config.height)
        resized = source.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        depth = self.depth(resized)["depth"].convert("RGB").resize(size)
        return depth, edges(resized, self.config.canny.low, self.config.canny.high)

    def render(
        self, prompts: list[str], seeds: list[int], controls: list[tuple[Image.Image, Image.Image]]
    ) -> list[Image.Image]:
        config = self.config
        out = self.pipe(
            prompt=prompts,
            negative_prompt=[config.negative_prompt] * len(prompts),
            # One entry per frame, each holding the maps in the order of the networks.
            image=[list(pair) for pair in controls],
            controlnet_conditioning_scale=[config.depth.scale, config.canny.scale],
            num_inference_steps=config.steps,
            guidance_scale=config.guidance,
            width=config.width,
            height=config.height,
            generator=[torch.Generator("cuda").manual_seed(seed) for seed in seeds],
        )
        return list(out.images)


def save(image: Image.Image, path: Path) -> None:
    partial = path.with_suffix(".part")
    image.save(partial, format="JPEG", quality=92)
    partial.replace(path)


def fetch(config: recipe.Config) -> None:
    from huggingface_hub import snapshot_download

    weights = ["config.json", "diffusion_pytorch_model.fp16.safetensors"]
    base = ["model_index.json", "scheduler/*", "tokenizer/*", "feature_extractor/*"]
    base += [f"{part}/config.json" for part in ("text_encoder", "unet", "vae")]
    base += ["text_encoder/model.fp16.safetensors"]
    base += [f"{part}/diffusion_pytorch_model.fp16.safetensors" for part in ("unet", "vae")]
    for repo, files in (
        (config.depth_model, None),
        (config.depth.model, weights),
        (config.canny.model, weights),
        (config.base_model, base),
    ):
        print(repo, "->", snapshot_download(repo, allow_patterns=files, token=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="download the weights and stop")
    parser.add_argument("--only", nargs="*", help="recipes to run; default: all")
    parser.add_argument("--limit", type=int, help="at most this many frames per recipe")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--out", type=Path, help=f"default: {OUT}/<version>")
    parser.add_argument("--keep-controls", action="store_true", help="also save the two maps")
    args = parser.parse_args()

    config = recipe.load(args.config)
    if args.fetch:
        fetch(config)
        return
    out = args.out or OUT / config.version
    with exclusive_lock(out.with_name(out.name + ".lock")):
        out.mkdir(parents=True, exist_ok=True)
        generate(config, out, args)


def generate(config: recipe.Config, out: Path, args: argparse.Namespace) -> None:
    from huggingface_hub import hf_hub_download

    rows = splits.load_labels("image_labels", folds.ROLE).select(COLUMNS).to_pylist()
    fit = set(folds.split(splits.load_ids(folds.ROLE))["fit"])
    jobs = recipe.plan(config, rows, fit)
    assert all(job.source_id in fit for job in jobs)
    revisions = {
        repo: Path(
            hf_hub_download(
                repo,
                "model_index.json" if repo == config.base_model else "config.json",
                local_files_only=True,
            )
        ).parent.name
        for repo in (config.base_model, config.depth_model, config.depth.model, config.canny.model)
    }
    state = cache.prepare(out, args.config, jobs, revisions, IMAGES)

    todo = [job for job in jobs if not args.only or job.recipe in args.only]
    if args.limit is not None:
        seen: dict[str, int] = {}
        limited = []
        for job in todo:
            seen[job.recipe] = seen.get(job.recipe, 0) + 1
            if seen[job.recipe] <= args.limit:
                limited.append(job)
        todo = limited
    todo = [job for job in todo if not cache.finished(out, state, job.synth_id)]
    print(f"{len(jobs)} frames planned, {len(todo)} to generate now", flush=True)
    if not todo:
        return

    generator = Generator(config, revisions)
    started = time.monotonic()
    for start in range(0, len(todo), args.batch):
        batch = todo[start : start + args.batch]
        controls = [
            generator.controls(Image.open(IMAGES / f"{job.source_id}.jpg")) for job in batch
        ]
        frames = generator.render([j.prompt for j in batch], [j.seed for j in batch], controls)
        for job, frame, (depth, canny) in zip(batch, frames, controls, strict=True):
            path = cache.image_path(out, job.synth_id)
            save(frame, path)
            state["images"][job.synth_id] = cache.sha(path)
            if args.keep_controls:
                (out / "controls").mkdir(exist_ok=True)
                save(depth, out / "controls" / f"{job.synth_id}.depth.jpg")
                save(canny, out / "controls" / f"{job.synth_id}.canny.jpg")
        cache.write_json(out / "generation.json", state)
        done = start + len(batch)
        if done % 100 < args.batch or done == len(todo):
            rate = done / (time.monotonic() - started)
            print(f"{done}/{len(todo)} frames, {rate:.2f} per second", flush=True)


if __name__ == "__main__":
    main()
