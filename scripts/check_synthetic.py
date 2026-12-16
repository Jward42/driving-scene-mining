r"""Let a vision-language model label every generated frame, and keep the frames it confirms.

The model sees a frame and one fixed question (src/dsm/synth/check.py); it is never told
what the frame was meant to show. Its replies are stored as they come, so a stopped run
is continued by starting it again, and the verdicts can be rebuilt from the replies.
Runs in the environment under envs/gen.

Usage:
    uv run --project envs/gen --locked python scripts/check_synthetic.py \
        --config configs/synth.s1.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if "--fetch" not in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
# transformers can swap some layers for faster ones it downloads from the hub. The check
# runs with the layers of the listed model, so that it needs nothing but that model.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from dsm.label.prompts import LABEL_TYPES
from dsm.locking import exclusive_lock
from dsm.synth import cache, check, recipe

OUT = cache.ROOT
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


class Labeler:
    def __init__(self, model: str, revision: str) -> None:
        self.processor = AutoProcessor.from_pretrained(model, revision=revision)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model, revision=revision, dtype=torch.bfloat16, device_map="cuda"
        ).eval()
        self.question = check.question()

    @torch.inference_mode()
    def reply(self, image: Image.Image) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.question},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=64, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1] :]
        return str(self.processor.decode(new, skip_special_tokens=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--fetch", action="store_true", help="download the weights and stop")
    parser.add_argument("--dir", type=Path, help=f"default: {OUT}/<version>")
    args = parser.parse_args()
    if args.fetch:
        from huggingface_hub import snapshot_download

        print(args.model, "->", snapshot_download(args.model, token=False))
        return

    config = recipe.load(args.config)
    out = args.dir or OUT / config.version
    with exclusive_lock(out.with_name(out.name + ".lock")):
        verify(out, args.config, args.model)


def verify(out: Path, config: Path, model: str) -> None:
    from huggingface_hub import hf_hub_download

    jobs = cache.generated(out, config).to_pylist()
    revision = Path(hf_hub_download(model, "config.json", local_files_only=True)).parent.name
    identity = cache.checker(out, model, revision)
    replies_path = out / "replies.jsonl"
    replies = cache.read_replies(out, identity, {job["synth_id"] for job in jobs}, resume=True)
    todo = [job for job in jobs if job["synth_id"] not in replies]
    print(f"{len(jobs)} frames, {len(todo)} to label now", flush=True)
    if todo:
        labeler = Labeler(model, revision)
        started = time.monotonic()
        with open(replies_path, "a", encoding="utf-8") as fh:
            for n, job in enumerate(todo, start=1):
                with Image.open(out / "images" / f"{job['synth_id']}.jpg") as image:
                    reply = labeler.reply(image.convert("RGB"))
                replies[job["synth_id"]] = reply
                key = job["synth_id"]
                entry = {
                    "synth_id": key,
                    "reply": reply,
                    "sha256": cache.digest([identity, key, reply]),
                }
                fh.write(json.dumps(entry) + "\n")
                fh.flush()
                if n % 100 == 0 or n == len(todo):
                    rate = n / (time.monotonic() - started)
                    print(f"{n}/{len(todo)} frames, {rate:.2f} per second", flush=True)

    rows = [
        check.judge(
            job["synth_id"],
            {label_type: job[label_type] for label_type in LABEL_TYPES},
            replies[job["synth_id"]],
        )
        for job in jobs
    ]
    cache.write_table(out / "checks.parquet", check.checks_table(rows))
    record = {
        **identity,
        "replies_sha256": cache.sha(replies_path),
        "frames": len(rows),
        "kept": sum(bool(row["kept"]) for row in rows),
    }
    cache.write_json(out / "check.json", record)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
