"""Write the report of a synthesis run and the table of kept frames.

Usage:
    python scripts/report_synth.py --config configs/synth.s1.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from dsm.label.prompts import LABEL_TYPES
from dsm.locking import exclusive_lock
from dsm.synth import cache, recipe, report

OUT = cache.ROOT


def sheet(jobs: list[dict[str, Any]], checks: dict[str, Any], images: Path) -> Image.Image:
    """Four frames per row, each under its labels and the answer of the checking model."""
    width, height, band, columns = 480, 270, 44, 4
    rows = max(1, -(-len(jobs) // columns))
    page = Image.new("RGB", (columns * width, rows * (height + band)), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=13)
    for n, job in enumerate(jobs):
        x, y = (n % columns) * width, (n // columns) * (height + band)
        with Image.open(images / f"{job['synth_id']}.jpg") as frame:
            page.paste(frame.convert("RGB").resize((width, height)), (x, y + band))
        answer = checks[job["synth_id"]]
        carried = " / ".join(job[t] for t in LABEL_TYPES)
        said = " / ".join(answer[f"answer_{t}"] for t in LABEL_TYPES)
        draw.text((x + 4, y + 2), f"{job['synth_id']}  carries: {carried}", fill="black", font=font)
        draw.text((x + 4, y + 22), f"model says: {said}", fill="black", font=font)
    return page


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dir", type=Path, help=f"default: {OUT}/<version>")
    parser.add_argument("--report", type=Path, default=Path("reports/synth.md"))
    parser.add_argument(
        "--sheets", type=Path, help="also write contact sheets of kept and rejected frames here"
    )
    args = parser.parse_args()
    config = recipe.load(args.config)
    out = args.dir or OUT / config.version
    with exclusive_lock(out.with_name(out.name + ".lock")):
        jobs, verified, record = cache.checked(out, args.config)
        checks = verified.to_pylist()
        recipe_jobs = jobs.to_pylist()
        summary = report.summarise(recipe_jobs, checks)
        if summary["generated"] != config.total:
            raise SystemExit(
                f"{summary['generated']} frames, but the recipes ask for {config.total}"
            )
        cache.write_table(out / "kept.parquet", jobs.filter(verified["kept"]))

    args.report.write_text(
        report.render(summary, config=str(args.config), model=record["model"]), encoding="utf-8"
    )
    args.report.with_suffix(".json").write_text(
        json.dumps({"config": str(args.config), "model": record["model"], **summary}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"{summary['kept']} of {summary['generated']} kept -> {args.report}")
    if args.sheets:
        args.sheets.mkdir(parents=True, exist_ok=True)
        by_id = {row["synth_id"]: row for row in checks}
        for name, wanted, count in (("kept", True, 20), ("rejected", False, 20)):
            pool = sorted(
                (job for job in recipe_jobs if by_id[job["synth_id"]]["kept"] is wanted),
                key=lambda job: hashlib.sha256(job["synth_id"].encode()).hexdigest(),
            )[:count]
            sheet(pool, by_id, out / "images").save(args.sheets / f"{name}.jpg", quality=88)


if __name__ == "__main__":
    main()
