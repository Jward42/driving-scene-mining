"""Make the figure that shows one synthesis step: a source, its two maps, the result.

For pictures that may be published. The figure in the README is made from photographs
dedicated to the public domain, not from frames of the dataset. Runs in the environment
under envs/gen, with the settings of a recipe file.

Usage:
    uv run --project envs/gen --locked python scripts/synth_figure.py \
        --config configs/synth.s1.yaml --out docs/img/synthesis.jpg \
        --row road.jpg highway foggy night --row town.jpg residential rainy dawn/dusk
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from dsm.synth import recipe
from synthesize import Generator

CELL = (480, 270)
BAND = 30


def crop_to_aspect(image: Image.Image, band: tuple[float, float]) -> Image.Image:
    """The rows of the picture between two shares of its height, narrowed to 16:9."""
    top, bottom = round(image.height * band[0]), round(image.height * band[1])
    width = min(image.width, round((bottom - top) * 16 / 9))
    left = (image.width - width) // 2
    return image.crop((left, top, left + width, bottom))


def halves(left: Image.Image, right: Image.Image) -> Image.Image:
    """The left half of one picture next to the right half of another of the same size."""
    out = left.copy()
    middle = left.width // 2
    out.paste(right.crop((middle, 0, right.width, right.height)), (middle, 0))
    ImageDraw.Draw(out).line([(middle, 0), (middle, out.height)], fill="white", width=2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--row",
        nargs=4,
        action="append",
        required=True,
        metavar=("IMAGE", "SCENE", "WEATHER", "TIMEOFDAY"),
    )
    parser.add_argument(
        "--band",
        type=float,
        nargs=2,
        default=(0.0, 1.0),
        metavar=("TOP", "BOTTOM"),
        help="rows to keep, as shares of the height: cuts off sky or a caption strip",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config = recipe.load(args.config)
    generator = Generator(config)
    font = ImageFont.load_default(size=16)
    page = Image.new("RGB", (3 * CELL[0], len(args.row) * (CELL[1] + BAND)), "white")
    draw = ImageDraw.Draw(page)
    for r, (path, scene, weather, timeofday) in enumerate(args.row):
        target = recipe.Target(weather=weather, timeofday=timeofday)
        with Image.open(path) as opened:
            source = crop_to_aspect(opened.convert("RGB"), (args.band[0], args.band[1]))
        depth, canny = generator.controls(source)
        (frame,) = generator.render(
            [config.prompt(scene, target)], [args.seed + r], [(depth, canny)]
        )
        cells = [
            ("source photograph", source),
            ("its depth map | its edges", halves(depth, canny)),
            (f"synthetic: {weather}, {timeofday}", frame),
        ]
        top = r * (CELL[1] + BAND)
        for c, (title, picture) in enumerate(cells):
            draw.text((c * CELL[0] + 6, top + 6), title, fill="black", font=font)
            page.paste(picture.resize(CELL, Image.Resampling.LANCZOS), (c * CELL[0], top + BAND))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    page.save(args.out, format="JPEG", quality=85, optimize=True)
    print(f"{args.out}: {page.size[0]}x{page.size[1]}, {args.out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
