"""What the reviewer looks at: one captioned picture per item, and a page of all of them.

The caption names the item and the two labels and nothing else. The pictures are copies of
dataset images and stay wherever the dataset may be kept; nothing here belongs in a
repository.
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont

from dsm.review.protocol import Protocol
from dsm.review.sample import Item


def caption(item: Item) -> str:
    return f"{item.number:03d}   {item.label_type}   A: {item.label_a}   B: {item.label_b}"


def file_name(item: Item) -> str:
    """Named by the item, not by the image: the reviewer needs no dataset id."""
    return f"item_{item.number:03d}.jpg"


def captioned(image: Image.Image, text: str, *, font_size: int = 32) -> Image.Image:
    """``image`` with a white band above it that holds ``text``; the pixels are untouched."""
    font = ImageFont.load_default(size=font_size)
    band = 2 * font_size
    out = Image.new("RGB", (image.width, image.height + band), "white")
    out.paste(image.convert("RGB"), (0, band))
    ImageDraw.Draw(out).text((font_size // 2, font_size // 2), text, fill="black", font=font)
    return out


def gallery(
    items: Sequence[Item],
    protocol: Protocol,
    images: str,
    classes: Mapping[str, Sequence[str]],
) -> str:
    """One HTML page with the vocabulary and every item.

    ``images`` is the pictures' folder as the page refers to it; ``classes`` lists, per
    label type, every class a label can be.
    """

    def definitions(title: str, words: dict[str, str]) -> str:
        entries = "".join(
            f"<li><code>{html.escape(word)}</code>: {html.escape(meaning)}</li>"
            for word, meaning in words.items()
        )
        return f"<h3>{html.escape(title)}</h3><ul>{entries}</ul>"

    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8"><title>Review of label disagreements</title>',
        "<style>body{font-family:sans-serif;max-width:1300px;margin:1em auto}"
        "img{max-width:100%;display:block;margin:.5em 0 2.5em}"
        "code{background:#eee;padding:0 .2em}</style></head><body>",
        "<h1>Review of label disagreements</h1>",
        "<p>One of the two labels is the dataset's and one is the model's. Answers go into "
        "the sheet next to this page, in the row of the item's number.</p>",
        definitions("fits: which of the two labels describes this image", protocol.fits),
        definitions(
            "cause: what in the image makes the choice hard (the main visible reason)",
            protocol.causes,
        ),
        definitions(
            "conditions: visible conditions of the picture (any number; empty for none)",
            protocol.conditions,
        ),
        "<h3>Classes of each label type</h3><ul>"
        + "".join(
            f"<li><code>{html.escape(label_type)}</code>: "
            + ", ".join(html.escape(name) for name in names)
            + "</li>"
            for label_type, names in classes.items()
        )
        + "</ul>",
    ]
    for item in items:
        parts.append(
            f'<h2 id="item-{item.number:03d}">{html.escape(caption(item))}</h2>'
            f'<img loading="lazy" src="{html.escape(images)}/{file_name(item)}" '
            f'alt="item {item.number:03d}">'
        )
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"
