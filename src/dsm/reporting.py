"""Small helpers for writing Markdown reports."""

from __future__ import annotations

from collections.abc import Sequence


def format_cell(value: object, float_digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{float_digits}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def md_table(
    headers: Sequence[str], rows: Sequence[Sequence[object]], float_digits: int = 2
) -> str:
    """Render rows as a GitHub-flavoured Markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        if len(row) != len(headers):
            raise ValueError(f"row has {len(row)} cells, expected {len(headers)}: {row!r}")
        lines.append("| " + " | ".join(format_cell(v, float_digits) for v in row) + " |")
    return "\n".join(lines)
