import json
import re
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dsm.data import bdd_report, splits
from dsm.data.bdd import parse_label
from dsm.reporting import format_cell, md_table
from dsm.schemas import BDD_IMAGE_LABELS, conform
from tests.factories import make_doc

REPO_ROOT = Path(__file__).resolve().parents[1]


def labeled_images(spec: list[tuple[str, str, str]]) -> tuple[pa.Table, pa.Table]:
    """spec rows: (image_id, official split, weather)."""
    rows = [parse_label(make_doc(i, weather=w), official)[0] for i, official, w in spec]
    images = conform(pa.Table.from_pylist(rows, schema=BDD_IMAGE_LABELS), BDD_IMAGE_LABELS)
    return images, splits.assign_roles(images)


SPEC = [
    ("t1", "train", "rainy"),
    ("t2", "train", "clear"),
    ("t3", "train", "clear"),
    ("t4", "train", "clear"),
    ("v1", "val", "rainy"),
    ("v2", "val", "clear"),
    ("x1", "test", "foggy"),
    ("x2", "test", "foggy"),
]


def test_role_share_gap_includes_the_test_role() -> None:
    images, roles = labeled_images(SPEC)
    gaps = bdd_report.role_share_gaps(bdd_report.with_roles(images, roles))
    # foggy is 100% of test and 0% elsewhere; clear is 75% of probe_train and 0% of test.
    assert gaps["weather"] == pytest.approx(100.0)
    assert gaps["timeofday"] == pytest.approx(0.0)


def test_report_never_tabulates_test_role_classes() -> None:
    images, roles = labeled_images(SPEC)
    report = bdd_report.render(images, roles)
    # "foggy" occurs only in the test role, so it must not get a class row; the fixed
    # candidate-query row that mentions it must show zero support in the visible roles.
    assert "| foggy |" not in report
    assert "| foggy (any) | `weather = 'foggy'` | 0 | 0.00 | 0 | 0.00 |" in report
    assert "test n" not in report and "test %" not in report
    assert "| rainy | 1 | 25.00 | 1 | 50.00 |" in report
    assert "test included: 100.00 points" in report


def test_report_is_deterministic_under_row_order() -> None:
    images, roles = labeled_images(SPEC)
    shuffled, shuffled_roles = labeled_images(SPEC[::-1])
    assert bdd_report.render(images, roles) == bdd_report.render(shuffled, shuffled_roles)


def test_classes_with_equal_counts_are_ordered_by_name() -> None:
    tie = [
        ("t1", "train", "snowy"),
        ("t2", "train", "clear"),
        ("t3", "train", "rainy"),
        ("v1", "val", "clear"),
    ]
    # Visible counts: clear 2, rainy 1, snowy 1. The two singletons tie.
    for spec in (tie, tie[::-1], [tie[2], tie[0], tie[3], tie[1]]):
        report = bdd_report.render(*labeled_images(spec))
        positions = [report.index(f"| {c} |") for c in ("clear", "rainy", "snowy")]
        assert positions == sorted(positions)


def _write_label_files(root: Path, drop_test_box: bool) -> None:
    for image_id, official, weather in SPEC:
        doc = make_doc(image_id, weather=weather)
        if drop_test_box and official == "test":
            del doc["frames"][0]["objects"][0]
        (root / official).mkdir(parents=True, exist_ok=True)
        (root / official / f"{image_id}.json").write_text(json.dumps(doc))


def _run_build(tmp_path: Path, name: str, drop_test_box: bool) -> tuple[str, str]:
    """Run the real command on a synthetic label tree; return (stdout, report)."""
    work = tmp_path / name
    _write_label_files(work / "labels", drop_test_box)
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_bdd_tables.py"),
            "--labels-root",
            str(work / "labels"),
            "--out-dir",
            str(work / "artifacts"),
            "--manifest",
            str(work / "manifest.json"),
            "--report",
            str(work / "report.md"),
            "--workers",
            "1",
            "--write-manifest",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stdout = re.sub(r"parse_s=\S+", "", result.stdout).replace(str(work), "<work>")
    return stdout, (work / "report.md").read_text()


def test_command_output_does_not_depend_on_test_role_boxes(tmp_path: Path) -> None:
    # Two label trees that differ only in how many boxes the test-role images carry. Nothing
    # the command prints or writes into the report may tell them apart.
    full = _run_build(tmp_path, "full", drop_test_box=False)
    fewer = _run_build(tmp_path, "fewer", drop_test_box=True)
    assert full == fewer
    assert "open_role_boxes=18" in full[0]  # 6 open-role images x 3 boxes
    # The stores do differ, so the comparison above is not vacuous.
    counts = [
        pq.read_table(tmp_path / name / "artifacts" / "objects" / "test.parquet").num_rows
        for name in ("full", "fewer")
    ]
    assert counts == [6, 4]


def test_md_table_formats_and_checks_width() -> None:
    assert md_table(["a", "b"], [(1234, 0.5), (None, "x")]) == (
        "| a | b |\n| --- | --- |\n| 1,234 | 0.50 |\n| n/a | x |"
    )
    with pytest.raises(ValueError, match="expected 2"):
        md_table(["a", "b"], [(1,)])
    assert format_cell(True) == "True"
