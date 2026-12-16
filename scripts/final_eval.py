"""Evaluate the frozen prompts, scales, thresholds, queries and probe procedure on one role.

Nothing is fitted to the evaluated role or chosen from its numbers; the linear probes are
fitted, and their strength chosen, on training-pool labels. On the two open roles this is a
rehearsal: the run must give the numbers the earlier reports hold for that role and stops
without writing anything if one differs. On the test role it is the one evaluation its
labels are kept for. It is not a pipeline stage, because a stage is run again whenever an
input changes; it is a command run by hand, once, from the repository root. It refuses to
start unless both rehearsals passed with the same code and the same frozen files, the
working tree is committed, no earlier attempt or result exists, and the table of labels it
writes for the review of disagreements goes to a new file that git ignores.

Needs the embeddings of the role and of the training pool, the embedded prompts and queries,
and the records of the earlier steps under reports/. Runs on a CPU.

Usage:
    uv run python scripts/final_eval.py --role dev
    uv run python scripts/final_eval.py --role probe_train
    uv run python scripts/final_eval.py --role test --unlock-test --purpose "..." \
        --predictions artifacts/final/test/predictions.parquet
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from tqdm import tqdm

from dsm import runinfo
from dsm.data import splits, training
from dsm.embed import store
from dsm.embed.spec import ModelSpec
from dsm.eval import metrics
from dsm.final import evaluate, frozen, rehearsal, report
from dsm.label import evaluate as zero_shot
from dsm.label import probe, textstore
from dsm.label.prompts import LABEL_TYPES, UNDEFINED, load_prompt_set, scoreable_classes
from dsm.reporting import md_table
from dsm.retrieval import evaluate as retrieval_evaluate
from dsm.retrieval import store as query_store
from dsm.retrieval.queries import digest, load_query_set

FIT_ROLE = "dev"  # prompts were tuned and scales were fitted here
CHECK_ROLE = "probe_train"  # scales were checked here
# Each set of thresholds was chosen on one of the two and checked on the other; the triage
# records say which.
TRAIN_ROLE = "probe_train"  # the linear probes are fitted on these labels
PROBE_ROLE = "dev"  # the role scripts/linear_probe.py scores the probes on
RETRIEVAL_K = 50  # the k whose precision the report shows per query
REPO_ROOT = Path(__file__).resolve().parents[1]
#: Where the evaluation of a locked role writes, and where it looks for the rehearsals and
#: for traces of an earlier attempt. One place: another directory would be another chance.
LOCKED_OUT_DIR = REPO_ROOT / "reports"


def defined(
    embeddings: np.ndarray, labels: list[str], classes: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Drop images whose ground truth is ``undefined`` and encode the rest.

    The same arrays as scripts/linear_probe.py builds: a finished probe is reused only if
    the arrays agree byte for byte.
    """
    keep = np.array([label != UNDEFINED for label in labels], dtype=bool)
    y = metrics.encode([label for label in labels if label != UNDEFINED], classes)
    return embeddings[keep], y


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def compared_text(passed: dict[str, int]) -> str:
    """What a passed rehearsal compared, in words."""
    parts = [f"{passed['values_compared']:,} recorded values"]
    if "probe_values_compared" in passed:
        parts.append(f"{passed['probe_values_compared']:,} values of the single probes")
    if "tables_compared" in passed:
        parts.append(f"the printed zero-shot tables of {passed['tables_compared']} label types")
    return ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]


def kept_out_of_git(path: Path) -> bool:
    """Whether a file at ``path`` could not end up in a commit of this repository."""
    resolved = path.resolve()
    if REPO_ROOT not in resolved.parents:
        return True
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(resolved)],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    return ignored.returncode == 0


def takes_files(directory: Path) -> bool:
    """Whether a file can be created in ``directory``, which is made if it is missing."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory):
            pass
    except OSError:
        return False
    return True


def kept_from_the_labels(role: str, artifact_dir: Path, access_log: Path) -> str | None:
    """What would keep the loader from handing out the labels of a locked role, as far as
    that shows without reading one; ``None`` if nothing does.

    The store names the file, the file opens, and the access log takes an entry. Nothing is
    read from the label file and nothing is written to the log. Whether the bytes are the
    published ones and the rows the role's is left to the loader, which finds out by
    reading.
    """
    path = splits.labels_path("image_labels", role, artifact_dir)
    manifest_path = artifact_dir / splits.STORE_MANIFEST_NAME
    try:
        published = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    except (OSError, ValueError, KeyError):
        return f"{manifest_path} does not list the files of a complete build"
    if path.relative_to(artifact_dir).as_posix() not in published:
        return f"{path} is not a file of the last complete build"
    try:
        with open(path, "rb"):
            pass
    except OSError:
        return f"{path} cannot be opened"
    if access_log.exists():
        try:
            # For appending, as the loader will; nothing is appended.
            with open(access_log, "a", encoding="utf-8"):
                pass
        except OSError:
            return f"{access_log} takes no entry"
    elif not takes_files(access_log.parent):
        return f"{access_log} cannot be created"
    return None


def write_atomic(path: Path, text: str) -> None:
    """Write ``text`` so that ``path`` holds either all of it or what it held before."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def standing(role: str, compared: str, earlier: dict[str, str], log: list[dict[str, str]]) -> str:
    """What the evaluated role is to the choices that were frozen."""
    if role == FIT_ROLE:
        return (
            "The prompts were tuned on this role, the scales were fitted on it and one of the "
            "sets of thresholds was chosen on it, so these are not held-out numbers. The run "
            "is a rehearsal of the evaluation "
            f"of the test role: {compared} that the earlier reports hold for this role were "
            "compared with this run's, at the precision they were recorded with, and none "
            "differs."
        )
    if role == CHECK_ROLE:
        return (
            "No prompt was tuned and no scale was fitted on this role, but one of the sets of "
            "thresholds was chosen on its labels, its numbers were on screen while the later "
            "steps were designed, and the linear probes are fitted on its labels, which is "
            "why they are left out here. The run is a rehearsal of the "
            f"evaluation of the test role: {compared} that the earlier reports hold for this "
            "role were compared with this run's, at the precision they were recorded with, "
            "and none differs."
        )
    rehearsed = "; ".join(f"on `{r}`, {n}" for r, n in earlier.items())
    lines = [
        "This run chose no prompt, scale, threshold or query; it read them from the files "
        "below. The linear probes follow the procedure of the probe config below; the "
        "strength of each probe is chosen by that procedure during the run, by "
        f"cross-validation inside the `{TRAIN_ROLE}` labels, and never from the labels "
        "evaluated here. Before this run, the same code with the same frozen files "
        f"evaluated the open roles and agreed with the earlier reports: {rehearsed}.",
        "",
        "`splits/test_access_log.jsonl` holds one entry per table of these labels that the "
        "project's loader handed out, and entries written after the fact to disclose "
        "earlier exposure that the loader did not see. Before this run it held:",
        "",
    ]
    if log:
        lines.append(
            md_table(
                ["logged at (UTC)", "table", "stated purpose"], [list(e.values()) for e in log]
            )
        )
    else:
        lines.append("No entry.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--role", required=True, choices=splits.ROLES)
    parser.add_argument("--unlock-test", action="store_true", help="read the test labels")
    parser.add_argument("--purpose", help="why the test labels are read; goes to the access log")
    parser.add_argument("--encoder", type=Path, default=Path("configs/embed.yaml"))
    parser.add_argument("--labeling", type=Path, default=Path("configs/labeling.yaml"))
    parser.add_argument("--probe-config", type=Path, default=Path("configs/probe.yaml"))
    parser.add_argument("--prompts-dir", type=Path, default=Path("configs/prompts"))
    parser.add_argument("--queries-dir", type=Path, default=Path("configs/queries"))
    parser.add_argument("--lock-file", type=Path, default=Path("uv.lock"))
    parser.add_argument("--calibration", type=Path, default=Path("reports/calibration.json"))
    parser.add_argument(
        "--triage",
        type=Path,
        nargs="+",
        default=[Path("reports/triage.json"), Path("reports/triage_pool.json")],
        help="one record per set of thresholds",
    )
    parser.add_argument("--retrieval", type=Path, default=Path("reports/retrieval.json"))
    parser.add_argument("--tuning", type=Path, default=Path("reports/prompt_tuning.json"))
    parser.add_argument("--tuning-reports", type=Path, default=Path("reports/prompts"))
    parser.add_argument("--probes", type=Path, default=Path("reports/linear_probe.json"))
    parser.add_argument("--probe-units", type=Path, default=Path("reports/linear_probe_units.json"))
    parser.add_argument("--embeddings-root", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--text-root", type=Path, default=Path("artifacts/text_embeddings"))
    parser.add_argument("--cache-root", type=Path, default=Path("artifacts/probe"))
    parser.add_argument(
        "--review-protocol",
        type=Path,
        default=Path("configs/error_analysis.yaml"),
        help="what a reviewer of the disagreements will be asked; only its digest is taken",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument(
        "--predictions",
        type=Path,
        help="also write one row per label here; required for a locked role",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    role: str = args.role
    locked = role not in splits.OPEN_ROLES
    # Before any file is opened: a locked role is not evaluated by leaving a flag out.
    if locked and (not args.unlock_test or not (args.purpose or "").strip()):
        raise SystemExit(f"the {role} labels are locked: pass --unlock-test and --purpose")
    # Git is asked about the directory the command runs in, and the default paths are
    # relative to it.
    if locked and Path.cwd().resolve() != REPO_ROOT:
        raise SystemExit(f"run the evaluation of the {role} role from {REPO_ROOT}")
    if locked and args.out_dir.resolve() != LOCKED_OUT_DIR:
        raise SystemExit(f"the evaluation of the {role} role writes to {LOCKED_OUT_DIR} only")
    if locked:
        # The review of disagreements samples from this table, and there is no second
        # evaluation to write it later. It is derived from the labels: a new file, where
        # git does not pick it up.
        if args.predictions is None:
            raise SystemExit(f"pass --predictions: the {role} role is evaluated only once")
        # The table is written under a second name first; a link that leads nowhere is in
        # use as well.
        both = (args.predictions, args.predictions.with_name(args.predictions.name + ".tmp"))
        if any(os.path.lexists(path) for path in both):
            raise SystemExit(f"{args.predictions} exists: give a path that is not in use")
        if not all(kept_out_of_git(path) for path in both):
            raise SystemExit(f"{args.predictions} is not ignored by git: labels do not go there")
    report_path = args.out_dir / f"final_{role}.md"
    metrics_path = args.out_dir / f"final_{role}.json"
    attempt_path = args.out_dir / f"final_{role}.attempt.json"

    spec = ModelSpec(**yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"])
    version = yaml.safe_load(args.labeling.read_text(encoding="utf-8"))["frozen_prompts"]
    retrieval_record = read_json(args.retrieval)
    prompts_path = args.prompts_dir / f"{version}.yaml"
    queries_path = args.queries_dir / f"{retrieval_record['queries']}.yaml"
    given = {
        "files": frozen.file_digests(
            [
                args.encoder,
                args.labeling,
                args.probe_config,
                prompts_path,
                queries_path,
                args.calibration,
                *args.triage,
                args.retrieval,
                args.lock_file,
                # Not read by this evaluation. What a person will be asked about its
                # disagreements was fixed before it, and this is the record of that.
                args.review_protocol,
            ]
        ),
        "code": frozen.code_digest(
            [REPO_ROOT / "src" / "dsm", Path(__file__).resolve()], REPO_ROOT
        ),
    }

    # Everything that can stop the run is checked before a label of a locked role is read.
    info = None
    earlier: dict[str, str] = {}
    logged: list[dict[str, str]] = []
    if locked:
        # The marker, the two results, and the names the results are written under first.
        results = [metrics_path, report_path]
        in_progress = [path.with_name(path.name + ".tmp") for path in results]
        for path in (attempt_path, *results, *in_progress):
            if os.path.lexists(path):
                raise SystemExit(
                    f"{path} exists: an evaluation of the {role} role was started before, and "
                    "another one would not be the first look its numbers claim to be"
                )
        info = runinfo.collect()
        # ``None`` is "could not ask git", which is not "clean".
        if info["git_commit"] is None or info["git_dirty"] is not False:
            raise SystemExit(
                "commit the working tree first: the record names the commit that produced it"
            )
        for open_role in dict.fromkeys((FIT_ROLE, CHECK_ROLE)):
            rehearsed_path = args.out_dir / f"final_{open_role}.json"
            if not rehearsed_path.is_file():
                raise SystemExit(f"{rehearsed_path} is missing: rehearse on {open_role} first")
            rehearsed = read_json(rehearsed_path)
            passed = rehearsed.get("rehearsal") or {}
            if (
                rehearsed.get("role") != open_role
                or rehearsed.get("frozen") != given
                or not passed.get("values_compared")
            ):
                raise SystemExit(
                    f"{rehearsed_path} is not a passed rehearsal on {open_role} by the code "
                    f"and the frozen files this run would use: rehearse on {open_role} again"
                )
            earlier[open_role] = compared_text(passed)
        log = splits.DEFAULT_ACCESS_LOG
        if log.is_file():
            for line in log.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                logged.append({k: str(entry.get(k, "")) for k in ("utc", "kind", "purpose")})

    classes = {t: list(scoreable_classes(t)) for t in LABEL_TYPES}
    calibration_record = read_json(args.calibration)
    triage_records = [read_json(path) for path in args.triage]
    try:
        given_choices = frozen.load(
            calibration_record, triage_records, classes, model_id=spec.model_id, prompts=version
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    for path, chosen in zip(args.triage, given_choices.thresholds.values(), strict=True):
        # Thresholds come from labels of the open roles; any other record is not one of
        # the frozen choices.
        if {chosen.fit_role, chosen.check_role} != set(splits.OPEN_ROLES):
            raise SystemExit(
                f"{path} holds thresholds chosen on {chosen.fit_role!r} and checked on "
                f"{chosen.check_role!r}, not on the two open roles"
            )
    # Both sets or none: which of them is evaluated is not decided per run.
    if set(given_choices.thresholds) != set(splits.OPEN_ROLES):
        raise SystemExit(
            f"--triage has to name one set of thresholds chosen on each of {splits.OPEN_ROLES}, "
            f"not {tuple(given_choices.thresholds)}"
        )
    if retrieval_record["encoder"] != spec.model_id:
        raise SystemExit(f"{args.retrieval} was made with another encoder than {spec.model_id}")
    query_set = load_query_set(queries_path)
    if digest(query_set) != retrieval_record["queries_sha256"]:
        raise SystemExit(f"{queries_path} is not the query set {args.retrieval} was scored with")
    s = retrieval_record["settings"]
    retrieval_settings = retrieval_evaluate.Settings(
        ks=tuple(int(k) for k in s["ks"]),
        min_relevant=int(s["min_relevant"]),
        resamples=int(s["resamples"]),
        level=float(s["level"]),
        seed=int(s["seed"]),
        subset_draws=int(s["subset_draws"]),
    )
    if RETRIEVAL_K not in retrieval_settings.ks:
        raise SystemExit(f"{args.retrieval} has no k = {RETRIEVAL_K}, which the report shows")
    raw = yaml.safe_load(args.probe_config.read_text(encoding="utf-8"))
    # No override of the threads here: the probes differ slightly with their number, and
    # the config is one of the files the rehearsals are tied to.
    probe_config = probe.ProbeConfig(
        budgets=tuple(raw["budgets"]),
        seeds=raw["seeds"],
        alphas=tuple(float(a) for a in raw["alphas"]),
        folds=raw["folds"],
        tol=float(raw["tolerance"]),
        threads=raw["threads"],
    )

    def embedded(of: str) -> tuple[list[str], np.ndarray]:
        # The directory name is not evidence: a store of another encoder or resize mode
        # has the same ids and the same width.
        ids, embeddings = store.load(args.embeddings_root / spec.slug / of, model_id=spec.model_id)
        # Ids are not locked, so a store of other images is found before its labels are read.
        if ids != splits.load_ids(of):
            raise SystemExit(f"the embeddings of {of} do not list the images of that role")
        return ids, embeddings

    def labels_of(of: str, ids: list[str], **access: object) -> pa.Table:
        table = splits.load_labels("image_labels", of, **access)  # type: ignore[arg-type]
        if table["image_id"].to_pylist() != ids:
            raise SystemExit(f"the embeddings and the labels of {of} list different images")
        return table

    train_ids, x_train = embedded(TRAIN_ROLE)
    ids, x = (train_ids, x_train) if role == TRAIN_ROLE else embedded(role)
    prompt_set = load_prompt_set(prompts_path)
    text_path = textstore.text_store_path(args.text_root, spec.text_slug, version)
    matrices = {}
    for t in LABEL_TYPES:
        stored_classes, matrices[t] = textstore.read_class_matrix(
            text_path, prompt_set, t, spec.text_model_id
        )
        if stored_classes != classes[t]:
            raise SystemExit(f"{text_path} lists other {t} classes than the label tables")
    query_matrix = query_store.read_query_matrix(
        query_store.query_store_path(args.text_root, spec.text_slug, query_set.version),
        query_set,
        spec.text_model_id,
    )
    # Every pool but the smallest is also scored in random parts of that one's size.
    subset_sizes = None
    if role != FIT_ROLE:
        sizes = retrieval_record["roles"][FIT_ROLE]["queries"]
        subset_sizes = {query.id: int(sizes[query.id]["n"]) for query in query_set.queries}
    with_probes = role != TRAIN_ROLE
    # The probes of the role the earlier step scored are looked up in a copy of its cache:
    # that directory is another stage's output, and a probe that is not found there is a
    # difference from the earlier step, not something to fit and file.
    scratch = None
    if with_probes and role == PROBE_ROLE:
        if not (args.cache_root / spec.slug).is_dir():
            raise SystemExit(f"{args.cache_root / spec.slug} is missing: run the probes first")
        scratch = tempfile.TemporaryDirectory()
        cache = Path(scratch.name) / "probes"
        shutil.copytree(args.cache_root / spec.slug, cache)
    else:
        cache = args.cache_root / f"{spec.slug}--{role}"
    # Every place this run writes to is made and written to now. One that takes no file
    # is found before a label is read, not when the first result is to be saved.
    destinations = [args.out_dir]
    if with_probes:
        destinations.append(cache)
    if args.predictions is not None:
        destinations.append(args.predictions.parent)
    for directory in destinations:
        if not takes_files(directory):
            raise SystemExit(f"no file can be created in {directory}")
    if locked:
        kept = kept_from_the_labels(role, splits.DEFAULT_ARTIFACT_DIR, splits.DEFAULT_ACCESS_LOG)
        if kept is not None:
            raise SystemExit(f"the labels of {role} would not be handed out: {kept}")

    # Labels last: whatever else is missing or mismatched has stopped the run by now.
    train_table = labels_of(TRAIN_ROLE, train_ids)
    if role == TRAIN_ROLE:
        table = train_table
    elif not locked:
        table = labels_of(role, ids)
    else:
        assert info is not None
        attempt = {"utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                   "purpose": args.purpose.strip(), "git_commit": info["git_commit"]}  # fmt: skip
        # Created only if it does not exist: of two runs started together one stops here,
        # and a run that fails from here on leaves the file behind for the next to find.
        try:
            with open(attempt_path, "x", encoding="utf-8") as fh:
                fh.write(json.dumps(attempt, indent=2, sort_keys=True) + "\n")
        except FileExistsError:
            raise SystemExit(f"{attempt_path} exists: another evaluation has started") from None
        table = labels_of(role, ids, unlock_test=True, purpose=args.purpose)
    # Keep the complete pool for scoring. Only the fit side loses duplicate images.
    keep = np.array([training.eligible(i) for i in train_ids])
    train_table = train_table.filter(keep)
    if with_probes:
        x_train = x_train[keep]
    train_labels = {t: train_table[t].to_pylist() for t in LABEL_TYPES}
    labels = {t: table[t].to_pylist() for t in LABEL_TYPES}

    results = {
        t: evaluate.label_type(
            t, classes[t], x, matrices[t], labels[t], train_labels[t], given_choices
        )
        for t in LABEL_TYPES
    }
    retrieved = retrieval_evaluate.run(
        query_set, query_matrix, x, table, retrieval_settings, subset_sizes
    )

    run = None
    computed = 0
    if with_probes:
        data = {
            t: (len(classes[t]), defined(x_train, train_labels[t], classes[t]),
                defined(x, labels[t], classes[t]))
            for t in LABEL_TYPES
        }  # fmt: skip
        planned = probe.units(probe_config, LABEL_TYPES)
        with tqdm(total=len(planned), unit="probe", desc="linear probes") as bar:

            def on_unit(was_computed: bool) -> None:
                nonlocal computed
                computed += was_computed
                bar.update(1)

            run = probe.run_all(data, probe_config, cache, on_unit=on_unit)
        if scratch is not None:
            scratch.cleanup()
            if computed:
                raise SystemExit(
                    f"{computed} of {len(planned)} probes were not found among the finished "
                    f"ones of the earlier step: the arrays, the settings or the thread pools "
                    "differ from that step's; nothing was written"
                )

    final = evaluate.Final(role=role, labels=results, retrieval=retrieved, probes=run)
    described = {
        "model_id": spec.model_id,
        "prompts": version,
        "query_set": query_set,
        "digest": digest(query_set),
        "retrieval_settings": retrieval_settings,
    }
    record = report.summarise(final, given_choices, **described)  # type: ignore[arg-type]
    record["frozen"] = given
    record["rehearsal"] = None
    compared = ""
    if not locked:
        expected = rehearsal.references(
            "fit" if role == FIT_ROLE else "check",
            role,
            LABEL_TYPES,
            calibration=calibration_record,
            triage=triage_records,
            retrieval=retrieval_record,
            tuning=read_json(args.tuning)[version] if role == FIT_ROLE else None,
            probes=read_json(args.probes) if role == PROBE_ROLE else None,
        )
        outcome = rehearsal.compare(record, expected)
        differences = list(outcome.differences)
        passed = {"values_compared": outcome.compared}
        if run is not None and role == PROBE_ROLE:
            # Every probe as the earlier step recorded it: strength, confusion matrix, and
            # the digests of the arrays it was fitted and scored on.
            units = rehearsal.compare(
                {"units": probe.run_record(run)},
                [rehearsal.Reference(("units",), read_json(args.probe_units))],
            )
            differences += units.differences
            passed["probe_values_compared"] = units.compared
        if role == FIT_ROLE:
            # The tables of the frozen prompt set as its tuning report printed them:
            # intervals, per-class scores, confusion matrix, majority baseline.
            printed = (args.tuning_reports / f"{version}.md").read_text(encoding="utf-8")
            for t in LABEL_TYPES:
                if zero_shot.render_result(results[t].zero_shot) not in printed:
                    differences.append(
                        f"labels.{t}.zero_shot: tables differ from the tuning report"
                    )
            passed["tables_compared"] = len(LABEL_TYPES)
        if differences:
            shown = "\n".join(differences[:20])
            raise SystemExit(
                f"{len(differences)} differences from the earlier records; nothing was "
                f"written.\n{shown}"
            )
        record["rehearsal"] = passed
        compared = compared_text(passed)
    if info is not None:
        record["run"] = info
        record["access_log_before"] = logged

    notes = []
    if run is not None:
        notes.append(
            "The probes ran under these thread pools: "
            + "; ".join(run.identity["conditions"])  # type: ignore[arg-type]
            + ". Their fits stop short of the optimum and differ slightly with the number of "
            "threads (see `reports/linear_probe.md`)."
        )
    differently = {t: r.scored_differently for t, r in results.items() if r.scored_differently}
    if differently:
        notes.append(
            "The images with a defined truth are scored once with all images and once on "
            "their own (see `dsm.final.evaluate`). The two scorings gave another label for "
            + ", ".join(f"{n} `{t}` images" for t, n in differently.items())
            + "; the zero-shot tables count the first; confidence, acceptance and the table "
            "of labels hold the second."
        )
    if subset_sizes is not None:
        unsized = [r.query.id for r in retrieved if r.enough and r.subsets is None]
        if unsized:
            notes.append(
                f"For {', '.join(f'`{q}`' for q in unsized)} the pool of this role is smaller "
                f"than the pool of `{FIT_ROLE}`, so no parts of that size could be drawn."
            )
    if info is not None:
        notes.append(f"Code: commit `{info['git_commit']}`.")
    text = report.render(
        final,
        given_choices,
        **described,  # type: ignore[arg-type]
        retrieval_k=RETRIEVAL_K,
        train_role=TRAIN_ROLE,
        frozen_files=given["files"],  # type: ignore[arg-type]
        standing=[standing(role, compared, earlier, logged)],
        sized_like=None if subset_sizes is None else FIT_ROLE,
        notes=notes,
    )
    # As text before anything is written: a value JSON cannot hold stops the run with
    # nothing half-written.
    payload = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
    # The record last: it is what says that an evaluation is complete.
    if args.predictions is not None:
        tmp = args.predictions.with_name(args.predictions.name + ".tmp")
        pq.write_table(evaluate.predictions(ids, labels, results), tmp)
        os.replace(tmp, args.predictions)
    write_atomic(report_path, text)
    write_atomic(metrics_path, payload)
    fitted = "" if run is None else f", {computed} probes fitted"
    print(
        f"{role}: {len(LABEL_TYPES)} label types, {len(retrieved)} queries{fitted} -> {report_path}"
    )


if __name__ == "__main__":
    main()
