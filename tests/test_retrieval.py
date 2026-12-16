import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from dsm.data import splits
from dsm.embed import store as image_store
from dsm.embed.spec import ModelSpec
from dsm.label.zeroshot import similarities
from dsm.retrieval import evaluate, figure, metrics, queries, report, store
from dsm.schemas import BDD_BOX_CATEGORIES, box_count_column
from tests.test_tuning import load_script

DIM = 8


def test_precision_recall_and_lift_by_hand() -> None:
    # Ten images, best first; the relevant ones are at places 1, 2, 4 and 8.
    scores = np.arange(10, 0, -1, dtype=float)
    relevant = np.array([1, 1, 0, 1, 0, 0, 0, 1, 0, 0], dtype=bool)
    result = metrics.score(scores, relevant, [1, 3, 5, 10])
    assert (result.n, result.n_relevant, result.prevalence) == (10, 4, 0.4)
    assert [at.hits for at in result.at] == [1, 2, 3, 4]
    assert [at.precision for at in result.at] == pytest.approx([1, 2 / 3, 0.6, 0.4])
    assert [at.recall for at in result.at] == pytest.approx([0.25, 0.5, 0.75, 1])
    # Lift is precision over the share of relevant images; the whole pool has a lift of 1.
    assert [at.lift for at in result.at] == pytest.approx([2.5, 5 / 3, 1.5, 1])
    # Four relevant images cannot fill five or ten places.
    assert [at.ceiling for at in result.at] == [1, 1, 0.8, 0.4]
    # The order of the rows does not matter, only the scores.
    shuffle = np.random.default_rng(0).permutation(10)
    assert metrics.score(scores[shuffle], relevant[shuffle], [1, 3, 5, 10]) == result


def test_a_tied_group_counts_with_its_mean_over_all_orders() -> None:
    # One image on top, then four with equal scores of which one is relevant, then one.
    scores = np.array([9.0, 5.0, 5.0, 5.0, 5.0, 1.0])
    relevant = np.array([True, False, True, False, False, True])
    by_formula = metrics.score(scores, relevant, [1, 2, 3, 5, 6])
    assert [at.hits for at in by_formula.at] == pytest.approx([1, 1.25, 1.5, 2, 3])
    # The same numbers from listing every order of the tied group.
    tied = [1, 2, 3, 4]
    for k, at in zip([1, 2, 3, 5, 6], by_formula.at, strict=True):
        hits = [relevant[[0, *order, 5][:k]].sum() for order in itertools.permutations(tied)]
        assert at.hits == pytest.approx(np.mean(hits))
    # Stored in another order, the tied images give the same result.
    assert metrics.score(scores[::-1], relevant[::-1], [1, 2, 3, 5, 6]) == by_formula


def test_counts_describe_a_resampled_pool() -> None:
    scores = np.array([4.0, 3.0, 2.0, 1.0])
    relevant = np.array([False, True, False, True])
    group = metrics.score_groups(scores)
    assert group.tolist() == [0, 1, 2, 3]
    # The pool with the second image three times and the first not at all, written out ...
    written_out = metrics.hits_at(
        metrics.score_groups(np.array([3.0, 3.0, 3.0, 2.0, 1.0])),
        np.array([True, True, True, False, True]),
        [1, 2, 3, 4, 5],
    )
    # ... and described by counts on the original four images.
    by_counts = metrics.hits_at(group, relevant, [1, 2, 3, 4, 5], np.array([0, 3, 1, 1]))
    assert by_counts.tolist() == written_out.tolist() == [1, 2, 3, 3, 4]


def test_metrics_refuse_what_they_cannot_score() -> None:
    scores, relevant = np.array([2.0, 1.0]), np.array([True, False])
    for k in (0, 3):
        with pytest.raises(ValueError, match="between 1 and the pool size"):
            metrics.score(scores, relevant, [k])
    with pytest.raises(ValueError, match="finite"):
        metrics.score(np.array([1.0, np.nan]), relevant, [1])
    with pytest.raises(ValueError, match="non-empty vector"):
        metrics.score_groups(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="one group number"):
        metrics.hits_at(np.array([0, 1]), np.array([True]), [1])
    with pytest.raises(ValueError, match="whole and not negative"):
        metrics.hits_at(np.array([0, 1]), relevant, [1], np.array([1, -1]))
    for bad_counts in ([1.5, 1.0], [np.inf, 1.0], [np.nan, 1.0], [1 + 0.5j, 1.0], ["1", "1"]):
        with pytest.raises(ValueError, match="count"):
            metrics.hits_at(np.array([0, 1]), relevant, [1], np.array(bad_counts))
    # Scores of an unsigned type keep their order: 1 is better than 0.
    assert metrics.score_groups(np.array([0, 1, 1], dtype=np.uint8)).tolist() == [1, 0, 0]
    assert metrics.score(np.array([0, 1], dtype=np.uint8), ~relevant, [1]).at[0].hits == 1
    # No relevant image: precision is zero, recall and lift have no value.
    nothing = metrics.score(scores, np.array([False, False]), [1]).at[0]
    assert (nothing.precision, nothing.recall, nothing.lift) == (0.0, None, None)


def test_bootstrap_interval_covers_the_spread_of_resampled_pools() -> None:
    rng = np.random.default_rng(1)
    n = 400
    relevant = rng.random(n) < 0.1
    # Relevant images tend to score higher, with overlap.
    scores = rng.normal(size=n) + 2.0 * relevant
    ks = [10, 40]
    kwargs = {"resamples": 300, "level": 0.9, "seed": 5}
    first = metrics.bootstrap(scores, relevant, ks, **kwargs)
    assert first == metrics.bootstrap(scores, relevant, ks, **kwargs)
    assert first != metrics.bootstrap(scores, relevant, ks, **(kwargs | {"seed": 6}))
    point = metrics.score(scores, relevant, ks)
    assert first.lift is not None
    for position, at in enumerate(point.at):
        low, high = first.precision[position]
        assert 0 <= low <= at.precision <= high <= 1
        lift_low, lift_high = first.lift[position]
        assert at.lift is not None and lift_low < at.lift < lift_high
    assert first.precision[1][0] < first.precision[1][1]
    # The same resamples, written out image by image: every one is ranked on its own and
    # its lift uses its own share of relevant images.
    draws = np.random.default_rng(5)
    precision_by_hand, lift_by_hand = [], []
    for _ in range(300):
        rows = draws.integers(0, n, size=n)
        resampled = metrics.score(scores[rows], relevant[rows], ks)
        precision_by_hand.append([at.precision for at in resampled.at])
        lift_by_hand.append([at.lift for at in resampled.at])
    for position in range(len(ks)):
        for got, by_hand in (
            (first.precision[position], np.array(precision_by_hand)[:, position]),
            (first.lift[position], np.array(lift_by_hand, dtype=float)[:, position]),
        ):
            assert got == pytest.approx(tuple(np.quantile(by_hand, [0.05, 0.95])))
    # A wider level gives a wider interval.
    wider = metrics.bootstrap(scores, relevant, ks, **(kwargs | {"level": 0.99}))
    assert wider.precision[1][0] <= first.precision[1][0]
    assert wider.precision[1][1] >= first.precision[1][1]
    # With two relevant images some resampled pools hold none: lift gets no interval.
    rare = np.zeros(n, dtype=bool)
    rare[:2] = True
    assert metrics.bootstrap(scores, rare, ks, **kwargs).lift is None
    for bad in ({"resamples": 0}, {"level": 1.0}):
        with pytest.raises(ValueError):
            metrics.bootstrap(scores, relevant, ks, **(kwargs | bad))


QUERY_SET = queries.QuerySet.model_validate(
    {
        "version": "q0",
        "queries": [
            {
                "id": "train",
                "description": "A train.",
                "texts": ["a train", "a train on tracks"],
                "boxes": [{"any_of": ["train"]}],
            },
            {
                "id": "fog_person",
                "description": "Fog and a pedestrian.",
                "texts": ["people in fog", "a pedestrian on a foggy road"],
                "attributes": {"weather": ["foggy"]},
                "boxes": [{"any_of": ["person"]}],
            },
        ],
    }
)


def encode(texts: list[str]) -> np.ndarray:
    """A stand-in text encoder: sentences about trains point along the first axis, the
    others along the second, each with a little of its own direction."""
    rows = np.zeros((len(texts), DIM), dtype=np.float32)
    for row, text in zip(rows, texts, strict=True):
        row[0 if "train" in text else 1] = 1.0
        row[3 + len(text) % 4] = 0.1
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def pool(n: int, trains: tuple[int, ...] = (0, 1, 5)) -> tuple[np.ndarray, pa.Table]:
    """``n`` images. The train query ranks them in row order, the fog query in reverse.

    Trains are in the rows ``trains``. The last four rows are foggy and every even row has a
    pedestrian; row n - 6 has a pedestrian and no weather label.
    """
    t = np.arange(n) / n
    images = np.zeros((n, DIM), dtype=np.float32)
    images[:, 0], images[:, 1], images[:, 2] = 1 - t, t, 1.0
    images /= np.linalg.norm(images, axis=1, keepdims=True)
    weather = ["clear"] * n
    weather[n - 4 :] = ["foggy"] * 4
    weather[n - 6] = "undefined"
    columns: dict[str, list[object]] = {
        "image_id": [f"img-{i:03d}" for i in range(n)],
        "weather": list(weather),
        "timeofday": ["daytime"] * n,
        "scene": ["highway"] * n,
    }
    for category in BDD_BOX_CATEGORIES:
        columns[box_count_column(category)] = [0] * n
    columns["n_train"] = [int(i in trains) for i in range(n)]
    columns["n_person"] = [int(i % 2 == 0) for i in range(n)]
    return images, pa.table(columns)


SETTINGS = evaluate.Settings(
    ks=(1, 3, 5), min_relevant=3, resamples=50, level=0.9, seed=0, subset_draws=30
)


def test_query_store_round_trip_and_what_it_refuses(tmp_path: Path) -> None:
    path = store.query_store_path(tmp_path, "Model--tag", "q0")
    assert path == tmp_path / "Model--tag" / "queries-q0.parquet"
    assert store.write_query_store(path, QUERY_SET, "model", encode) == 4
    assert [p.name for p in path.parent.iterdir()] == ["queries-q0.parquet"]
    matrix = store.read_query_matrix(path, QUERY_SET, "model")
    assert matrix.shape == (2, DIM)
    assert np.linalg.norm(matrix, axis=1) == pytest.approx([1.0, 1.0])
    # Each row is the normalised mean of its query's sentences, in the order of the set.
    for row, query in zip(matrix, QUERY_SET.queries, strict=True):
        mean = encode(query.texts).astype(np.float64).mean(axis=0)
        assert row == pytest.approx(mean / np.linalg.norm(mean), abs=1e-6)

    with pytest.raises(ValueError, match="holds text embeddings of 'model', not of 'other'"):
        store.read_query_matrix(path, QUERY_SET, "other")
    renamed = QUERY_SET.model_copy(update={"version": "q9"})
    with pytest.raises(ValueError, match="holds query version 'q0', not 'q9'"):
        store.read_query_matrix(path, renamed, "model")
    # The same version with the queries in another order, or with one sentence changed
    # while every id and the order stay as they were.
    turned = queries.QuerySet.model_validate(
        QUERY_SET.model_dump() | {"queries": [q.model_dump() for q in reversed(QUERY_SET.queries)]}
    )
    reworded = QUERY_SET.model_dump()
    reworded["queries"][1]["texts"][1] = "a pedestrian on a road in fog"
    for changed in (turned, queries.QuerySet.model_validate(reworded)):
        with pytest.raises(ValueError, match="does not hold the sentences"):
            store.read_query_matrix(path, changed, "model")
    # A file written by an earlier way of encoding texts.
    old = pq.read_table(path)
    stale = tmp_path / "stale.parquet"
    pq.write_table(
        old.replace_schema_metadata(dict(old.schema.metadata) | {b"encoding_revision": b"1"}),
        stale,
    )
    with pytest.raises(ValueError, match="text encoding revision '1'"):
        store.read_query_matrix(stale, QUERY_SET, "model")
    for bad in (
        lambda texts: encode(texts)[:-1],
        lambda texts: np.full((len(texts), DIM), np.nan, dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            store.write_query_store(tmp_path / "bad.parquet", QUERY_SET, "model", bad)
    assert not (tmp_path / "bad.parquet").exists()


def test_run_scores_each_query_on_the_images_its_labels_answer() -> None:
    images, table = pool(40)
    matrix = np.stack([store.ensemble(encode(q.texts)) for q in QUERY_SET.queries])
    train, fog = evaluate.run(QUERY_SET, matrix, images, table, SETTINGS)
    # Trains in rows 0, 1 and 5, ranked in row order: one, two, two among the first 1, 3, 5.
    assert (train.scores.n, train.n_unknown, train.scores.n_relevant) == (40, 0, 3)
    assert [at.hits for at in train.scores.at] == [1, 2, 2]
    assert train.scores.at[1].lift == pytest.approx((2 / 3) / (3 / 40))
    assert train.enough and train.intervals is not None
    assert len(train.intervals.precision) == 3
    # Fog: rows 39 to 36 are foggy and the even ones have a pedestrian. Row 34 has no
    # weather label and a pedestrian, so it is left out; row 35 has neither and stays.
    assert (fog.scores.n, fog.n_unknown, fog.scores.n_relevant) == (39, 1, 2)
    assert [at.hits for at in fog.scores.at] == [0, 1, 2]
    # Two relevant images are fewer than the three the settings ask for: counts only.
    assert not fog.enough and fog.intervals is None

    together = evaluate.budgets([train, fog])
    assert [(b.k, b.reviewed, b.found) for b in together] == [(1, 2, 1), (3, 6, 3), (5, 10, 4)]
    assert together[1].expected_at_random == pytest.approx(3 * 3 / 40 + 3 * 2 / 39)
    assert together[1].ratio == pytest.approx(3 / (9 / 40 + 6 / 39))

    # Random parts of the pool: all of it gives the pool's own counts, whatever the draw.
    whole = evaluate.run(
        QUERY_SET, matrix, images, table, SETTINGS, {"train": 40, "fog_person": 39}
    )
    assert [result.scores for result in whole] == [train.scores, fog.scores]
    assert whole[0].subsets is not None and whole[0].subsets.draws == SETTINGS.subset_draws
    assert list(whole[0].subsets.mean) == [at.hits for at in train.scores.at]
    assert whole[0].subsets.central == tuple((at.hits, at.hits) for at in train.scores.at)
    # The fog query has counts only in this pool, so it gets no summary over parts either.
    assert whole[1].subsets is None
    # A pool smaller than the size asked for has no parts of that size: none, and no error.
    larger = evaluate.run(
        QUERY_SET, matrix, images, table, SETTINGS, {"train": 41, "fog_person": 5}
    )
    assert larger[0].subsets is None and larger[0].scores == train.scores
    assert larger[0].intervals == whole[0].intervals
    # Half of it, against the same draws written out: each part is ranked on its own.
    half = evaluate.run(QUERY_SET, matrix, images, table, SETTINGS, {"train": 20, "fog_person": 20})
    assert half[0].subsets is not None and half[0].subsets.size == 20 and half[1].subsets is None
    answer = queries.truth(QUERY_SET.queries[0], table)
    similarity = similarities(images, matrix)[:, 0]
    draws = np.random.default_rng((SETTINGS.seed, 0, 1))
    by_hand = []
    for _ in range(SETTINGS.subset_draws):
        rows = draws.choice(40, size=20, replace=False)
        part = metrics.score(similarity[rows], answer.relevant[rows], SETTINGS.ks)
        by_hand.append([at.hits for at in part.at])
    drawn = np.array(by_hand)
    assert half[0].subsets.mean == pytest.approx(tuple(drawn.mean(axis=0)))
    # The range goes outwards from the central 90% to counts that were drawn; it is not the
    # smallest and largest count.
    expected = tuple(
        (
            float(np.quantile(column, 0.05, method="lower")),
            float(np.quantile(column, 0.95, method="higher")),
        )
        for column in drawn.T
    )
    assert half[0].subsets.central == expected
    assert expected != tuple((column.min(), column.max()) for column in drawn.T)
    # Half the pool holds half the trains on average, so its first five hold fewer than two.
    assert 1.0 < half[0].subsets.mean[2] < 2.0

    with pytest.raises(ValueError, match="one embedding per row"):
        evaluate.run(QUERY_SET, matrix, images[:-1], table, SETTINGS)
    with pytest.raises(ValueError, match="one row of the query matrix per query"):
        evaluate.run(QUERY_SET, matrix[:1], images, table, SETTINGS)


def test_settings_are_checked() -> None:
    for bad in (
        {"ks": ()},
        {"ks": (0, 5)},
        {"ks": (5, 3)},
        {"ks": (3, 3)},
        {"min_relevant": 0},
        {"resamples": 0},
        {"subset_draws": 0},
        {"level": 0.0},
    ):
        with pytest.raises(ValueError):
            evaluate.Settings(**({"ks": (1, 3), "min_relevant": 2} | bad))  # type: ignore[arg-type]


def results_of(
    n: int, trains: tuple[int, ...] = (0, 1, 5), sizes: dict[str, int] | None = None
) -> list[evaluate.QueryResult]:
    images, table = pool(n, trains)
    matrix = np.stack([store.ensemble(encode(q.texts)) for q in QUERY_SET.queries])
    return evaluate.run(QUERY_SET, matrix, images, table, SETTINGS, sizes)


def test_report_and_record_state_counts_rates_and_what_is_left_out() -> None:
    # The larger pool has a train in every second of its first 24 rows.
    # It is also scored in random parts of the size of the smaller one.
    results = {
        "dev": results_of(40),
        "probe_train": results_of(60, tuple(range(0, 24, 2)), {"train": 40, "fog_person": 39}),
    }
    text = report.render(
        results,
        SETTINGS,
        model_id="model",
        query_set=QUERY_SET,
        digest="d" * 64,
        sized_like={"probe_train": "dev"},
        figure="figures/r.png",
        figure_k=3,
        notes=["A note from the config."],
    )
    assert (
        "Encoder: `model`. Query set: `q0`, 2 queries (SHA-256 of its definition: "
        "`dddddddddddddddd`). Pools: `dev`, `probe_train`." in text
    )
    assert "| `train` | at least 1 box of train | “a train”<br>“a train on tracks” |" in text
    assert "| `fog_person` | weather is foggy; at least 1 box of person |" in text
    assert "](figures/r.png)" in text and "- A note from the config." in text
    # Counts for every query; the fog query leaves one image out in each pool.
    assert "| `train` | 40 | 0 | 3 | 7.500 | 1 | 2 | 2 | 66.67 |" in text
    # Two relevant images: counts only, no share of the pool and no recall.
    assert "| `fog_person` | 39 | 1 | 2 | n/a | 0 | 1 | 2 | n/a |" in text
    assert "| `fog_person` | 59 | 1 | 2 | n/a | 0 | 1 | 2 | n/a |" in text
    assert "5.128" not in text and "3.390" not in text
    assert "Fewer than 5 relevant images exist for `train` (3), `fog_person` (2)" in text
    # Rates and intervals only where the pool holds enough relevant images.
    train = results["dev"][0]
    assert train.intervals is not None
    low, high = train.intervals.precision[1]
    assert f"66.7 ({100 * low:.1f} to {100 * high:.1f})" in text
    # Three trains: some resampled pools hold none, so the lift is given without interval.
    assert train.intervals.lift is None
    assert text.count(" | 13.3 | 8.9 | 5.3 |") == 1
    # Twelve trains: precision and lift both have intervals.
    many = results["probe_train"][0]
    assert many.intervals is not None and many.intervals.lift is not None
    assert [at.hits for at in many.scores.at] == [1, 2, 3]
    lift_low, lift_high = many.intervals.lift[2]
    assert f"| {3 / 5 / (12 / 60):.1f} ({lift_low:.1f} to {lift_high:.1f}) |" in text
    # The query table and one count row per pool; no row among the smaller parts.
    assert text.count("| `fog_person` |") == 3
    assert (
        text.count("Counts only, fewer than 3 relevant images in this pool: `fog_person` (2).") == 2
    )
    assert "| 3 | 6 | 3 | 0.4 | 7.9 |" in text

    # The larger pool in parts of the smaller one's size.
    parts = many.subsets
    assert parts is not None and (parts.size, parts.draws) == (40, 30)
    assert text.count("### The same pool, smaller") == 1
    assert "each with as many images as the query's pool in `dev`" in text
    cells = " | ".join(
        f"{at.hits:g}, {mean:.1f} ({low_:g} to {high_:g})"
        for at, mean, (low_, high_) in zip(many.scores.at, parts.mean, parts.central, strict=True)
    )
    assert f"| `train` | 40 | {cells} |" in text
    assert results["probe_train"][1].subsets is None
    assert "Queries with counts only in this pool are left out." in text
    more = [
        sum(r.scores.at[i].hits > r.subsets.mean[i] for r in results["probe_train"] if r.subsets)
        for i in range(3)
    ]
    assert (
        "in the mean of its parts: "
        f"{more[0]} of 1 at k = 1, {more[1]} of 1 at k = 3, {more[2]} of 1 at k = 5." in text
    )
    inside = [
        sum(
            r.subsets.central[i][0] <= d.scores.at[i].hits <= r.subsets.central[i][1]
            for r, d in zip(results["probe_train"], results["dev"], strict=True)
            if r.subsets
        )
        for i in range(3)
    ]
    assert (
        "Queries whose count in `dev` lies within that range of the parts: "
        f"{inside[0]} of 1 at k = 1, {inside[1]} of 1 at k = 3, {inside[2]} of 1 at k = 5." in text
    )

    record = report.summarise(
        results, SETTINGS, model_id="model", query_set=QUERY_SET, digest="d" * 64
    )
    assert (record["encoder"], record["queries"]) == ("model", "q0")
    assert record["queries_sha256"] == "d" * 64
    assert record["settings"] == {
        "ks": [1, 3, 5], "min_relevant": 3, "resamples": 50, "level": 0.9, "seed": 0,
        "subset_draws": 30,
    }  # fmt: skip
    written = json.loads(json.dumps(record, allow_nan=False))
    dev = written["roles"]["dev"]
    assert dev["queries"]["train"]["n_relevant"] == 3
    at = dev["queries"]["train"]["at"][1]
    assert (at["k"], at["hits"], at["ceiling"]) == (3, 2, 1)
    assert at["precision_interval"] == [low, high]
    assert at["lift_interval"] is None
    stored = written["roles"]["probe_train"]["queries"]["train"]["at"][2]
    assert stored["lift_interval"] == [lift_low, lift_high]
    assert dev["queries"]["train"]["subsets"] is None
    assert written["roles"]["probe_train"]["queries"]["train"]["subsets"] == {
        "size": 40,
        "draws": 30,
        "hits_mean": list(parts.mean),
        "hits_central": [list(c) for c in parts.central],
    }
    # Counts only for the fog query: its counts are there, every share and rate is null.
    assert written["roles"]["probe_train"]["queries"]["fog_person"]["subsets"] is None
    fog = dev["queries"]["fog_person"]
    assert (fog["n"], fog["n_unknown"], fog["n_relevant"]) == (39, 1, 2)
    assert fog["prevalence"] is None
    assert [a["hits"] for a in fog["at"]] == [0, 1, 2]
    for a in fog["at"]:
        rates = ("precision", "ceiling", "recall", "lift", "precision_interval", "lift_interval")
        assert {a[name] for name in rates} == {None}
    assert dev["queries"]["train"]["prevalence"] == 3 / 40
    assert dev["together"][1] == {
        "k": 3, "reviewed": 6, "found": 3,
        "expected_at_random": pytest.approx(9 / 40 + 6 / 39),
        "ratio": pytest.approx(3 / (9 / 40 + 6 / 39)),
    }  # fmt: skip

    # Without a figure the report has no image.
    plain = report.render(
        {"dev": results["dev"]}, SETTINGS, model_id="model", query_set=QUERY_SET, digest="d" * 64
    )
    assert "![" not in plain and "## Notes" not in plain
    assert "The same pool, smaller" not in plain


def test_figure_is_written_and_refuses_what_it_cannot_draw(tmp_path: Path) -> None:
    panels = {"small": results_of(40), "large": results_of(60)}
    path = tmp_path / "deep" / "retrieval.png"
    figure.retrieval_figure(panels, path, title="t", k=3)
    first = path.read_bytes()
    assert first.startswith(b"\x89PNG")
    figure.retrieval_figure(panels, path, title="t", k=3)
    assert path.read_bytes() == first
    with pytest.raises(ValueError, match="no result at k = 4"):
        figure.retrieval_figure(panels, path, title="t", k=4)
    with pytest.raises(ValueError, match="same queries in the same order"):
        figure.retrieval_figure(
            {"a": panels["small"], "b": panels["large"][::-1]}, path, title="t", k=3
        )
    with pytest.raises(ValueError, match="at least one panel"):
        figure.retrieval_figure({}, path, title="t", k=3)


class RetrievalRun:
    """Two pools on disk, the query embeddings, and the script's command line for them."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.spec = ModelSpec(name="Model-A", pretrained="tag", resize_mode="squash")
        self.root = tmp_path
        self.tables: dict[str, pa.Table] = {}
        for role, n in (("dev", 60), ("probe_train", 90)):
            images, table = pool(n)
            self.tables[role] = table
            self.write_store(role, table["image_id"].to_pylist(), images, self.spec)
        (tmp_path / "queries").mkdir()
        (tmp_path / "queries" / "q0.yaml").write_text(yaml.safe_dump(QUERY_SET.model_dump()))
        self.query_path = store.query_store_path(tmp_path / "text", self.spec.text_slug, "q0")
        store.write_query_store(self.query_path, QUERY_SET, self.spec.text_model_id, encode)
        self.reads: list[tuple[str, str, dict[str, object]]] = []
        monkeypatch.setattr(splits, "load_labels", self.load_labels)
        (tmp_path / "embed.yaml").write_text(yaml.safe_dump({"selected": self.spec.model_dump()}))
        self.config = {
            "queries": "q0",
            "queries_sha256": queries.digest(QUERY_SET),
            "subsets": {"draws": 10},
            "ks": [1, 3, 50],
            "min_relevant": 3,
            "seed": 0,
            "bootstrap": {"resamples": 20, "level": 0.9},
            "notes": ["How the settings came about."],
        }
        self.write_config()
        self.out = tmp_path / "out"
        self.command = [
            *("--encoder", str(tmp_path / "embed.yaml")),
            *("--config", str(tmp_path / "retrieval.yaml")),
            *("--queries-dir", str(tmp_path / "queries")),
            *("--embeddings-root", str(tmp_path / "embeddings")),
            *("--text-root", str(tmp_path / "text")),
            *("--report", str(self.out / "retrieval.md")),
            *("--metrics", str(self.out / "retrieval.json")),
            *("--figure", str(self.out / "figures" / "retrieval.png")),
        ]
        self.script = load_script("retrieval")

    def write_config(self, **changes: object) -> None:
        (self.root / "retrieval.yaml").write_text(yaml.safe_dump(self.config | changes))

    def write_store(
        self, role: str, ids: list[str], images: np.ndarray, stored_as: ModelSpec
    ) -> None:
        store_dir = self.root / "embeddings" / self.spec.slug / role
        image_store.init_store(store_dir, image_store.store_meta(stored_as.model_id, DIM, ids, 500))
        image_store.write_shard(store_dir, 0, ids, images)
        image_store.finalize(store_dir)

    def load_labels(self, kind: str, role: str, **kwargs: object) -> pa.Table:
        self.reads.append((kind, role, kwargs))
        return self.tables[role]


def test_retrieval_script_reads_dev_and_training_labels_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = RetrievalRun(tmp_path, monkeypatch)
    run.script.main(run.command)
    # No test labels, and nothing that would unlock them.
    assert run.reads == [("image_labels", "dev", {}), ("image_labels", "probe_train", {})]
    record = json.loads((run.out / "retrieval.json").read_text())
    assert (record["encoder"], record["queries"]) == (run.spec.model_id, "q0")
    assert record["queries_sha256"] == queries.digest(QUERY_SET)
    assert list(record["roles"]) == ["dev", "probe_train"]
    # The larger pool is also scored in parts of the size of the smaller one, per query.
    small, large = (record["roles"][role]["queries"] for role in ("dev", "probe_train"))
    assert {q: e["subsets"] for q, e in small.items()} == {"train": None, "fog_person": None}
    assert (large["train"]["subsets"]["size"], large["train"]["subsets"]["draws"]) == (60, 10)
    assert large["fog_person"]["subsets"] is None  # counts only
    for role, n in (("dev", 60), ("probe_train", 90)):
        by_query = record["roles"][role]["queries"]
        assert (by_query["train"]["n"], by_query["train"]["n_relevant"]) == (n, 3)
        assert [at["hits"] for at in by_query["train"]["at"]] == [1, 2, 3]
        # Fifty results cannot hold more than the three trains there are.
        assert by_query["train"]["at"][2]["ceiling"] == 3 / 50
        # Two relevant images are below the three the config asks for: counts only.
        assert by_query["fog_person"]["prevalence"] is None
        assert (by_query["fog_person"]["n"], by_query["fog_person"]["n_unknown"]) == (n - 1, 1)
        assert [at["hits"] for at in by_query["fog_person"]["at"]] == [0, 1, 2]
    text = (run.out / "retrieval.md").read_text()
    assert "](figures/retrieval.png)" in text and "- How the settings came about." in text
    assert "## Pool `dev`" in text and "## Pool `probe_train`" in text
    first = {p.name: p.read_bytes() for p in sorted(run.out.rglob("*")) if p.is_file()}
    assert sorted(first) == ["retrieval.json", "retrieval.md", "retrieval.png"]
    run.script.main(run.command)
    assert {p.name: p.read_bytes() for p in sorted(run.out.rglob("*")) if p.is_file()} == first


def test_retrieval_script_refuses_inputs_that_do_not_belong_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = RetrievalRun(tmp_path, monkeypatch)
    # The figure shows the first fifty results; a config without them is refused.
    run.write_config(ks=[1, 3])
    with pytest.raises(SystemExit, match="must list k = 50"):
        run.script.main(run.command)
    run.write_config()
    # A query set that is not the one the config pins.
    run.write_config(queries_sha256="0" * 64)
    with pytest.raises(SystemExit, match="is not the one .* pins"):
        run.script.main(run.command)
    run.write_config()
    # Query embeddings of another text encoder.
    store.write_query_store(run.query_path, QUERY_SET, "another:encoder", encode)
    with pytest.raises(ValueError, match="holds text embeddings of 'another:encoder'"):
        run.script.main(run.command)
    store.write_query_store(run.query_path, QUERY_SET, run.spec.text_model_id, encode)
    # A label table that lists other images than the store.
    images, table = pool(60)
    run.tables["dev"] = table.set_column(
        0, "image_id", pa.array([f"other-{i:03d}" for i in range(60)])
    )
    with pytest.raises(SystemExit, match="list different images"):
        run.script.main(run.command)
    run.tables["dev"] = table
    # An image store of another encoder under the selected encoder's directory.
    other = ModelSpec(name="Model-B", pretrained="tag", resize_mode="squash")
    import shutil

    shutil.rmtree(run.root / "embeddings" / run.spec.slug / "dev")
    run.write_store("dev", table["image_id"].to_pylist(), images, other)
    with pytest.raises(image_store.StoreMismatchError):
        run.script.main(run.command)
    assert not run.out.exists()
