import dataclasses
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import yaml
from sklearn.exceptions import ConvergenceWarning

from dsm.data import splits
from dsm.embed import store
from dsm.embed.spec import ModelSpec
from dsm.label import probe, probe_report, textstore
from dsm.label.prompts import LABEL_TYPES, scoreable_classes
from tests.test_selection import DIM, PROMPTS, image_for, one_hot_text_encoder, text_path
from tests.test_tuning import load_script

CONFIG = probe.ProbeConfig(budgets=(4, 8), seeds=2, alphas=(1.0, 0.01), folds=2)


def clusters(
    n_per_class: list[int], seed: int, spread: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Points around one corner of the unit cube per class, far apart relative to ``spread``."""
    rng = np.random.default_rng(seed)
    x, y = [], []
    for c, n in enumerate(n_per_class):
        centre = np.zeros(len(n_per_class))
        centre[c] = 1.0
        x.append(centre + spread * rng.normal(size=(n, len(n_per_class))))
        y += [c] * n
    return np.concatenate(x).astype(np.float32), np.array(y, dtype=np.int64)


def test_sample_takes_up_to_k_per_class_without_replacement() -> None:
    y = np.array([0] * 10 + [1] * 3 + [2] * 6)
    rows = probe.sample_per_class(y, 3, 5, np.random.default_rng(0))
    assert np.bincount(y[rows], minlength=3).tolist() == [5, 3, 5]  # class 1 has only 3
    assert rows.tolist() == sorted(set(rows.tolist()))
    assert probe.sample_per_class(y, 3, 5, np.random.default_rng(0)).tolist() == rows.tolist()
    assert probe.sample_per_class(y, 3, 5, np.random.default_rng(1)).tolist() != rows.tolist()
    assert probe.sample_per_class(y, 3, None, np.random.default_rng(0)).tolist() == list(range(19))


def test_alpha_is_chosen_inside_the_sample_and_ties_go_to_the_stronger() -> None:
    x, y = clusters([12, 12, 12], seed=0)
    best, scores = probe.choose_alpha(x, y, 3, alphas=(0.01, 1.0, 0.1), folds=3, seed=0)
    # Every strength separates these clusters perfectly, so the strongest one is kept.
    assert scores == {0.01: 1.0, 1.0: 1.0, 0.1: 1.0}
    assert best == 1.0


def test_alpha_choice_follows_the_cross_validation_score() -> None:
    # Separable but unequal classes: a penalty this strong leaves the weights near zero, so
    # only the unpenalised intercept is left and every point is given to the larger class.
    x, y = clusters([30, 10], seed=3)
    best, scores = probe.choose_alpha(x, y, 2, alphas=(1e4, 1e-2), folds=3, seed=0)
    assert scores[1e-2] == 1.0
    # Held-out folds of 14, 13 and 13 points with 10 of the larger class each: its F1 is
    # 20/24, 20/23, 20/23, the other class scores 0, and the macro F1 is half of that.
    assert scores[1e4] == pytest.approx((20 / 24 + 2 * 20 / 23) / 6)
    assert best == 1e-2


def test_a_class_smaller_than_the_number_of_folds_is_refused() -> None:
    x, y = clusters([6, 2], seed=0)
    with pytest.raises(ValueError, match="2 training examples, fewer than 3 folds"):
        probe.choose_alpha(x, y, 2, alphas=(1.0,), folds=3, seed=0)
    # A class that is absent altogether is the same problem.
    with pytest.raises(ValueError, match="0 training examples"):
        probe.choose_alpha(x, y, 3, alphas=(1.0,), folds=2, seed=0)


def test_a_fit_that_does_not_converge_is_an_error() -> None:
    x, y = clusters([30, 30, 30], seed=1, spread=0.6)
    with pytest.raises(ConvergenceWarning):
        probe.choose_alpha(x, y, 3, alphas=(1e-6,), folds=3, seed=0, max_iter=1)


def test_probe_is_fitted_on_the_sample_and_scored_on_the_evaluation_rows() -> None:
    train = clusters([20, 20, 5], seed=0)
    evaluation = clusters([7, 4, 3], seed=1)
    result = probe.run_probe("weather", 3, train, evaluation, 8, 0, CONFIG)
    assert (result.label_type, result.budget, result.seed) == ("weather", 8, 0)
    assert result.train_per_class == (8, 8, 5) and result.n_train == 21
    assert result.matrix.tolist() == [[7, 0, 0], [0, 4, 0], [0, 0, 3]]
    assert result.accuracy == result.macro_f1 == 1.0
    assert set(result.cv_macro_f1) == {"1.0", "0.01"}
    assert result.alpha in CONFIG.alphas


def test_units_cover_every_budget_and_seed_and_the_full_set_once() -> None:
    planned = probe.units(CONFIG, ["weather", "scene"])
    assert planned[:5] == [
        ("weather", 4, 0),
        ("weather", 4, 1),
        ("weather", 8, 0),
        ("weather", 8, 1),
        ("weather", None, 0),
    ]
    assert len(planned) == 2 * (2 * 2 + 1)


def test_fits_see_the_sample_only_and_folds_never_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Follow every row into every fit and every prediction of one probe."""
    train = clusters([20, 20, 9], seed=0)
    evaluation = clusters([5, 5, 5], seed=1)
    train_row = {row.tobytes(): i for i, row in enumerate(train[0])}
    eval_row = {row.tobytes(): i for i, row in enumerate(evaluation[0])}
    assert len(train_row) == 49 and len(eval_row) == 15 and not set(train_row) & set(eval_row)
    fits: list[tuple[float, frozenset[int]]] = []
    predictions: list[tuple[str, frozenset[int]]] = []
    real_fit, real_predict = probe._fit, probe._predict

    def spy_fit(x: np.ndarray, y: np.ndarray, alpha: float, max_iter: int, tol: float) -> object:
        # A row that is not a training row would be a KeyError here.
        fits.append((alpha, frozenset(train_row[row.tobytes()] for row in x)))
        assert tol == CONFIG.tol
        return real_fit(x, y, alpha, max_iter, tol)

    def spy_predict(model: object, x: np.ndarray) -> np.ndarray:
        keys = [row.tobytes() for row in x]
        if all(key in train_row for key in keys):
            predictions.append(("train", frozenset(train_row[key] for key in keys)))
        else:
            predictions.append(("eval", frozenset(eval_row[key] for key in keys)))
        return real_predict(model, x)  # type: ignore[arg-type]

    monkeypatch.setattr(probe, "_fit", spy_fit)
    monkeypatch.setattr(probe, "_predict", spy_predict)
    probe.run_probe("weather", 3, train, evaluation, 8, 1, CONFIG)

    sample = frozenset(probe.sample_per_class(train[1], 3, 8, np.random.default_rng(1)).tolist())
    assert len(sample) == 24
    n_alphas, folds = len(CONFIG.alphas), CONFIG.folds
    cv_fits, (final_alpha, final_rows) = fits[:-1], fits[-1]
    cv_predictions, (final_role, final_predicted) = predictions[:-1], predictions[-1]
    assert len(cv_fits) == len(cv_predictions) == folds * n_alphas
    held_out = []
    for fold in range(folds):
        calls = range(fold * n_alphas, (fold + 1) * n_alphas)
        # Every strength is tried on the same split.
        assert [cv_fits[i][0] for i in calls] == list(CONFIG.alphas)
        (fitted,) = {cv_fits[i][1] for i in calls}
        (role_and_rows,) = {cv_predictions[i] for i in calls}
        assert role_and_rows[0] == "train"
        assert not fitted & role_and_rows[1] and fitted | role_and_rows[1] == sample
        held_out.append(role_and_rows[1])
    # The held-out parts are disjoint and together are the sample.
    assert sum(len(part) for part in held_out) == len(sample)
    assert frozenset().union(*held_out) == sample
    # The probe that is scored is fitted on the whole sample, on nothing else, and is
    # scored on exactly the evaluation rows.
    assert final_rows == sample and final_alpha in CONFIG.alphas
    assert (final_role, final_predicted) == ("eval", frozenset(range(15)))


def run_counting(
    data: dict[str, tuple[int, probe.Pair, probe.Pair]],
    cache: Path,
    config: probe.ProbeConfig = CONFIG,
) -> tuple[list[probe.ProbeResult], list[bool]]:
    seen: list[bool] = []
    return probe.run_all(data, config, cache, on_unit=seen.append).results, seen


def test_finished_units_are_reused_only_for_the_same_arrays_settings_and_procedure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weather = (3, clusters([20, 20, 9], seed=0), clusters([5, 5, 5], seed=1))
    scene = (2, clusters([15, 15], seed=2), clusters([6, 6], seed=3))
    data = {"weather": weather, "scene": scene}
    first, seen = run_counting(data, tmp_path)
    assert seen == [True] * 10
    assert sorted(p.name for p in tmp_path.iterdir())[-1] == "weather--full--seed0.json"
    again, seen = run_counting(data, tmp_path)
    assert seen == [False] * 10 and again == first
    assert not list(tmp_path.glob("*.tmp"))

    def changed(index: int, pair: int, array: int) -> dict[str, tuple[int, probe.Pair, probe.Pair]]:
        """The same data with one value of one array of ``weather`` changed."""
        arrays = [list(weather[1]), list(weather[2])]
        copy = arrays[pair][array].copy()
        copy[index] = copy[index] + 1 if array == 1 else copy[index] * 0.5
        arrays[pair][array] = copy % 3 if array == 1 else copy
        return {"weather": (3, (*arrays[0],), (*arrays[1],)), "scene": scene}  # type: ignore[dict-item]

    # One changed value anywhere in the fitted or scored arrays of a label type recomputes
    # that label type, and only that one; going back to the original does so again.
    for pair, array in ((0, 0), (0, 1), (1, 0), (1, 1)):
        _, seen = run_counting(changed(3, pair, array), tmp_path)
        assert seen == [True] * 5 + [False] * 5, (pair, array)
        _, seen = run_counting(data, tmp_path)
        assert seen == [True] * 5 + [False] * 5

    # The same labels in the same order, but belonging to other rows: what is left of
    # [a, undefined, b] and of [undefined, a, b] after dropping the undefined image.
    x, y = weather[1]
    keep_first = np.ones(len(y), dtype=bool)
    keep_first[1] = False
    keep_second = np.ones(len(y), dtype=bool)
    keep_second[0] = False
    assert y[0] == y[1] and (y[keep_first] == y[keep_second]).all()
    _, seen = run_counting({"weather": (3, (x[keep_first], y[keep_first]), weather[2])}, tmp_path)
    assert seen == [True] * 5
    _, seen = run_counting({"weather": (3, (x[keep_second], y[keep_second]), weather[2])}, tmp_path)
    assert seen == [True] * 5

    # Other settings or another procedure: nothing is reused.
    _, seen = run_counting(data, tmp_path)
    assert seen == [True] * 5 + [False] * 5
    for other in (
        probe.ProbeConfig(budgets=(4, 8), seeds=2, alphas=(1.0, 0.01), folds=2, tol=1e-3),
        probe.ProbeConfig(budgets=(4, 8), seeds=2, alphas=(1.0, 0.01), folds=2, threads=1),
        probe.ProbeConfig(budgets=(4, 8), seeds=2, alphas=(1.0, 0.1), folds=2),
    ):
        _, seen = run_counting(data, tmp_path, config=other)
        assert seen == [True] * 10
    _, seen = run_counting(data, tmp_path, config=other)
    assert seen == [False] * 10
    monkeypatch.setattr(probe, "procedure_fingerprint", lambda: "another procedure")
    _, seen = run_counting(data, tmp_path, config=other)
    assert seen == [True] * 10
    monkeypatch.undo()
    _, seen = run_counting(data, tmp_path, config=other)
    assert seen == [True] * 10  # the files were last written by the other procedure
    # A unit that was removed is the only one computed again.
    probe.unit_path(tmp_path, "scene", None, 0).unlink()
    _, seen = run_counting(data, tmp_path, config=other)
    assert seen == [False] * 9 + [True]


def test_the_thread_pools_in_effect_are_part_of_the_identity(tmp_path: Path) -> None:
    from threadpoolctl import threadpool_limits

    data = {"scene": (2, clusters([15, 15], seed=2), clusters([6, 6], seed=3))}
    two = probe.ProbeConfig(budgets=(4,), seeds=1, alphas=(1.0,), folds=2, threads=2)
    one = probe.ProbeConfig(budgets=(4,), seeds=1, alphas=(1.0,), folds=2, threads=1)
    run = probe.run_all(data, two, tmp_path)
    conditions = run.identity["conditions"]
    assert conditions and all(c.endswith(": 2 threads") for c in conditions)  # type: ignore[attr-defined]
    assert run.identity["config"]["threads"] == 2  # type: ignore[index]
    # What is recorded is what the libraries were set to while fitting, whatever the limits
    # were outside: the setting is applied, not assumed.
    with threadpool_limits(limits=1):
        seen: list[bool] = []
        inside = probe.run_all(data, two, tmp_path, on_unit=seen.append)
        assert inside.identity == run.identity and seen == [False, False]
        assert all(c.endswith(": 1 threads") for c in probe.numeric_conditions())
    single = probe.run_all(data, one, tmp_path)
    assert all(c.endswith(": 1 threads") for c in single.identity["conditions"])  # type: ignore[attr-defined]
    assert single.identity["data"] == run.identity["data"]
    assert single.identity["procedure"] == run.identity["procedure"]


def test_arrays_are_brought_into_one_memory_layout_before_hashing_and_fitting(
    tmp_path: Path,
) -> None:
    train, evaluation = clusters([15, 15], seed=2), clusters([6, 6], seed=3)
    row_major = {"scene": (2, train, evaluation)}
    column_major = {
        "scene": (
            2,
            (np.asfortranarray(train[0]), train[1]),
            (np.asfortranarray(evaluation[0]), evaluation[1]),
        )
    }
    assert not column_major["scene"][1][0].flags.c_contiguous
    first, seen = run_counting(row_major, tmp_path)
    assert seen == [True] * 5
    # The same values in another layout are the same input: they are fitted in the layout
    # that was hashed, so reusing the result is right.
    second, seen = run_counting(column_major, tmp_path)
    assert seen == [False] * 5 and second == first
    fresh, seen = run_counting(column_major, tmp_path / "other")
    assert seen == [True] * 5 and fresh == first
    with pytest.raises(ValueError, match="C-contiguous"):
        probe.data_digest(2, column_major["scene"][1], evaluation)


def test_procedure_fingerprint_follows_the_code_and_the_libraries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect

    before = probe.procedure_fingerprint()
    assert before == probe.procedure_fingerprint()
    monkeypatch.setattr(probe, "version", lambda name: "0.0.0" if name == "scipy" else "1")
    with_other_library = probe.procedure_fingerprint()
    assert with_other_library != before
    monkeypatch.undo()

    # The whole module is hashed, so an import that changes what a name means counts too.
    real = inspect.getsource
    source = real(probe)
    assert "from sklearn.model_selection import StratifiedKFold" in source

    def with_another_splitter(thing: object) -> str:
        text = real(thing)  # type: ignore[arg-type]
        return text.replace("import StratifiedKFold", "import KFold as StratifiedKFold")

    monkeypatch.setattr(probe.inspect, "getsource", with_another_splitter)
    assert probe.procedure_fingerprint() not in (before, with_other_library)


def test_config_rejects_values_that_make_no_experiment() -> None:
    good = {"budgets": (5, 10), "seeds": 1, "alphas": (1.0,), "folds": 2}
    probe.ProbeConfig(**good)  # type: ignore[arg-type]
    for bad in (
        {"budgets": ()},
        {"budgets": (10, 5)},
        {"budgets": (5, 5)},
        {"budgets": (0,)},
        {"seeds": 0},
        {"folds": 1},
        {"alphas": ()},
        {"alphas": (1.0, 1.0)},
        {"alphas": (0.0,)},
        {"tol": 0.0},
        {"max_iter": 0},
        {"threads": 0},
    ):
        with pytest.raises(ValueError):
            probe.ProbeConfig(**(good | bad))  # type: ignore[arg-type]


def test_report_puts_zero_shot_next_to_every_budget() -> None:
    classes = {"weather": ["a", "b", "c"], "scene": ["x", "y"]}
    data = {
        "weather": (3, clusters([20, 20, 5], seed=0), clusters([6, 4, 2], seed=1)),
        "scene": (2, clusters([20, 20], seed=2), clusters([6, 6], seed=3)),
    }
    results = [
        probe.run_probe(t, data[t][0], data[t][1], data[t][2], budget, seed, CONFIG)
        for t, budget, seed in probe.units(CONFIG, list(data))
    ]
    zero_shot = probe_report.ZeroShotReference(
        "v9",
        {
            "weather": np.array([[6, 0, 0], [2, 2, 0], [0, 0, 2]]),
            "scene": np.array([[3, 3], [0, 6]]),
        },
    )
    report = probe_report.render(
        results,
        classes,
        zero_shot,
        CONFIG,
        "fake:model",
        "probe_train",
        "dev",
        {"weather": 12, "scene": 12},
        notes=["A note about this experiment."],
    )
    assert "## `weather` (12 scored images)" in report
    assert "| zero-shot (`v9`) | 0 | 1 | 83.33 | 84.13 |  |" in report
    assert (
        "| 8 | 21 | 2 | 100.00 (100.00 to 100.00) | 100.00 (100.00 to 100.00) | 1 (2 of 2) |"
        in report
    )
    assert "| all | 45 | 1 | 100.00 | 100.00 | 1 |" in report
    assert "no `dev` label takes part in fitting a probe or in choosing its strength" in report
    assert "fixed by someone who had seen `dev` scores" in report
    assert "chosen on these same `dev` images" in report
    assert "The test role has not been evaluated." in report
    assert "it has more labels, and its training images have the natural class shares" in report
    # Per-class table: evaluation support, training labels, zero-shot, one column per budget.
    assert "| class | dev images | probe_train labels | zero-shot | 4 | 8 | all |" in report
    assert "| c | 2 | 5 | 100.00 | 100.00 | 100.00 | 100.00 |" in report
    # The rarest class and what reaching the smallest limit would take at its share.
    # The 4th of 5 among 45 is expected at 4 * 46 / 6, the 4th of 20 among 40 at 4 * 41 / 21.
    assert "`weather` c (5 of 45): 4 after about 31 images;" in report
    assert "`scene` x (20 of 40): 4 after about 8 images." in report
    # Zero-shot F1 of weather is 6/7, 2/3 and 1; every probe scores 1.
    assert "| a | 6 | +4.76 | +4.76 | +4.76 |" in report
    assert "| b | 4 | +11.11 | +11.11 | +11.11 |" in report
    assert "| macro F1, probe minus zero-shot |  | +15.87 | +15.87 | +15.87 |" in report
    assert report.rstrip().endswith("- A note about this experiment.")
    # Every probe here chose a strength at the edge of the two that were tried.
    assert "`scene` at all" in report
    summary = probe_report.summarise(results)
    assert json.loads(json.dumps(summary)) == summary
    assert summary["weather"]["8"] == {
        "runs": 2,
        "labels_used": 21,
        "accuracy_mean": 1.0,
        "macro_f1_mean": 1.0,
        "macro_f1_min": 1.0,
        "macro_f1_max": 1.0,
    }
    assert list(summary["scene"]) == ["4", "8", "all"]


def by_hand(
    label_type: str,
    budget: int | None,
    seed: int,
    alpha: float,
    confusion: list[list[int]],
    pool: tuple[int, int] = (15, 5),
) -> probe.ProbeResult:
    return probe.ProbeResult(
        label_type=label_type,
        budget=budget,
        seed=seed,
        n_train=8 if budget else sum(pool),
        train_per_class=(4, 4) if budget else pool,
        alpha=alpha,
        cv_macro_f1={},
        confusion=tuple(tuple(row) for row in confusion),
    )


def test_means_over_label_types_pair_the_runs_by_seed() -> None:
    """Scores chosen so that pairing the runs by seed and not pairing them differ."""
    perfect = [[5, 0], [0, 5]]  # macro F1 1
    one_class = [[5, 0], [5, 0]]  # F1 2/3 and 0: macro F1 1/3
    one_miss = [[5, 0], [1, 4]]  # F1 10/11 and 8/9: macro F1 89/99
    # The runs of scene are listed with seed 1 first: pairing by position would be wrong.
    results = [
        by_hand("weather", 4, 0, 1.0, perfect),
        by_hand("weather", 4, 1, 0.01, one_class),
        by_hand("weather", None, 0, 0.01, perfect),
        by_hand("scene", 4, 1, 1.0, one_miss),
        by_hand("scene", 4, 0, 1.0, one_class),
        by_hand("scene", None, 0, 1.0, perfect, pool=(17, 3)),
    ]
    config = probe.ProbeConfig(budgets=(4,), seeds=2, alphas=(10.0, 1.0, 0.01, 0.001), folds=2)
    zero_shot = probe_report.ZeroShotReference(
        "v9", {"weather": np.array(one_class), "scene": np.array(perfect)}
    )
    classes = {"weather": ["a", "b"], "scene": ["x", "y"]}
    report = probe_report.render(
        results, classes, zero_shot, config, "m", "probe_train", "dev", {"weather": 10, "scene": 10}
    )
    # Per label type: mean of the two runs, then the lower and the higher run.
    assert (
        "| 4 | 8 | 2 | 75.00 (50.00 to 100.00) | 66.67 (33.33 to 100.00) "
        "| 1 (1 of 2), 0.01 (1 of 2) |" in report
    )
    assert "| 4 | 8 | 2 | 70.00 (50.00 to 90.00) | 61.62 (33.33 to 89.90) | 1 (2 of 2) |" in report
    # Over the label types: seed 0 gives (1 + 1/3) / 2 = 66.67, seed 1 gives
    # (1/3 + 89/99) / 2 = 61.62. Taking each label type's worst run would give 33.33 as
    # the lower end.
    assert "| 4 | 64.14 (61.62 to 66.67) |" in report
    assert "| zero-shot (`v9`) | 66.67 |" in report
    assert "| all | 100.00 |" in report
    # Per-class F1 is averaged over the runs: for weather (1 + 2/3) / 2 and (1 + 0) / 2,
    # against 2/3 and 0 for zero-shot; each difference counts half in the macro F1.
    assert "| a | 5 | 15 | 66.67 | 83.33 | 100.00 |" in report
    assert "| b | 5 | 5 | 0.00 | 50.00 | 100.00 |" in report
    assert "| a | 5 | +8.33 | +16.67 |" in report
    assert "| b | 5 | +25.00 | +50.00 |" in report
    assert "| macro F1, probe minus zero-shot |  | +33.33 | +66.67 |" in report
    assert "| macro F1, probe minus zero-shot |  | -38.38 | +0.00 |" in report
    # No probe chose 10 or 0.001, the ends of the list.
    assert "No probe chose the first or last of them." in report
    assert "gradient threshold of 0.0001, run with 8 threads" in report
    assert "How much the numeric conditions matter" not in report
    # The 4th of 5 among 20 is expected at 4 * 21 / 6. Scene has only 3 of its rarest class
    # among 20, fewer than the limit of 4: all 3 are expected by 3 * 21 / 4.
    assert "`weather` b (5 of 20): 4 after about 14 images;" in report
    assert "`scene` y (3 of 20): all 3, fewer than the limit, after about 16 images." in report

    # A second run of the same probes: one weather probe came out differently and chose
    # another strength, one scene probe only chose another strength.
    second = [
        by_hand("scene", None, 0, 1.0, perfect, pool=(17, 3)),
        by_hand("scene", 4, 0, 0.01, one_class),
        by_hand("scene", 4, 1, 1.0, one_miss),
        by_hand("weather", 4, 0, 1.0, perfect),
        by_hand("weather", 4, 1, 1.0, perfect),
        by_hand("weather", None, 0, 0.01, perfect),
    ]
    arguments = (
        *(results, classes, zero_shot, config, "m", "probe_train", "dev"),
        {"weather": 10, "scene": 10},
    )
    compared = probe_report.render(
        *arguments, comparison=probe_report.Comparison("with other rounding", second)
    )
    assert "The same probes were fitted once more with other rounding." in compared
    assert "| `weather` | 4 | 2 | 1 | 1 | 66.67 | 100.00 | -33.33 |" in compared
    assert "| `weather` | all | 1 | 0 | 0 | 100.00 | 100.00 | +0.00 |" in compared
    assert "| `scene` | 4 | 2 | 0 | 1 | 61.62 | 61.62 | +0.00 |" in compared
    for broken in (second[1:], [*second, second[0]]):  # a probe missing, a probe twice
        with pytest.raises(ValueError, match="does not hold the same probes"):
            probe_report.render(
                *arguments, comparison=probe_report.Comparison("with a defect", broken)
            )


def test_a_reference_run_is_compared_only_if_it_is_the_same_experiment() -> None:
    perfect, one_class = [[5, 0], [0, 5]], [[5, 0], [5, 0]]
    config = probe.ProbeConfig(budgets=(4,), seeds=1, alphas=(1.0,), folds=2, threads=8)

    def identity(threads: int = 8, **changes: object) -> dict[str, object]:
        settings = json.loads(json.dumps(dataclasses.asdict(config))) | {"threads": threads}
        return {
            "procedure": "p",
            "config": settings,
            "conditions": [f"openblas 0.3: {threads} threads", f"openmp x: {threads} threads"],
            "data": {"weather": "d"},
        } | changes

    here = probe.Run(
        [by_hand("weather", 4, 0, 1.0, perfect), by_hand("weather", None, 0, 1.0, perfect)],
        identity(),
    )
    there = [by_hand("weather", None, 0, 0.01, one_class), by_hand("weather", 4, 0, 1.0, perfect)]
    comparison = probe_report.compare(here, probe.Run(there, identity(threads=1)))
    assert comparison.description == "with 1 thread instead of 8 threads in the numeric libraries"
    # In the order of this run, whatever the order of the file.
    assert [r.budget for r in comparison.results] == [4, None]
    assert (
        probe_report.compare(here, probe.Run(there, identity())).description
        == "under the same recorded thread pools"
    )
    # A run survives the trip through its JSON form, and a file naming a probe twice does not.
    record = json.loads(json.dumps(probe.run_record(here)))
    assert probe.run_from_record(record) == here
    record["records"].append(record["records"][0])
    with pytest.raises(ValueError, match="recorded more than once"):
        probe.run_from_record(record)

    other_settings = identity(threads=1)
    other_settings["config"] = other_settings["config"] | {"tol": 1e-8}  # type: ignore[operator]
    two_classes_fewer = by_hand("weather", None, 0, 1.0, [[10]])
    other_images = by_hand("weather", None, 0, 1.0, [[4, 0], [0, 6]])
    other_training = by_hand("weather", None, 0, 1.0, perfect, pool=(14, 6))
    for reference, message in (
        (probe.Run(there, identity(procedure="q")), "by another procedure"),
        (probe.Run(there, identity(data={"weather": "e"})), "from other data"),
        (probe.Run(there, other_settings), "with other settings"),
        (probe.Run(there[:1], identity()), "does not hold the same probes"),
        (probe.Run([two_classes_fewer, there[1]], identity()), "differs in the data of probe"),
        (probe.Run([other_images, there[1]], identity()), "differs in the data of probe"),
        (probe.Run([other_training, there[1]], identity()), "differs in the data of probe"),
    ):
        with pytest.raises(ValueError, match=message):
            probe_report.compare(here, reference)


class ProbeRun:
    """A small training pool and dev role on disk, and the script's command line for them."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        stored_as: ModelSpec | None = None,
        **extra_settings: object,
    ) -> None:
        self.root = tmp_path
        self.spec = ModelSpec(name="Model-A", pretrained="tag", resize_mode="squash")
        self.stored_as = stored_as or self.spec
        self.rows: dict[str, dict[str, tuple[str, str, str]]] = {"probe_train": {}, "dev": {}}
        names = [scoreable_classes(t) for t in LABEL_TYPES]
        for role, n in (("probe_train", 36), ("dev", 12)):
            for i in range(n):
                self.rows[role][f"{role}-{i:03d}"] = tuple(  # type: ignore[assignment]
                    classes[i % len(classes)] for classes in names
                )
            # The first two images share their weather, so that "no weather label" can move
            # from one to the other without changing the list of labels that remain.
            first, second = sorted(self.rows[role])[:2]
            self.rows[role][second] = (self.rows[role][first][0], *self.rows[role][second][1:])
        # What each image shows stays fixed; ``rows`` are its labels, which tests change.
        self.shown = {role: dict(images) for role, images in self.rows.items()}
        for role in self.rows:
            self.write_store(role)
        text_path(tmp_path, self.spec)  # prompt embeddings of v0 under tmp_path/text
        self.reads: list[tuple[str, str, dict[str, object]]] = []
        monkeypatch.setattr(splits, "load_labels", self.load_labels)
        monkeypatch.setattr(splits, "load_ids", lambda role, **_: sorted(self.rows[role]))
        (tmp_path / "embed.yaml").write_text(yaml.safe_dump({"selected": self.spec.model_dump()}))
        (tmp_path / "labeling.yaml").write_text(yaml.safe_dump({"frozen_prompts": "v0"}))
        (tmp_path / "probe.yaml").write_text(
            yaml.safe_dump(
                {
                    "budgets": [4],
                    "seeds": 2,
                    "folds": 2,
                    "alphas": [1.0, 0.01],
                    "tolerance": 0.0001,
                    "threads": 2,
                    "notes": ["How the list of strengths came about."],
                    **extra_settings,
                }
            )
        )
        self.out = tmp_path / "out"
        self.command = [
            *("--encoder", str(tmp_path / "embed.yaml")),
            *("--labeling", str(tmp_path / "labeling.yaml")),
            *("--config", str(tmp_path / "probe.yaml")),
            *("--embeddings-root", str(tmp_path / "embeddings")),
            *("--text-root", str(tmp_path / "text")),
            *("--cache-root", str(tmp_path / "cache")),
            *("--report", str(self.out / "probe.md")),
            *("--metrics", str(self.out / "probe.json")),
            *("--units", str(self.out / "units.json")),
        ]
        self.script = load_script("linear_probe")

    def store_dir(self, role: str) -> Path:
        return self.root / "embeddings" / self.spec.slug / role

    def write_store(self, role: str, swap: tuple[int, int] | None = None) -> None:
        """Write the role's store. ``swap`` gives two images each other's embedding: a store
        that is as valid as the first, with the same ids and the same description."""
        ids = sorted(self.rows[role])
        vectors = np.stack([image_for(*self.shown[role][i]) for i in ids])
        if swap is not None:
            vectors[list(swap)] = vectors[list(reversed(swap))]
        shutil.rmtree(self.store_dir(role), ignore_errors=True)
        meta = store.store_meta(self.stored_as.model_id, DIM, ids, 50)
        store.init_store(self.store_dir(role), meta)
        store.write_shard(self.store_dir(role), 0, ids, vectors)
        store.finalize(self.store_dir(role))

    def load_labels(self, kind: str, role: str, **kwargs: object) -> pa.Table:
        self.reads.append((kind, role, kwargs))
        ids = sorted(self.rows[role])
        columns = {t: [self.rows[role][i][k] for i in ids] for k, t in enumerate(LABEL_TYPES)}
        return pa.table({"image_id": ids} | columns)

    def without_weather(self, role: str, position: int) -> None:
        """Mark the weather of one of the first two images of ``role`` as undefined, and
        give the other one its label back."""
        first, second = sorted(self.rows[role])[:2]
        both = (self.rows[role][first], self.rows[role][second])
        name = next(v[0] for v in both if v[0] != "undefined")
        target, other = (first, second) if position == 0 else (second, first)
        self.rows[role][target] = ("undefined", *self.rows[role][target][1:])
        self.rows[role][other] = (name, *self.rows[role][other][1:])

    def main(self, capsys: pytest.CaptureFixture[str], *extra: str) -> str:
        self.script.main([*self.command, *extra])
        return capsys.readouterr().out


def test_probe_script_reads_training_and_dev_labels_only_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = ProbeRun(tmp_path, monkeypatch)
    # One image of the training pool has no weather label; it must be left out of that probe.
    run.without_weather("probe_train", 0)
    assert "9 probes (9 computed, 0 reused)" in run.main(capsys)
    assert run.reads == [("image_labels", "probe_train", {}), ("image_labels", "dev", {})]
    metrics = json.loads((run.out / "probe.json").read_text())
    # 36 training images, one without a weather label.
    assert metrics["weather"]["all"]["labels_used"] == 35
    assert metrics["scene"]["all"]["labels_used"] == 36
    assert metrics["timeofday"]["4"] == metrics["timeofday"]["4"] | {"runs": 2, "labels_used": 12}
    assert metrics["scene"]["all"]["accuracy_mean"] == 1.0
    report = (run.out / "probe.md").read_text()
    assert "## `weather` (12 scored images)" in report and "zero-shot (`v0`)" in report
    assert "| zero-shot (`v0`) | 0 | 1 | 100.00 | 100.00 |  |" in report
    assert "- How the list of strengths came about." in report
    assert "- This run used numpy " in report and ": 2 threads" in report
    # One record per probe and what they were computed from: enough to recompute every table.
    written = json.loads((run.out / "units.json").read_text())
    assert sorted(written["identity"]) == ["conditions", "config", "data", "procedure"]
    assert [(r["label_type"], r["budget"], r["seed"]) for r in written["records"]] == [
        (t, budget, seed) for t in LABEL_TYPES for budget, seed in ((4, 0), (4, 1), (None, 0))
    ]
    full_weather = written["records"][2]
    assert np.array(full_weather["confusion"]).sum() == 12 and full_weather["n_train"] == 35

    assert "9 probes (0 computed, 9 reused)" in run.main(capsys)
    assert (run.out / "probe.md").read_text() == report

    # The missing weather label moves to the neighbouring image, which has the same weather:
    # the labels that remain read the same, but belong to other embeddings. In either role
    # the three weather probes are fitted again and the other six are not.
    for role, position in (("probe_train", 1), ("dev", 0), ("dev", 1)):
        run.without_weather(role, position)
        assert "9 probes (3 computed, 6 reused)" in run.main(capsys), (role, position)
    assert json.loads((run.out / "probe.json").read_text())["weather"]["all"]["labels_used"] == 35

    # A store with the same description and other vectors: two dev images of different
    # classes have each other's embedding. Every probe is scored again.
    run.write_store("dev", swap=(2, 3))
    assert "9 probes (9 computed, 0 reused)" in run.main(capsys)
    assert "9 probes (0 computed, 9 reused)" in run.main(capsys)

    # Other prompt embeddings change the zero-shot row and no probe.
    before = (run.out / "probe.md").read_text()
    path = textstore.text_store_path(tmp_path / "text", run.spec.text_slug, "v0")
    textstore.write_text_store(
        path, PROMPTS, run.spec.text_model_id, lambda texts: one_hot_text_encoder(texts)[:, ::-1]
    )
    assert "9 probes (0 computed, 9 reused)" in run.main(capsys)
    after = (run.out / "probe.md").read_text()
    zero_shot_rows = [line for line in after.splitlines() if line.startswith("| zero-shot")]
    assert after != before and zero_shot_rows != [
        line for line in before.splitlines() if line.startswith("| zero-shot")
    ]
    assert [line for line in after.splitlines() if line.startswith("| all |")] == [
        line for line in before.splitlines() if line.startswith("| all |")
    ]

    # Another number of threads is another condition of the run.
    assert "9 probes (9 computed, 0 reused)" in run.main(capsys, "--threads", "3")
    assert ": 3 threads" in (run.out / "probe.md").read_text()
    assert "How much the numeric conditions matter" not in (run.out / "probe.md").read_text()


def test_probe_script_sets_a_reference_run_against_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reference = tmp_path / "reference.json"
    run = ProbeRun(tmp_path, monkeypatch, sensitivity={"units": str(reference)})
    # Without the reference there is nothing to compare with, and the report is not written
    # as if there had been.
    with pytest.raises(FileNotFoundError):
        run.script.main(run.command)
    assert not (tmp_path / "cache").exists()  # found out before anything was fitted
    # The reference is made by the same script, told to use another number of threads and
    # to leave the comparison aside.
    made = [*run.command[:-2], "--units", str(reference), "--threads", "1", "--no-comparison"]
    made[made.index("--cache-root") + 1] = str(tmp_path / "reference-cache")
    run.script.main(made)
    assert "How much the numeric conditions matter" not in (run.out / "probe.md").read_text()
    capsys.readouterr()

    assert "9 probes (9 computed, 0 reused)" in run.main(capsys)
    report = (run.out / "probe.md").read_text()
    assert (
        "The same probes were fitted once more with 1 thread instead of 2 threads in the "
        "numeric libraries." in report
    )
    assert "| `scene` | all | 1 | 0 | 0 | 100.00 | 100.00 | +0.00 |" in report

    # A reference in which one probe came out differently shows up as a difference: the
    # full scene probe of the reference mistakes one image of the first class for the second.
    original = reference.read_text()
    record = json.loads(original)
    scene_full = next(
        r for r in record["records"] if (r["label_type"], r["budget"]) == ("scene", None)
    )
    scene_full["confusion"][0][0] -= 1
    scene_full["confusion"][0][1] += 1
    reference.write_text(json.dumps(record))
    run.main(capsys)
    changed = next(
        line
        for line in (run.out / "probe.md").read_text().splitlines()
        if line.startswith("| `scene` | all |")
    )
    assert changed.startswith("| `scene` | all | 1 | 1 | 0 | 100.00 | ")
    assert not changed.endswith("| +0.00 |")

    # References that are not this experiment are refused: other data, a probe twice.
    run.without_weather("dev", 0)
    with pytest.raises(ValueError, match="from other data"):
        run.script.main(run.command)
    run.without_weather("dev", 1)  # the label is still missing, from the neighbour now
    record = json.loads(original)
    record["records"].append(record["records"][-1])
    reference.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="recorded more than once"):
        run.script.main(run.command)


def test_probe_script_refuses_a_store_of_another_encoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same images, same width, same directory name; only the store says what made it.
    other = ModelSpec(name="Model-A", pretrained="tag", resize_mode="longest")
    run = ProbeRun(tmp_path, monkeypatch, stored_as=other)
    with pytest.raises(store.StoreMismatchError, match="holds embeddings of .*longest"):
        run.script.main(run.command)
    assert run.reads == [] and not (tmp_path / "cache").exists()


def test_speed_script_checks_what_it_times(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argparse import Namespace

    from dsm.label import zeroshot

    bench = load_script("bench_labeling")

    def arguments(root: Path, role: str = "dev") -> Namespace:
        return Namespace(
            encoder=root / "embed.yaml",
            labeling=root / "labeling.yaml",
            prompts_dir=Path("configs/prompts"),
            embeddings_root=root / "embeddings",
            text_root=root / "text",
            role=role,
            repeats=2,
            threads=None,
        )

    good = ProbeRun(tmp_path / "good", monkeypatch)
    result = bench.measure(arguments(tmp_path / "good"))
    assert result["n_images"] == 12 and len(result["rounds"]) == 2
    # The digest is over the labels in image order: the same labels for other images differ.
    ids = sorted(good.rows["dev"])
    expected = np.stack(
        [
            [scoreable_classes(t).index(good.rows["dev"][i][k]) for i in ids]
            for k, t in enumerate(LABEL_TYPES)
        ]
    ).astype(np.int64)
    assert result["labels_sha256"] == hashlib.sha256(expected.tobytes()).hexdigest()
    assert result["labels_sha256"] != hashlib.sha256(expected[:, ::-1].tobytes()).hexdigest()
    assert good.reads == []  # timing reads no label

    # A repeat that gives two images each other's label has the same labels in sum and is
    # still not the same labeling.
    calls = 0
    real_predict = zeroshot.predict

    def predict(scores: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        labels = real_predict(scores)
        if calls == len(LABEL_TYPES) + 1:  # first label type of the second repeat
            assert labels[0] != labels[2]
            labels[[0, 2]] = labels[[2, 0]]
        return labels

    monkeypatch.setattr(zeroshot, "predict", predict)
    with pytest.raises(RuntimeError, match="different labels"):
        bench.measure(arguments(tmp_path / "good"))
    monkeypatch.setattr(zeroshot, "predict", real_predict)

    # The dev store of the right encoder under the name of the training pool.
    shutil.rmtree(good.store_dir("probe_train"))
    shutil.copytree(good.store_dir("dev"), good.store_dir("probe_train"))
    with pytest.raises(SystemExit, match="does not hold the images of the probe_train role"):
        bench.measure(arguments(tmp_path / "good", role="probe_train"))

    other = ModelSpec(name="Model-A", pretrained="tag", resize_mode="longest")
    ProbeRun(tmp_path / "bad", monkeypatch, stored_as=other)
    with pytest.raises(store.StoreMismatchError):
        bench.measure(arguments(tmp_path / "bad"))
