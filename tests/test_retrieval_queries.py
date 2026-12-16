from pathlib import Path

import pyarrow as pa
import pytest
import yaml
from pydantic import ValidationError

from dsm.label.prompts import LABEL_TYPES
from dsm.retrieval import queries
from dsm.schemas import BDD_BOX_CATEGORIES, box_count_column

REPO_ROOT = Path(__file__).resolve().parents[1]
Q1_SHA256 = "76f19e7a943f25145bca1ad9262f00579e32582627782b14fce6cb2e825028db"


def table(rows: list[dict[str, object]]) -> pa.Table:
    """An image-label table; attributes default to a defined value and counts to zero."""
    defaults: dict[str, object] = {
        "weather": "clear",
        "timeofday": "daytime",
        "scene": "city street",
    } | {box_count_column(c): 0 for c in BDD_BOX_CATEGORIES}
    full = [defaults | row for row in rows]
    return pa.table({name: [row[name] for row in full] for name in defaults})


def query(**conditions: object) -> queries.Query:
    return queries.Query.model_validate(
        {"id": "q", "description": "d", "texts": ["a text"]} | conditions
    )


def test_an_image_matches_when_every_condition_holds() -> None:
    rain_person = query(attributes={"weather": ["rainy"]}, boxes=[{"any_of": ["person"]}])
    answer = queries.truth(
        rain_person,
        table(
            [
                {"weather": "rainy", "n_person": 2},  # both hold
                {"weather": "rainy"},  # no pedestrian
                {"weather": "clear", "n_person": 1},  # other weather
                {"weather": "undefined", "n_person": 1},  # weather not labeled: no answer
                {"weather": "undefined"},  # weather not labeled, but no pedestrian: ruled out
            ]
        ),
    )
    assert answer.relevant.tolist() == [True, False, False, False, False]
    assert answer.known.tolist() == [True, True, True, False, True]


def test_several_attributes_and_values() -> None:
    q = query(attributes={"scene": ["highway", "tunnel"], "timeofday": ["night"]})
    answer = queries.truth(
        q,
        table(
            [
                {"scene": "highway", "timeofday": "night"},
                {"scene": "tunnel", "timeofday": "night"},
                {"scene": "tunnel", "timeofday": "daytime"},
                {"scene": "undefined", "timeofday": "night"},  # could be a highway
                {"scene": "undefined", "timeofday": "daytime"},  # not at night either way
                {"scene": "undefined", "timeofday": "undefined"},
                # A scene that is labeled and not asked for rules the image out, whatever
                # the attribute checked after it says.
                {"scene": "city street", "timeofday": "night"},
                {"scene": "city street", "timeofday": "undefined"},
            ]
        ),
    )
    assert answer.relevant.tolist() == [True, True, False, False, False, False, False, False]
    assert answer.known.tolist() == [True, True, True, False, True, False, True, True]
    # The order in which the attributes are listed does not matter.
    turned = query(attributes={"timeofday": ["night"], "scene": ["highway", "tunnel"]})
    rows = table(
        [
            {"scene": "city street", "timeofday": "undefined"},
            {"scene": "undefined", "timeofday": "daytime"},
        ]
    )
    for q_ in (q, turned):
        assert queries.truth(q_, rows).known.tolist() == [True, True]


def test_box_rules_count_over_their_categories_and_must_all_hold() -> None:
    q = query(boxes=[{"any_of": ["rider", "bike"], "min_count": 2}, {"any_of": ["car"]}])
    answer = queries.truth(
        q,
        table(
            [
                {"n_rider": 1, "n_bike": 1, "n_car": 3},  # two of the first rule, one car
                {"n_rider": 2},  # no car
                {"n_bike": 1, "n_car": 1},  # only one of the first rule
                {"n_rider": 2, "n_car": 1, "weather": "undefined"},  # weather is not asked for
            ]
        ),
    )
    assert answer.relevant.tolist() == [True, False, False, True]
    assert answer.known.all()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"attributes": {}, "boxes": []}, "at least one condition"),
        ({"attributes": {"weather": ["undefined"]}}, "needs values of the dataset"),
        ({"attributes": {"weather": ["stormy"]}}, "needs values of the dataset"),
        ({"attributes": {"weather": []}}, "needs values of the dataset"),
        ({"attributes": {"season": ["winter"]}}, "label types are"),
        ({"attributes": {"weather": ["rainy", "rainy"]}}, "duplicate values"),
        ({"boxes": [{"any_of": ["pedestrian"]}]}, "not box categories"),
        ({"boxes": [{"any_of": ["person", "person"]}]}, "duplicate categories"),
        ({"boxes": [{"any_of": ["person"], "min_count": 0}]}, "greater than or equal to 1"),
        ({"boxes": [{"any_of": ["person"]}], "texts": []}, "at least 1 item"),
        ({"boxes": [{"any_of": ["person"]}], "texts": ["a", "a"]}, "duplicate texts"),
        ({"boxes": [{"any_of": ["person"]}], "texts": [" a"]}, "without surrounding spaces"),
        ({"boxes": [{"any_of": ["person"]}], "id": "Night Rider"}, "should match pattern"),
        ({"boxes": [{"any_of": ["person"]}], "extra": 1}, "Extra inputs"),
    ],
)
def test_a_query_that_cannot_be_scored_is_refused(change: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        query(**change)


def test_query_set_file_must_carry_its_own_version(tmp_path: Path) -> None:
    one = {"id": "a", "description": "d", "texts": ["t"], "boxes": [{"any_of": ["train"]}]}
    path = tmp_path / "q7.yaml"
    path.write_text(yaml.safe_dump({"version": "q7", "queries": [one]}))
    assert queries.load_query_set(path).queries[0].boxes[0].min_count == 1
    path.write_text(yaml.safe_dump({"version": "q8", "queries": [one]}))
    with pytest.raises(ValueError, match="declares version 'q8', expected 'q7'"):
        queries.load_query_set(path)
    path.write_text(yaml.safe_dump({"version": "q7", "queries": [one, one]}))
    with pytest.raises(ValidationError, match="duplicate query ids"):
        queries.load_query_set(path)


def test_committed_queries_use_every_kind_of_condition() -> None:
    query_set = queries.load_query_set(REPO_ROOT / "configs/queries/q1.yaml")
    assert 8 <= len(query_set.queries) <= 10
    used = {t for q in query_set.queries for t in q.attributes}
    assert used == set(LABEL_TYPES)
    assert any(q.boxes and q.attributes for q in query_set.queries)
    assert any(q.boxes and not q.attributes for q in query_set.queries)
    assert any(q.attributes and not q.boxes for q in query_set.queries)
    # No sentence is shared between queries: two queries with the same text would rank alike.
    texts = [text for q in query_set.queries for text in q.texts]
    assert len(set(texts)) == len(texts)


def test_digest_covers_what_a_set_defines_and_nothing_else(tmp_path: Path) -> None:
    path = REPO_ROOT / "configs/queries/q1.yaml"
    query_set = queries.load_query_set(path)
    # q1 has been scored and is frozen, whichever set the configuration selects by now:
    # editing it fails here. Its digest is that of the commit before its first score.
    assert queries.digest(query_set) == Q1_SHA256
    # Comments and layout are not part of the definition.
    copy = tmp_path / "q1.yaml"
    copy.write_text("# another comment\n" + yaml.safe_dump(query_set.model_dump()))
    assert queries.digest(queries.load_query_set(copy)) == queries.digest(query_set)
    # One changed sentence, one changed condition, or another version is another set.
    raw = query_set.model_dump()
    for change in (
        lambda d: d["queries"][0]["texts"].__setitem__(0, "another sentence"),
        lambda d: d["queries"][0]["boxes"][0].__setitem__("min_count", 2),
        lambda d: d["queries"].reverse(),
        lambda d: d.__setitem__("version", "q2"),
    ):
        changed = yaml.safe_load(yaml.safe_dump(raw))
        change(changed)
        other = queries.QuerySet.model_validate(changed)
        assert queries.digest(other) != queries.digest(query_set)
