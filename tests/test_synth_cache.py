"""A cached frame or reply is only reusable for the inputs that produced it."""

import json
from dataclasses import replace

import pytest

from dsm.synth import cache, check, recipe


@pytest.fixture
def plan(tmp_path):
    directory = tmp_path / "out"
    directory.mkdir()
    config = tmp_path / "config.yaml"
    config.write_text("steps: 25")
    (tmp_path / "source.jpg").write_bytes(b"source")
    job = recipe.Job("id", "fog", "source", "foggy", "night", "undefined", "prompt", 42)
    return directory, config, job


def prepare(plan, revision="a"):
    out, config, job = plan
    return cache.prepare(out, config, [job], {"base": revision}, out.parent)


def generate(plan):
    out, config, job = plan
    state = prepare(plan)
    path = cache.image_path(out, job.synth_id)
    path.write_bytes(b"generated")
    assert not cache.finished(out, state, job.synth_id)
    state["images"][job.synth_id] = cache.sha(path)
    cache.write_json(out / "generation.json", state)
    assert cache.finished(out, prepare(plan), job.synth_id)
    assert cache.generated(out, config).equals(recipe.jobs_table([job]))


def test_resume_rejects_other_inputs_before_overwriting_a_plan(plan):
    out, config, job = plan
    generate(plan)
    before = (out / "jobs.parquet").read_bytes()
    for change in ({"seed": 123}, {"prompt": "new"}, {"weather": "rainy"}):
        with pytest.raises(ValueError, match="generation inputs"):
            prepare((out, config, replace(job, **change)))
    with pytest.raises(ValueError, match="generation inputs"):
        prepare(plan, revision="other")
    (out.parent / "source.jpg").write_bytes(b"SOURCE")
    with pytest.raises(ValueError, match="generation inputs"):
        prepare(plan)
    (out.parent / "source.jpg").write_bytes(b"source")
    config.write_text("steps: 26")
    with pytest.raises(ValueError, match="generation inputs"):
        prepare(plan)
    with pytest.raises(ValueError, match="config"):
        cache.generated(out, config)
    assert (out / "jobs.parquet").read_bytes() == before


def test_existing_files_need_a_manifest(plan):
    out, _, _ = plan
    (out / "images").mkdir()
    with pytest.raises(ValueError, match="unverified"):
        prepare(plan)


def test_tampered_image_is_pending_and_cannot_be_checked(plan):
    out, config, job = plan
    generate(plan)
    cache.image_path(out, job.synth_id).write_bytes(b"GENERATED")
    assert not cache.finished(out, prepare(plan), job.synth_id)
    with pytest.raises(ValueError, match="images"):
        cache.generated(out, config)


def test_tampered_plan_invalidates_checks_and_resume(plan):
    out, config, job = plan
    generate(plan)
    cache.write_table(out / "jobs.parquet", recipe.jobs_table([replace(job, prompt="new")]))
    with pytest.raises(ValueError, match="generation plan"):
        cache.generated(out, config)
    with pytest.raises(ValueError, match="generation plan"):
        prepare(plan)


def reply_record(plan):
    out, _, job = plan
    generate(plan)
    identity = cache.checker(out, "checker", "revision")
    reply = json.dumps(job.labels())
    row = {
        "synth_id": job.synth_id,
        "reply": reply,
        "sha256": cache.digest([identity, job.synth_id, reply]),
    }
    (out / "replies.jsonl").write_text(json.dumps(row) + "\n")
    return identity, reply


def test_reply_bound_to_checker_revision_question_generation_and_content(plan, monkeypatch):
    out, _, job = plan
    identity, reply = reply_record(plan)
    keys = {job.synth_id}
    assert cache.read_replies(out, identity, keys) == {job.synth_id: reply}
    for name in identity:
        with pytest.raises(ValueError, match="reply"):
            cache.read_replies(out, identity | {name: "changed"}, keys)
    monkeypatch.setattr(check, "question", lambda: "other")
    with pytest.raises(ValueError, match="reply"):
        cache.read_replies(out, cache.checker(out, "checker", "revision"), keys)
    path = out / "replies.jsonl"
    line = path.read_text()
    path.write_text(line + line)
    with pytest.raises(ValueError, match="duplicate"):
        cache.read_replies(out, identity, keys)
    path.write_text(line.replace("foggy", "clear"))
    with pytest.raises(ValueError, match="reply"):
        cache.read_replies(out, identity, keys)


def test_check_and_kept_tables_must_match_the_replies(plan):
    out, config, job = plan
    identity, reply = reply_record(plan)
    cache.write_json(
        out / "check.json", identity | {"replies_sha256": cache.sha(out / "replies.jsonl")}
    )
    verdict = check.judge(job.synth_id, job.labels(), reply)
    cache.write_table(out / "checks.parquet", check.checks_table([verdict]))
    cache.write_table(out / "kept.parquet", recipe.jobs_table([job]))
    assert cache.verified_kept(out, config).num_rows == 1
    cache.write_table(out / "kept.parquet", recipe.jobs_table([]))
    with pytest.raises(ValueError, match="kept"):
        cache.verified_kept(out, config)
    cache.write_table(out / "checks.parquet", check.checks_table([verdict | {"kept": False}]))
    with pytest.raises(ValueError, match="checks"):
        cache.checked(out, config)
    cache.write_json(out / "check.json", identity | {"model": "different"})
    with pytest.raises(ValueError, match="reply"):
        cache.checked(out, config)


def test_resume_recovers_only_a_torn_tail(plan):
    out, _, job = plan
    identity, reply = reply_record(plan)
    path = out / "replies.jsonl"
    saved = path.read_bytes()
    path.write_bytes(saved + b'{"syn')
    keys = {job.synth_id}
    with pytest.raises(ValueError, match="incomplete"):
        cache.read_replies(out, identity, keys)
    with pytest.raises(ValueError, match="reply"):
        cache.read_replies(out, identity | {"model": "other"}, keys, resume=True)
    assert path.read_bytes() == saved + b'{"syn'
    assert cache.read_replies(out, identity, keys, resume=True) == {job.synth_id: reply}
    assert path.read_bytes() == saved
