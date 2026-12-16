import pytest

from dsm.embed import cost


def step(name: str, seconds: float, **extra: object) -> dict[str, object]:
    return {"event": "step", "step": name, "seconds": seconds, **extra}


def embedded(seconds: float, images: int, inside: float, of: int) -> dict[str, object]:
    stats = {"images_encoded": images, "seconds": inside, "n_images": of}
    return {"stats": stats, "seconds": seconds}


FAILED = {
    "steps": [
        step("unpack", 100.0, outcome="unpacked"),
        step("embed dev", **embedded(130.0, 10_000, 100.0, 10_000)),
    ],
    "failed": {"step": "embed test", "seconds": 12.0},
    "finished": False,
}
FINISHED = {
    "steps": [
        step("unpack", 25.0, outcome="up to date"),
        step("embed dev", **embedded(27.0, 0, 0.0, 10_000)),
        step("embed test", **embedded(170.0, 20_000, 150.0, 20_000)),
    ],
    "failed": None,
    "finished": True,
}


def test_work_counts_an_image_once_and_sorts_the_seconds_by_what_they_bought() -> None:
    done = cost.work([FAILED, FINISHED])

    assert done.images_in_stores == 30_000 and done.images_timed == 30_000
    assert done.embed_seconds == 300.0
    assert done.encode_seconds == 250.0
    assert done.unpack_seconds == 100.0
    assert done.skipped_seconds == 52.0  # the second unpack and the dev role found done
    assert done.failed_seconds == 12.0
    assert (done.attempts, done.failed_attempts, done.interrupted_attempts) == (2, 1, 0)


def test_a_machine_that_went_away_in_a_step_leaves_images_without_their_time() -> None:
    # Power was lost after the first of the test role's shards: no line for that step.
    lost = {"steps": [step("unpack", 100.0, outcome="unpacked")], "failed": None, "finished": False}
    resumed = {
        "steps": [step("embed test", **embedded(90.0, 10_000, 80.0, 20_000))],
        "failed": None,
        "finished": True,
    }

    done = cost.work([lost, resumed])

    assert done.images_in_stores == 20_000 and done.images_timed == 10_000
    assert (done.failed_attempts, done.interrupted_attempts) == (0, 1)


def test_a_job_no_attempt_of_which_finished_has_no_stores_to_count() -> None:
    assert cost.work([FAILED]).images_in_stores is None


def test_a_stopped_machine_is_not_running() -> None:
    ran = [(0.0, 100.0), (500.0, 560.0)]

    assert cost.seconds_within(ran) == 160.0
    assert cost.seconds_within(ran, until=520.0) == 120.0
    assert cost.seconds_within(ran, until=50.0) == 50.0
    with pytest.raises(ValueError, match="ends before it starts"):
        cost.seconds_within([(10.0, 5.0)])


def test_a_machine_costs_the_sum_of_its_parts() -> None:
    parts = {"vcpu": 0.025, "memory_gib": 0.003, "gpu": 0.56}

    assert cost.hourly_usd(parts, vcpus=8, memory_gib=32, gpus=1) == pytest.approx(0.856)


def test_a_million_images_cost_what_their_time_costs() -> None:
    # 100 images a second: a million take 10,000 s, 2.78 hours.
    assert cost.usd_per_million(300.0, 30_000, 0.9) == pytest.approx(10_000 / 3600 * 0.9)
    assert cost.usd(1800.0, 0.9) == pytest.approx(0.45)


def test_no_images_no_rate() -> None:
    with pytest.raises(ValueError, match="no images"):
        cost.usd_per_million(10.0, 0, 0.9)


def test_a_disk_is_billed_by_size_and_time() -> None:
    # 150 GiB at 0.17 a month, for a whole month of 730 hours.
    assert cost.disk_usd(730 * 3600, 150, 0.17) == pytest.approx(25.5)
