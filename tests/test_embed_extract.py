from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from dsm.embed import store
from dsm.embed.encoder import l2_normalise
from dsm.embed.extract import extract
from dsm.embed.spec import EmbedConfig, ModelSpec
from dsm.locking import LockHeldError


def to_tensor(image: Image.Image) -> torch.Tensor:
    pixels = np.asarray(image.resize((8, 8)), dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1)


class FakeEncoder:
    """Deterministic stand-in: the embedding is a fixed projection of the pixels."""

    dim = 6

    def __init__(self, fail_after_batches: int | None = None) -> None:
        generator = torch.Generator().manual_seed(0)
        self._projection = torch.randn(3 * 8 * 8, self.dim, generator=generator)
        self._fail_after = fail_after_batches
        self.batches = 0

    @property
    def preprocess(self):  # type: ignore[no-untyped-def]
        return to_tensor

    def encode_images(self, batch: torch.Tensor) -> np.ndarray:
        if self._fail_after is not None and self.batches >= self._fail_after:
            raise KeyboardInterrupt
        self.batches += 1
        return l2_normalise(batch.flatten(1) @ self._projection)


@pytest.fixture
def images(tmp_path: Path) -> dict[str, Path]:
    rng = np.random.default_rng(0)
    paths = {}
    (tmp_path / "images").mkdir()
    for i in range(23):
        path = tmp_path / "images" / f"img-{i:02d}.png"
        Image.fromarray(rng.integers(0, 255, (12, 20, 3), dtype=np.uint8)).save(path)
        paths[f"img-{i:02d}"] = path
    return paths


def run(encoder: FakeEncoder, paths: dict[str, Path], out: Path, batch_size: int = 4):  # type: ignore[no-untyped-def]
    return extract(
        encoder, "fake:model", paths, out, batch_size=batch_size, workers=0, shard_size=5
    )


def shard_bytes(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(directory.glob("shard-*.parquet"))}


def test_extract_fills_and_completes_the_store(images: dict[str, Path], tmp_path: Path) -> None:
    seen: list[tuple[int, int]] = []
    stats = extract(
        FakeEncoder(),
        "fake:model",
        images,
        tmp_path / "s",
        batch_size=4,
        workers=0,
        shard_size=5,
        on_shard=lambda done, total: seen.append((done, total)),
    )
    assert (stats.n_images, stats.n_shards, stats.shards_written, stats.shards_skipped) == (
        23,
        5,
        5,
        0,
    )
    assert stats.images_encoded == 23 and stats.images_per_second is not None
    assert seen == [(i, 5) for i in range(1, 6)]
    ids, matrix = store.load(tmp_path / "s")
    assert ids == sorted(images) and matrix.shape == (23, 6)
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5)
    # Row i really is the embedding of image i, not of a neighbour.
    expected = FakeEncoder().encode_images(to_tensor(Image.open(images["img-17"])).unsqueeze(0))
    np.testing.assert_allclose(matrix[17], expected[0], atol=1e-6)


@pytest.mark.parametrize("batch_size", [1, 4, 5, 7, 64])
def test_result_does_not_depend_on_batch_size(
    images: dict[str, Path], tmp_path: Path, batch_size: int
) -> None:
    run(FakeEncoder(), images, tmp_path / "reference", batch_size=4)
    run(FakeEncoder(), images, tmp_path / "other", batch_size=batch_size)
    _, a = store.load(tmp_path / "reference")
    _, b = store.load(tmp_path / "other")
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_interrupted_run_resumes_and_matches_an_uninterrupted_one(
    images: dict[str, Path], tmp_path: Path
) -> None:
    run(FakeEncoder(), images, tmp_path / "reference")

    out = tmp_path / "resumed"
    with pytest.raises(KeyboardInterrupt):
        # Shards of 5 images are fed as batches of 4 and 1; the sixth batch never arrives.
        run(FakeEncoder(fail_after_batches=5), images, out)
    assert not store.is_complete(out)
    assert store.pending_shards(out, sorted(images)) == [2, 3, 4]  # two full shards survived
    with pytest.raises(store.StoreIncompleteError):
        store.load(out)

    stats = run(FakeEncoder(), images, out)
    assert (stats.shards_written, stats.shards_skipped, stats.images_encoded) == (3, 2, 13)
    assert shard_bytes(out) == shard_bytes(tmp_path / "reference")
    assert store.is_complete(out)


def test_rerun_on_a_complete_store_does_no_work(images: dict[str, Path], tmp_path: Path) -> None:
    run(FakeEncoder(), images, tmp_path / "s")
    encoder = FakeEncoder()
    stats = run(encoder, images, tmp_path / "s")
    assert encoder.batches == 0
    assert (stats.shards_written, stats.shards_skipped, stats.images_per_second) == (0, 5, None)


def test_missing_image_file_fails_before_anything_is_written(
    images: dict[str, Path], tmp_path: Path
) -> None:
    images["img-03"].unlink()
    with pytest.raises(FileNotFoundError, match="1 image files are missing"):
        run(FakeEncoder(), images, tmp_path / "s")
    assert not (tmp_path / "s").exists()


def test_model_spec_ids_and_validation() -> None:
    spec = ModelSpec(name="ViT-L-14", pretrained="openai", resize_mode="shortest")
    assert spec.model_id == "open_clip:ViT-L-14/openai@shortest"
    assert spec.slug == "ViT-L-14--openai--shortest"
    assert spec.text_slug == "ViT-L-14--openai"
    for bad in ("../escape", "a/b", "a--b", "", "white space"):
        with pytest.raises(ValueError):
            ModelSpec(name=bad, pretrained="openai", resize_mode="squash")
    assert EmbedConfig(encoder=spec).precision == "fp16"
    with pytest.raises(ValueError):
        ModelSpec(name="ViT-L-14", pretrained="openai", resize_mode="stretch")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EmbedConfig(encoder=spec, batch_size=0)
    with pytest.raises(ValueError):
        EmbedConfig(encoder=spec, typo=1)  # type: ignore[call-arg]


def test_half_precision_features_are_normalised_in_float32() -> None:
    features = torch.randn(16, 32).half() * 7
    rows = l2_normalise(features)
    assert rows.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(rows.astype(np.float64), axis=1), 1.0, atol=1e-6)


def test_damaged_shard_is_recomputed_on_the_next_run(
    images: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "s"
    run(FakeEncoder(), images, out)
    good = shard_bytes(out)
    store.shard_path(out, 2).write_bytes(b"truncated")
    with pytest.raises(store.StoreIncompleteError):
        store.load(out)
    stats = run(FakeEncoder(), images, out)
    assert (stats.shards_written, stats.shards_skipped) == (1, 4)
    assert shard_bytes(out) == good
    store.load(out)


def test_run_is_refused_while_another_holds_the_store(
    images: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "s"
    with store.writer_lock(out), pytest.raises(LockHeldError):
        run(FakeEncoder(), images, out)
    assert not out.exists()


def test_resume_with_other_inputs_or_preprocessing_is_refused(
    images: dict[str, Path], tmp_path: Path
) -> None:
    def go(produced_with: dict[str, str]) -> None:
        extract(
            FakeEncoder(),
            "fake:model",
            images,
            tmp_path / "s",
            batch_size=4,
            workers=0,
            shard_size=5,
            produced_with=produced_with,
        )

    first = {"precision": "fp16", "preprocess": "Resize(8)", "images_archive_sha256": "aa"}
    go(first)
    go(first)
    for key, value in (("preprocess", "Resize(9)"), ("images_archive_sha256", "bb")):
        with pytest.raises(store.StoreMismatchError, match="produced_with"):
            go(first | {key: value})


class RecordingEncoder(FakeEncoder):
    def __init__(self) -> None:
        super().__init__()
        self.batch_sizes: list[int] = []

    def encode_images(self, batch: torch.Tensor) -> np.ndarray:
        self.batch_sizes.append(len(batch))
        return super().encode_images(batch)


def test_batches_follow_the_shard_plan_whatever_was_already_done(
    images: dict[str, Path], tmp_path: Path
) -> None:
    # 23 images in shards of 5, batches of 4: every full shard is fed as 4 + 1, the last
    # shard (3 images) as one batch of 3. A resumed run must feed a shard in exactly the
    # same batches as an uninterrupted one, because on a GPU the batch size can change
    # the last bits of a result.
    full = RecordingEncoder()
    run(full, images, tmp_path / "full")
    assert full.batch_sizes == [4, 1, 4, 1, 4, 1, 4, 1, 3]

    out = tmp_path / "resumed"
    run(FakeEncoder(), images, out)
    for index in (1, 4):
        store.record_path(out, index).unlink()  # these two shards have to be redone
    resumed = RecordingEncoder()
    run(resumed, images, out)
    assert resumed.batch_sizes == [4, 1, 3]


def test_resume_with_another_batch_size_is_refused(images: dict[str, Path], tmp_path: Path) -> None:
    run(FakeEncoder(), images, tmp_path / "s", batch_size=4)
    with pytest.raises(store.StoreMismatchError, match="produced_with"):
        run(FakeEncoder(), images, tmp_path / "s", batch_size=8)


def test_start_and_finish_hooks_run_only_for_the_run_that_owns_the_store(
    images: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "s"
    events: list[str] = []

    def go() -> None:
        extract(
            FakeEncoder(),
            "fake:model",
            images,
            out,
            batch_size=4,
            workers=0,
            shard_size=5,
            # At start the identity is on disk and nothing is complete; at finish it is.
            on_start=lambda: events.append(
                f"start meta={(out / store.STORE_META_NAME).is_file()} "
                f"complete={store.is_complete(out)}"
            ),
            on_finish=lambda stats: events.append(
                f"finish written={stats.shards_written} complete={store.is_complete(out)}"
            ),
        )

    go()
    assert events == ["start meta=True complete=False", "finish written=5 complete=True"]
    events.clear()
    with store.writer_lock(out), pytest.raises(LockHeldError):
        go()
    assert events == []  # a refused run leaves no trace of having run
