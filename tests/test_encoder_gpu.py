"""Checks that need the GPU and a cached pretrained model. Run with ``poe test-all``."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from dsm.embed.encoder import OpenClipEncoder
from dsm.embed.spec import ModelSpec

pytestmark = pytest.mark.gpu

SPEC = ModelSpec(name="ViT-B-16-SigLIP2-256", pretrained="webli", resize_mode="squash")


@pytest.fixture(scope="module")
def batch() -> list[Image.Image]:
    rng = np.random.default_rng(0)
    return [Image.fromarray(rng.integers(0, 255, (72, 128, 3), dtype=np.uint8)) for _ in range(8)]


def embed(encoder: OpenClipEncoder, images: list[Image.Image]) -> np.ndarray:
    return encoder.encode_images(torch.stack([encoder.preprocess(i) for i in images]))


def test_real_encoder_returns_unit_float32_rows(batch: list[Image.Image]) -> None:
    encoder = OpenClipEncoder(SPEC, precision="fp16")
    images = embed(encoder, batch)
    texts = encoder.encode_texts(["a photo taken from a car at night.", "a photo"])
    assert images.shape == (8, encoder.dim) and texts.shape == (2, encoder.dim)
    assert images.dtype == texts.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(images, axis=1), 1.0, atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(texts, axis=1), 1.0, atol=1e-4)
    assert encoder.logit_scale > 1.0


def test_text_embedding_does_not_depend_on_the_other_texts_in_the_call() -> None:
    encoder = OpenClipEncoder(SPEC, precision="fp16")
    sentence = "a photo taken from a car in a tunnel."
    alone = encoder.encode_texts([sentence])[0]
    others = [f"a dashcam photo taken {p}." for p in ("at night", "on a highway", "in the rain")]
    first = encoder.encode_texts([sentence, *others])[0]
    last = encoder.encode_texts([*others, *others, sentence])[-1]
    # Bit for bit: two prompt sets that share this sentence must store the same vector.
    assert alone.tobytes() == first.tobytes() == last.tobytes()
    with pytest.raises(ValueError, match="no text"):
        encoder.encode_texts([])


def test_shared_prompts_of_two_real_prompt_sets_get_the_same_vectors() -> None:
    # The case that exposed the defect: v4 and v5 share their scene prompts but differ in
    # size, and used to store slightly different vectors for the shared sentences.
    from pathlib import Path

    from dsm.label.prompts import LABEL_TYPES, load_prompt_set

    root = Path(__file__).resolve().parents[1] / "configs/prompts"
    encoder = OpenClipEncoder(
        ModelSpec(name="ViT-L-14-quickgelu", pretrained="openai", resize_mode="longest"),
        precision="fp16",
    )
    vectors = {}
    for version in ("v4", "v5"):
        prompt_set = load_prompt_set(root / f"{version}.yaml")
        texts = [p for t in LABEL_TYPES for ps in prompt_set.prompts(t).values() for p in ps]
        vectors[version] = dict(zip(texts, encoder.encode_texts(texts), strict=True))
    assert (len(vectors["v4"]), len(vectors["v5"])) == (110, 130)
    shared = [text for text in vectors["v4"] if text in vectors["v5"]]
    assert len(shared) >= 45
    for text in shared:
        assert vectors["v4"][text].tobytes() == vectors["v5"][text].tobytes(), text


def test_half_and_full_precision_agree(batch: list[Image.Image]) -> None:
    half = embed(OpenClipEncoder(SPEC, precision="fp16"), batch)
    full = embed(OpenClipEncoder(SPEC, precision="fp32"), batch)
    cosine = (half * full).sum(axis=1)
    assert cosine.min() > 0.999


def test_each_resize_mode_keeps_what_it_should() -> None:
    # A white 1280x720 frame with a red band along its left edge (the first 10% of the
    # width). Whether the band survives, and where the frame ends, tells the modes apart.
    frame = Image.new("RGB", (1280, 720), "white")
    frame.paste((255, 0, 0), (0, 0, 128, 720))
    out = {}
    for mode in ("shortest", "squash", "longest"):
        spec = SPEC.model_copy(update={"resize_mode": mode})
        out[mode] = OpenClipEncoder(spec).preprocess(frame)
    assert {tuple(t.shape) for t in out.values()} == {(3, 256, 256)}

    def is_red(pixels: torch.Tensor) -> torch.Tensor:
        return (pixels[0] - pixels[1]) > 1.0  # red channel far above green

    middle, top = 128, 2
    # shortest: the centre 56% of the width is kept, so the band is cropped away.
    assert not is_red(out["shortest"]).any()
    # squash: the whole frame is kept and fills the square from top to bottom.
    assert is_red(out["squash"][:, middle, :20]).all() and is_red(out["squash"][:, top, :20]).all()
    assert not is_red(out["squash"][:, middle, 40:]).any()
    # longest: the whole frame is kept at its proportions; rows above it are padding.
    assert is_red(out["longest"][:, middle, :20]).all()
    assert not is_red(out["longest"][:, top, :]).any()
    assert not torch.equal(out["longest"][:, top, 128], out["longest"][:, middle, 128])


def test_configured_native_scale_is_the_selected_encoders_own() -> None:
    root = Path(__file__).resolve().parents[1]
    selected = yaml.safe_load((root / "configs/embed.yaml").read_text())["selected"]
    configured = yaml.safe_load((root / "configs/calibration.yaml").read_text())["native_scale"]
    spec = ModelSpec(**selected)
    assert configured["encoder"] == spec.text_model_id
    encoder = OpenClipEncoder(spec, precision="fp16")
    assert encoder.logit_scale == pytest.approx(configured["value"], rel=1e-6)
