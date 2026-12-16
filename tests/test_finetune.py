"""Fine-tuning parts that need no pretrained model: adapters, loss, sampler."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torch import nn

from dsm.finetune import config as finetune_config
from dsm.finetune import evaluate, lora
from dsm.finetune.loss import IGNORE, focal_loss
from dsm.finetune.sampling import ClassSampler
from dsm.label.prompts import LABEL_TYPES, UNDEFINED

DIM = 8
LORA_CONFIG = Path("configs/lora.l1.yaml")


class Attention(nn.Module):
    """Single-head self-attention with the three projections in one matrix, as open_clip has."""

    def __init__(self) -> None:
        super().__init__()
        self.in_proj_weight = nn.Parameter(torch.randn(3 * DIM, DIM) / math.sqrt(DIM))
        self.out_proj = nn.Linear(DIM, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = (x @ self.in_proj_weight.T).chunk(3, dim=-1)
        weights = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(DIM), dim=-1)
        out: torch.Tensor = self.out_proj(weights @ v)
        return out


def tower(seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(Attention(), nn.LayerNorm(DIM), Attention())


def batch() -> torch.Tensor:
    return torch.randn(3, 5, DIM, generator=torch.Generator().manual_seed(1))


def train_a_little(model: nn.Module) -> None:
    optimizer = torch.optim.SGD(lora.parameters(model), lr=0.5)
    for _ in range(3):
        optimizer.zero_grad()
        model(batch()).pow(2).mean().backward()
        optimizer.step()


# --- adapters ---


def test_fresh_adapters_change_nothing_and_only_they_are_trained() -> None:
    model = tower()
    before = model(batch())
    assert lora.attach(model, rank=2, alpha=4, seed=0) == 2
    assert torch.equal(model(batch()), before)
    trained = lora.parameters(model)
    assert len(trained) == 2 * 4
    assert {id(p) for p in model.parameters() if p.requires_grad} == {id(p) for p in trained}
    assert sum(p.numel() for p in trained) == 2 * 2 * (2 * DIM + DIM * 2)


def test_training_moves_queries_and_values_and_leaves_keys_alone() -> None:
    model = tower()
    original = model[0].in_proj_weight.detach().clone()
    lora.attach(model, rank=2, alpha=4, seed=0)
    train_a_little(model)
    now = model[0].in_proj_weight.detach()
    assert not torch.equal(now[:DIM], original[:DIM])
    assert torch.equal(now[DIM : 2 * DIM], original[DIM : 2 * DIM])
    assert not torch.equal(now[2 * DIM :], original[2 * DIM :])
    update = now - original
    singular = torch.linalg.svdvals(update[:DIM].double())
    assert singular[2] < 1e-5 * singular[0]  # rank 2, up to rounding


def test_merging_gives_a_plain_model_with_the_same_outputs() -> None:
    model = tower()
    lora.attach(model, rank=2, alpha=4, seed=0)
    train_a_little(model)
    adapted = model(batch())
    assert lora.merge(model) == 2
    assert lora.parameters(model) == [] and lora.state(model) == {}
    assert isinstance(model[0].in_proj_weight, nn.Parameter)
    assert set(model.state_dict()) == set(tower().state_dict())
    assert torch.allclose(model(batch()), adapted, atol=1e-6)


def test_saved_adapters_reproduce_the_trained_model_on_a_fresh_copy() -> None:
    model = tower()
    lora.attach(model, rank=2, alpha=4, seed=0)
    train_a_little(model)
    saved = lora.state(model)
    assert all(not value.requires_grad for value in saved.values())

    copy = tower()
    lora.attach(copy, rank=2, alpha=4, seed=99)
    lora.load(copy, saved)
    assert torch.equal(copy(batch()), model(batch()))
    with pytest.raises(ValueError, match="not those of this tower"):
        lora.load(copy, {key: value for key, value in list(saved.items())[:-1]})


def test_the_seed_fixes_the_starting_point() -> None:
    def start(seed: int) -> dict[str, torch.Tensor]:
        model = tower()
        lora.attach(model, rank=2, alpha=4, seed=seed)
        return lora.state(model)

    assert all(torch.equal(a, b) for a, b in zip(start(3).values(), start(3).values(), strict=True))
    assert any(
        not torch.equal(a, b) for a, b in zip(start(3).values(), start(4).values(), strict=True)
    )


def test_towers_the_adapter_is_not_written_for_are_refused() -> None:
    with pytest.raises(ValueError, match="no layer"):
        lora.attach(nn.Linear(4, 4), rank=2, alpha=4, seed=0)
    model = tower()
    lora.attach(model, rank=2, alpha=4, seed=0)
    with pytest.raises(ValueError, match="already has adapters"):
        lora.attach(model, rank=2, alpha=4, seed=0)
    with pytest.raises(ValueError, match="rank must be"):
        lora.attach(tower(), rank=DIM + 1, alpha=4, seed=0)
    odd = tower()
    odd[0].in_proj_weight = nn.Parameter(torch.zeros(2 * DIM, DIM))
    with pytest.raises(ValueError, match=r"not \[3d, d\]"):
        lora.attach(odd, rank=2, alpha=4, seed=0)


def test_the_image_tower_is_taken_from_an_encoder() -> None:
    class Model:
        visual = tower()

    class Encoder:
        _model = Model()

    assert lora.image_tower(Encoder()) is Model.visual


# --- loss ---


def test_focal_loss_with_gamma_zero_is_cross_entropy() -> None:
    logits = torch.randn(6, 4, generator=torch.Generator().manual_seed(0))
    target = torch.tensor([0, 1, 2, 3, 0, 1])
    expected = nn.functional.cross_entropy(logits, target)
    assert focal_loss(logits, target, gamma=0.0).item() == pytest.approx(expected.item())


def test_focal_loss_matches_its_formula_and_spares_easy_examples() -> None:
    logits = torch.tensor([[4.0, 0.0], [0.0, 0.5]])
    target = torch.tensor([0, 0])
    p = torch.softmax(logits, dim=-1)[:, 0]
    by_hand = (-((1 - p) ** 2) * p.log()).mean()
    assert focal_loss(logits, target, gamma=2.0).item() == pytest.approx(by_hand.item())
    easy = focal_loss(logits[:1], target[:1], gamma=2.0) / focal_loss(
        logits[:1], target[:1], gamma=0
    )
    hard = focal_loss(logits[1:], target[1:], gamma=2.0) / focal_loss(
        logits[1:], target[1:], gamma=0
    )
    assert easy < 0.01 < hard


def test_examples_without_a_label_take_no_part() -> None:
    logits = torch.randn(4, 3, generator=torch.Generator().manual_seed(0), requires_grad=True)
    target = torch.tensor([0, IGNORE, 2, IGNORE])
    loss = focal_loss(logits, target, gamma=2.0)
    assert loss.item() == pytest.approx(
        focal_loss(logits[[0, 2]], target[[0, 2]], gamma=2.0).item()
    )
    loss.backward()
    assert torch.all(logits.grad[[1, 3]] == 0) and torch.any(logits.grad[[0, 2]] != 0)

    nothing = focal_loss(logits, torch.full((4,), IGNORE), gamma=2.0)
    assert nothing.item() == 0 and nothing.requires_grad
    with pytest.raises(ValueError, match="negative"):
        focal_loss(logits, target, gamma=-1.0)


# --- sampler ---


def labels(weather: str, timeofday: str = "daytime", scene: str = "highway") -> dict[str, str]:
    return {"weather": weather, "timeofday": timeofday, "scene": scene}


REAL = (
    [labels("clear")] * 81
    + [labels("rainy", "night")] * 16
    + [labels("foggy", scene="tunnel")] * 4
    + [labels(UNDEFINED, UNDEFINED, UNDEFINED)] * 5
)
SYNTHETIC = [labels("foggy", "night", UNDEFINED)] * 12 + [labels("rainy", UNDEFINED, UNDEFINED)] * 4


def test_classes_are_drawn_in_proportion_to_a_power_of_their_real_count() -> None:
    weather = ClassSampler(REAL, power=0.5, synthetic_cap=0.5).class_probabilities()["weather"]
    assert weather == pytest.approx({"clear": 9 / 15, "rainy": 4 / 15, "foggy": 2 / 15})
    natural = ClassSampler(REAL, power=1.0, synthetic_cap=0.5).class_probabilities()["weather"]
    assert natural["foggy"] == pytest.approx(4 / 101)
    alike = ClassSampler(REAL, power=0.0, synthetic_cap=0.5).class_probabilities()["weather"]
    assert list(alike.values()) == pytest.approx([1 / 3] * 3)


def test_both_arms_draw_every_class_equally_often() -> None:
    alone = ClassSampler(REAL, power=0.5, synthetic_cap=0.5)
    mixed = ClassSampler(REAL, SYNTHETIC, power=0.5, synthetic_cap=0.5)
    assert mixed.class_probabilities() == alone.class_probabilities()
    # And in what is drawn, not only in what is promised: the same classes in the same
    # order, whatever the pools hold.
    _, asked_alone = alone.draw(np.random.default_rng(0), 3000)
    _, asked_mixed = mixed.draw(np.random.default_rng(0), 3000)
    assert asked_alone == asked_mixed
    foggy = sum(key == ("weather", "foggy") for key in asked_alone) / 3000
    assert foggy == pytest.approx(2 / 15 / 3, abs=0.01)


def test_synthetic_images_take_a_capped_share_of_their_class_only() -> None:
    mixed = ClassSampler(REAL, SYNTHETIC, power=0.5, synthetic_cap=0.5)
    assert mixed.synthetic_share("weather", "foggy") == 0.5  # 12 of 16, capped
    assert mixed.synthetic_share("weather", "rainy") == pytest.approx(4 / 20)
    assert mixed.synthetic_share("weather", "clear") == 0
    indices, asked = mixed.draw(np.random.default_rng(1), 6000)
    examples = REAL + SYNTHETIC
    for index, (label_type, name) in zip(indices, asked, strict=True):
        assert examples[index][label_type] == name
    foggy = [
        i >= len(REAL) for i, key in zip(indices, asked, strict=True) if key == ("weather", "foggy")
    ]
    assert sum(foggy) / len(foggy) == pytest.approx(0.5, abs=0.06)


def test_without_synthetic_images_only_real_ones_are_drawn() -> None:
    alone = ClassSampler(REAL, power=0.5, synthetic_cap=0.5)
    indices, asked = alone.draw(np.random.default_rng(2), 2000)
    assert indices.max() < len(REAL)
    assert {label_type for label_type, _ in asked} == set(LABEL_TYPES)
    assert alone.synthetic_share("weather", "foggy") == 0


def test_a_class_without_real_images_is_never_asked_for() -> None:
    mixed = ClassSampler(REAL, [labels("snowy")] * 3, power=0.5, synthetic_cap=0.5)
    assert "snowy" not in mixed.class_probabilities()["weather"]


def test_bad_settings_are_refused() -> None:
    with pytest.raises(ValueError, match="power"):
        ClassSampler(REAL, power=1.5, synthetic_cap=0.5)
    with pytest.raises(ValueError, match="synthetic_cap"):
        ClassSampler(REAL, power=0.5, synthetic_cap=1.0)
    with pytest.raises(ValueError, match="no real image"):
        ClassSampler([labels(UNDEFINED)], power=0.5, synthetic_cap=0.5)


# --- settings ---


def test_the_committed_settings_are_accepted_and_name_the_frozen_prompts() -> None:
    cfg = finetune_config.load(LORA_CONFIG)
    frozen = yaml.safe_load(Path("configs/labeling.yaml").read_text(encoding="utf-8"))
    assert cfg.prompts == frozen["frozen_prompts"]
    assert cfg.synth.is_file() and len(cfg.seeds) == 3
    assert [finetune_config.run_name(arm, 0) for arm in finetune_config.ARMS] == [
        "real-seed0",
        "real-synth-seed0",
    ]
    with pytest.raises(ValueError, match="arm must be"):
        finetune_config.run_name("synth", 0)


def test_the_learning_rate_warms_up_then_falls_to_almost_nothing() -> None:
    cfg = finetune_config.load(LORA_CONFIG)
    rates = [cfg.learning_rate_at(step) for step in range(cfg.steps)]
    assert rates[0] == pytest.approx(cfg.learning_rate / cfg.warmup_steps)
    assert max(rates) == pytest.approx(cfg.learning_rate)
    assert rates.index(max(rates)) in (cfg.warmup_steps - 1, cfg.warmup_steps)
    after = rates[cfg.warmup_steps :]
    assert all(a >= b for a, b in zip(after, after[1:], strict=False))
    assert 0 < rates[-1] < cfg.learning_rate / 1000
    with pytest.raises(ValueError, match="outside the run"):
        cfg.learning_rate_at(cfg.steps)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"seeds": [0, 0]}, "duplicate seeds"),
        ({"warmup_steps": 2000}, "warm-up must end"),
        ({"version": "l2"}, "declares version"),
        ({"rank": 0}, "greater than 0"),
        ({"momentum": 0.9}, "Extra inputs"),
    ],
)
def test_settings_the_scripts_are_not_written_for_are_refused(
    tmp_path: Path, change: dict[str, object], message: str
) -> None:
    doc = yaml.safe_load(LORA_CONFIG.read_text(encoding="utf-8")) | change
    path = tmp_path / LORA_CONFIG.name
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        finetune_config.load(path)


# --- scoring and comparing ---


class Corners:
    """Stand-in encoder: the embedding is the mean colour of the picture, as a unit vector."""

    dim = 3

    @property
    def preprocess(self):  # type: ignore[no-untyped-def]
        return lambda image: torch.from_numpy(np.asarray(image, dtype=np.float32)).mean(dim=(0, 1))

    def encode_images(self, batch: torch.Tensor) -> np.ndarray:
        rows: np.ndarray = (batch / batch.norm(dim=-1, keepdim=True)).numpy()
        return rows


def test_embedding_keeps_the_order_of_the_files(tmp_path: Path) -> None:
    colours = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 0)]
    paths = []
    for n, colour in enumerate(colours):
        paths.append(tmp_path / f"{n}.png")
        Image.new("RGB", (4, 4), colour).save(paths[-1])
    rows = evaluate.embed(Corners(), paths, batch_size=2, workers=0)
    assert rows.shape == (5, 3)
    assert rows.argmax(axis=1).tolist() == [0, 1, 2, 0, 1]
    assert evaluate.embed(Corners(), [], batch_size=2, workers=0).shape == (0, 3)


def matrices() -> dict[str, tuple[list[str], np.ndarray]]:
    eye = np.eye(8, dtype=np.float32)
    return {
        "weather": (["clear", "rainy", "foggy"], eye[:3]),
        "scene": (["highway", "tunnel"], eye[3:5]),
    }


def test_scores_are_those_of_the_zero_shot_evaluation() -> None:
    eye = np.eye(8, dtype=np.float32)
    # Weather: five images, the last one wrong. Scene: the third has no defined truth.
    embeddings = np.stack(
        [eye[0] + eye[3], eye[1] + eye[3], eye[2] + eye[4], eye[0] + eye[4], eye[0] + eye[3]]
    )
    truth = {
        "weather": ["clear", "rainy", "foggy", "clear", "rainy"],
        "scene": ["highway", "highway", UNDEFINED, "tunnel", "highway"],
    }
    scores = evaluate.score(embeddings, truth, matrices(), {t: v[:2] for t, v in truth.items()})
    assert scores["weather"]["accuracy"] == pytest.approx(0.8)
    assert scores["weather"]["classes"]["rainy"] == {"f1": pytest.approx(2 / 3), "support": 2}
    assert scores["weather"]["macro_f1"] == pytest.approx((0.8 + 2 / 3 + 1) / 3)
    assert scores["scene"]["n_scored"] == 4 and scores["scene"]["macro_f1"] == 1.0


def run_scores(weather: float, foggy: float) -> dict[str, object]:
    return {
        "weather": {
            "accuracy": weather,
            "macro_f1": weather,
            "classes": {"clear": {"f1": 0.9, "support": 90}, "foggy": {"f1": foggy, "support": 4}},
        }
    }


RUNS = [
    {"arm": "real", "seed": 0, "scores": run_scores(0.60, 0.30)},
    {"arm": "real", "seed": 1, "scores": run_scores(0.62, 0.34)},
    {"arm": "real+synth", "seed": 1, "scores": run_scores(0.66, 0.50)},
    {"arm": "real+synth", "seed": 0, "scores": run_scores(0.61, 0.40)},
]


def test_the_comparison_pairs_the_arms_by_seed() -> None:
    weather = evaluate.compare(RUNS)["label_types"]["weather"]
    assert weather["macro_f1"]["real"] == pytest.approx({"mean": 0.61, "min": 0.60, "max": 0.62})
    assert weather["macro_f1"]["real+synth"]["mean"] == pytest.approx(0.635)
    assert weather["difference"] == pytest.approx(0.025)
    assert weather["difference_per_seed"] == pytest.approx([0.01, 0.04])
    assert weather["classes"]["foggy"]["support"] == 4
    assert weather["classes"]["foggy"]["real+synth"]["mean"] == pytest.approx(0.45)


def test_a_comparison_of_unequal_arms_is_refused() -> None:
    with pytest.raises(ValueError, match="same seeds"):
        evaluate.compare(RUNS[:3])
    with pytest.raises(ValueError, match="same seeds"):
        evaluate.compare([*RUNS, {"arm": "other", "seed": 0, "scores": run_scores(0.5, 0.5)}])
    with pytest.raises(ValueError, match="twice"):
        evaluate.compare([*RUNS, RUNS[0], RUNS[3]])


@pytest.mark.parametrize("role", ["dev", "test"])
def test_the_report_shows_both_arms_the_baselines_and_the_difference(role: str) -> None:
    record = {
        "role": role,
        "images": 10000,
        "encoder": "open_clip:x",
        "prompts": "v5",
        "config": "configs/lora.l1.yaml",
        "ruler": {"macro_f1_here": {"weather": 0.48}, "tolerance": 1e-3, "passed": True},
        "baselines": {"zero-shot, frozen pipeline": {"weather": 0.48}},
        "comparison": evaluate.compare(RUNS),
        "training": {
            "real-seed0": {
                "real_images": 100,
                "synthetic_images": 0,
                "draws": 640,
                "synthetic_draws": 0,
                "steps": 10,
            },
            "real-synth-seed0": {
                "real_images": 100,
                "synthetic_images": 9,
                "draws": 640,
                "synthetic_draws": 64,
                "steps": 10,
            },
        },
    }
    text = evaluate.render_report(record)
    assert "| zero-shot, frozen pipeline | 48.00% |" in text
    assert "| LoRA, real | 61.00% (60.00% to 62.00%) |" in text
    assert "| real+synth minus real | +2.50 pp (per seed: +1.00 pp, +4.00 pp) |" in text
    assert "| foggy | 4 | 32.00% (30.00% to 34.00%) | 45.00% (40.00% to 50.00%) |" in text
    assert "| real-synth-seed0 | 100 | 9 | 640 | 64 (10.00%) | 10 |" in text
    assert ("read once" in text) == (role == "test")
    assert ("check the script" in text) == (role == "dev")
