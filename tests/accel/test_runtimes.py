"""The other inference runtimes against PyTorch, on a small tower.

Run in the environment under envs/accel (``uv run poe test-accel``); needs a GPU.
"""

from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.accel


class Tower(torch.nn.Module):
    """Small, but with the kinds of layers the real tower has."""

    image_size = (16, 16)

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.patches = torch.nn.Conv2d(3, 32, kernel_size=4, stride=4, bias=False)
        self.norm = torch.nn.LayerNorm(32)
        self.attention = torch.nn.MultiheadAttention(32, 4, batch_first=True)
        self.project = torch.nn.Linear(32, 8, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.norm(self.patches(x).flatten(2).transpose(1, 2))
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        return self.project(attended.mean(dim=1))  # type: ignore[no-any-return]


@pytest.fixture(scope="module")
def tower() -> torch.nn.Module:
    return Tower().eval().cuda()


def reference(tower: torch.nn.Module, pixels: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return tower(pixels).float()  # type: ignore[no-any-return]


@pytest.mark.parametrize(("precision", "tolerance"), [("fp32", 1e-3), ("fp16", 2e-2)])
@pytest.mark.parametrize("backend", ["onnxruntime", "tensorrt"])
def test_runtime_reproduces_the_tower(
    tower: torch.nn.Module, tmp_path: Path, backend: str, precision: str, tolerance: float
) -> None:
    from dsm.bench import accel

    built, seconds = accel.build(backend, tower, precision, 8, tmp_path)  # type: ignore[arg-type]
    steps = {"export_seconds", "runtime_load_seconds"}
    assert set(seconds) == steps | ({"engine_build_seconds"} if backend == "tensorrt" else set())
    assert all(value > 0 for value in seconds.values())
    for batch in (8, 3):  # the full batch and a shorter one
        pixels = torch.randn(batch, 3, 16, 16, device="cuda")
        expected = reference(tower, pixels)
        # The output is used at once, on PyTorch's own stream and without waiting for
        # the device: a runtime that returned before its stream had finished would hand
        # over memory that is still being written.
        difference = (built.encode(pixels).float() - expected).abs().max()
        assert float(difference) < tolerance
        out = built.encode(pixels)
        assert out.shape == (batch, 8)
        assert out.dtype == (torch.float16 if precision == "fp16" else torch.float32)
    # The tower handed in is left as it was: still full precision.
    assert next(tower.parameters()).dtype == torch.float32


@pytest.mark.parametrize("backend", ["onnxruntime", "tensorrt"])
def test_a_second_build_in_the_same_directory_is_of_the_second_tower(
    tower: torch.nn.Module, tmp_path: Path, backend: str
) -> None:
    from dsm.bench import accel

    other = Tower(seed=1).eval().cuda()
    pixels = torch.randn(4, 3, 16, 16, device="cuda")
    assert not torch.allclose(reference(tower, pixels), reference(other, pixels), atol=1e-2)
    accel.build(backend, tower, "fp32", 4, tmp_path)
    # Same shapes, same file names, other weights: nothing of the first build may be used.
    rebuilt, _ = accel.build(backend, other, "fp32", 4, tmp_path)
    assert torch.allclose(rebuilt.encode(pixels).float(), reference(other, pixels), atol=1e-3)


def test_an_engine_refuses_a_batch_larger_than_it_was_built_for(
    tower: torch.nn.Module, tmp_path: Path
) -> None:
    from dsm.bench import accel

    assert accel.export_onnx(tower, tmp_path / "tower.onnx", "fp32") > 0
    engine = tmp_path / "tower.engine"
    assert accel.build_engine(tmp_path / "tower.onnx", engine, 4, (16, 16)) > 0
    backend = accel.TrtBackend(engine, "fp32")
    with pytest.raises(RuntimeError, match="does not take"):
        backend.encode(torch.randn(8, 3, 16, 16, device="cuda"))


def test_build_rejects_an_unknown_runtime(tower: torch.nn.Module, tmp_path: Path) -> None:
    from dsm.bench import accel

    with pytest.raises(ValueError, match="unknown backend"):
        accel.build("openvino", tower, "fp32", 4, tmp_path)
    assert not any(tmp_path.iterdir())  # refused before anything was exported
