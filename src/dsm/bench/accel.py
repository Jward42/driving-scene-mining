"""The image tower in other runtimes: ONNX Runtime and TensorRT.

Needs the environment under ``envs/accel``; nothing in the pipeline imports this module.

Both runtimes start from an exported ONNX file. The half-precision file is exported from
a copy of the tower whose weights and input were cast to half precision, so every tensor
in it is float16. That is another precision policy than the pipeline's: autocast keeps
some operations (normalisation layers, the softmax of attention) in float32. What a
runtime computes in internally is its own business; how far the embeddings move is
measured by the report, not assumed.

Nothing is reused between calls: :func:`build` exports and builds again into the directory
it is given. A file kept from an earlier call could belong to other weights or another
version of a runtime, and a set-up time that sometimes includes the build and sometimes
only loads its result is not a number.

Buffers stay on the GPU. A runtime is handed the address of the input tensor and of an
output tensor PyTorch allocated, and has finished when ``encode`` returns, so the
surrounding loop can time it like any other backend.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from dsm.bench.backends import input_size
from dsm.bench.passes import Encoder

INPUT, OUTPUT = "pixels", "features"
Precision = Literal["fp16", "fp32"]


def _dtype(precision: Precision) -> torch.dtype:
    return torch.float16 if precision == "fp16" else torch.float32


def export_onnx(tower: torch.nn.Module, path: Path, precision: Precision) -> float:
    """Export the tower with a free batch dimension to ``path``; return the seconds it took."""
    started = time.perf_counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    model = copy.deepcopy(tower).eval().to(_dtype(precision))
    device = next(model.parameters()).device
    height, width = input_size(tower)
    example = torch.randn(2, 3, height, width, device=device, dtype=_dtype(precision))
    program = torch.onnx.export(
        model,
        (example,),
        dynamo=True,
        input_names=[INPUT],
        output_names=[OUTPUT],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=1024)},),
    )
    if program is None:
        raise RuntimeError("the exporter returned no program")
    tmp = path.with_name(path.name + ".tmp")
    program.save(str(tmp))
    tmp.replace(path)
    return time.perf_counter() - started


class OrtBackend:
    """ONNX Runtime with its CUDA execution provider, input and output bound on the GPU."""

    def __init__(self, model: Path, precision: Precision) -> None:
        import onnxruntime as ort

        # The provider needs the CUDA libraries in the process before it is loaded. Those
        # PyTorch brought are there already; this adds the ones installed next to them.
        ort.preload_dlls()
        self._session = ort.InferenceSession(
            str(model), providers=[("CUDAExecutionProvider", {"device_id": 0})]
        )
        # A session quietly falls back to the CPU when the provider cannot be loaded.
        if self._session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError(f"session runs on {self._session.get_providers()}, not on CUDA")
        self._torch_type = _dtype(precision)
        self._numpy_type = np.float16 if precision == "fp16" else np.float32
        self._dim = int(self._session.get_outputs()[0].shape[1])

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        x = pixels.to(self._torch_type).contiguous()
        out = torch.empty((len(x), self._dim), dtype=self._torch_type, device=x.device)
        binding = self._session.io_binding()
        binding.bind_input(INPUT, "cuda", 0, self._numpy_type, tuple(x.shape), x.data_ptr())
        binding.bind_output(OUTPUT, "cuda", 0, self._numpy_type, tuple(out.shape), out.data_ptr())
        # The runtime works on its own stream: the cast above has to be finished first.
        torch.cuda.current_stream().synchronize()
        self._session.run_with_iobinding(binding)
        return out


def build_engine(model: Path, engine: Path, batch_size: int, shape: tuple[int, int]) -> float:
    """Build a TensorRT engine for batches of up to ``batch_size``; return the seconds it took,
    from reading the model file to the engine file being written.

    TensorRT takes the precision of every layer from the ONNX file, so a half-precision
    engine is built from the half-precision export.
    """
    import tensorrt as trt

    started = time.perf_counter()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(model)):
        errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not read {model}: {errors}")
    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    full = (batch_size, 3, *shape)
    profile.set_shape(INPUT, (1, 3, *shape), full, full)
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT built no engine")
    tmp = engine.with_name(engine.name + ".tmp")
    tmp.write_bytes(bytes(plan))
    tmp.replace(engine)
    return time.perf_counter() - started


class TrtBackend:
    """A TensorRT engine on a CUDA stream of its own, buffers bound by address.

    TensorRT asks for a stream other than the default one, which is the stream PyTorch
    works on. The two are therefore brought in step by hand: PyTorch's stream is drained
    before the engine reads the input, and the engine's stream before the output is used.
    """

    def __init__(self, engine: Path, precision: Precision) -> None:
        import tensorrt as trt

        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        self._engine: Any = self._runtime.deserialize_cuda_engine(engine.read_bytes())
        if self._engine is None:
            raise RuntimeError(f"{engine} is not an engine this TensorRT can load")
        self._context: Any = self._engine.create_execution_context()
        self._stream = torch.cuda.Stream()
        self._torch_type = _dtype(precision)
        self._dim = int(self._engine.get_tensor_shape(OUTPUT)[1])

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        x = pixels.to(self._torch_type).contiguous()
        out = torch.empty((len(x), self._dim), dtype=self._torch_type, device=x.device)
        if not self._context.set_input_shape(INPUT, tuple(x.shape)):
            raise RuntimeError(f"the engine does not take batches of shape {tuple(x.shape)}")
        self._context.set_tensor_address(INPUT, x.data_ptr())
        self._context.set_tensor_address(OUTPUT, out.data_ptr())
        torch.cuda.current_stream().synchronize()
        if not self._context.execute_async_v3(self._stream.cuda_stream):
            raise RuntimeError("TensorRT did not accept the batch")
        self._stream.synchronize()
        return out


def build(
    backend: str,
    tower: torch.nn.Module,
    precision: Precision,
    batch_size: int,
    models_dir: Path,
) -> tuple[Encoder, dict[str, float]]:
    """Export ``tower`` and bring it up in ``backend``: the encoder and what each step took.

    Whatever ``models_dir`` held under the same names is overwritten.
    """
    if backend not in ("onnxruntime", "tensorrt"):
        raise ValueError(f"unknown backend {backend!r}")
    model = models_dir / f"tower-{precision}.onnx"
    seconds = {"export_seconds": export_onnx(tower, model, precision)}
    encoder: Encoder
    if backend == "tensorrt":
        engine = models_dir / f"tower-{precision}-b{batch_size}.engine"
        seconds["engine_build_seconds"] = build_engine(model, engine, batch_size, input_size(tower))
        started = time.perf_counter()
        encoder = TrtBackend(engine, precision)
    else:
        started = time.perf_counter()
        encoder = OrtBackend(model, precision)
    seconds["runtime_load_seconds"] = time.perf_counter() - started
    return encoder, seconds
