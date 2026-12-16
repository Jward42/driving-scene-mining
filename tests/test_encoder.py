"""Checks of the encoder wrapper that need neither a GPU nor downloaded weights."""

import warnings

import numpy as np
import pytest
import torch

from dsm.embed.encoder import (
    ModelLoadError,
    OpenClipEncoder,
    check_activation,
    l2_normalise,
    model_warnings_are_errors,
)
from dsm.embed.spec import ModelSpec


def test_weights_for_another_activation_function_are_refused() -> None:
    # open_clip builds `ViT-L-14` with the standard GELU, while the OpenAI weights were
    # trained with the "quick" approximation. The library only warns and the model then
    # runs with slightly wrong activations in every layer. The check reads the library's
    # own tables before any weight is fetched, so this test needs no network.
    spec = ModelSpec(name="ViT-L-14", pretrained="openai", resize_mode="shortest")
    with pytest.raises(ModelLoadError, match="QuickGELU mismatch"):
        OpenClipEncoder(spec, device="cpu")
    check_activation(spec.model_copy(update={"name": "ViT-L-14-quickgelu"}))
    with pytest.raises(ModelLoadError, match="does not list"):
        check_activation(spec.model_copy(update={"pretrained": "no-such-tag"}))


def test_half_precision_features_are_normalised_in_float32() -> None:
    features = torch.tensor([[3.0, 4.0], [0.3, 0.4]], dtype=torch.float16)
    rows = l2_normalise(features)
    assert rows.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(rows[0], [0.6, 0.8], atol=1e-3)


def test_only_warnings_about_the_model_become_errors() -> None:
    with model_warnings_are_errors():
        with pytest.raises(UserWarning, match="mismatch"):
            warnings.warn("QuickGELU mismatch", UserWarning, stacklevel=1)
        with pytest.raises(RuntimeWarning):
            warnings.warn("overflow encountered", RuntimeWarning, stacklevel=1)
        # A dependency announcing a future API change must not block a valid model.
        with pytest.warns(FutureWarning):
            warnings.warn("argument x is deprecated", FutureWarning, stacklevel=1)
        with pytest.warns(DeprecationWarning):
            warnings.warn("old", DeprecationWarning, stacklevel=1)
