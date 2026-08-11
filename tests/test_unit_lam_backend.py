# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
#
# Tests for the UniT latent-action-tokenizer backend (XPENG, GR00T N1.5-based):
#   - UnitLAMBackend exposes the LaWAM-policy interface (code_dim/input_dim/encoder)
#     and drives UniT's vision-only path (pv=1, pa=0).
#   - extract_vision_features(video) -> [B, T, query_num, input_dim].
#   - get_latent_action(video)["quantized"] -> [B, query_num, code_dim].
#   - load_latent_action_model(..., backend="unit") dispatches to the backend.
#
# Gated on CPU (LAWAM_LAM_DEVICE=cpu) and skipped if the DINOv2-large backbone
# cannot be downloaded/constructed (e.g. offline host with no HF cache).

import json
import os
import tempfile

import pytest
import torch

os.environ.setdefault("LAWAM_LAM_DEVICE", "cpu")

from latent_action_model.core.lam_model import load_latent_action_model
from latent_action_model.lam_backends.unit.lam_backend import UnitLAMBackend
from latent_action_model.lam_backends.unit.tokenizer import GR00T_Tokenizer, GR00T_Tokenizer_Config

_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "latent_action_model",
    "lam_backends",
    "unit",
    "config.json",
)


def _build_backend_and_ckpt():
    """Build a (random-init) UnitLAMBackend and a synthetic wrapped checkpoint.

    Raises pytest.skip if the UniT network (incl. DINOv2-large) can't be built.
    """
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        config_dict = json.load(f)
    try:
        model = GR00T_Tokenizer(config=GR00T_Tokenizer_Config(**config_dict)).to("cpu")
    except Exception as exc:  # e.g. no network to fetch DINOv2-large
        pytest.skip(f"UniT tokenizer could not be built (DINOv2 unavailable?): {exc}")
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    backend = UnitLAMBackend(
        model=model,
        code_dim=32,
        input_dim=1024,
        num_vision_tokens=8,
        num_frames=2,
    )
    return backend, config_dict


def _synthetic_ckpt(model) -> str:
    """Save a random state dict (wrapped like a trainer checkpoint) to a temp .pt."""
    sd = model.state_dict()
    torch.manual_seed(0)
    for k in sd:
        sd[k] = torch.randn_like(sd[k])
    path = tempfile.mktemp(suffix=".pt")
    torch.save({"state_dict": sd}, path)
    return path


def _video(batch=2, t=2):
    # Fake ImageNet-normalized video frames at DINOv2-large's native 224x224.
    return torch.randn(batch, t, 3, 224, 224)


def test_backend_interface():
    backend, _ = _build_backend_and_ckpt()
    assert backend.code_dim == 32
    assert backend.input_dim == 1024
    assert backend.query_num == 8
    assert backend.encoder.grid_height * backend.encoder.grid_width == 8
    assert backend.encoder.num_frames == 2


def test_extract_vision_features_shape():
    backend, _ = _build_backend_and_ckpt()
    video = _video(batch=2, t=5)
    feats = backend.extract_vision_features(video)
    assert feats.shape == (2, 5, 8, 1024), feats.shape
    # Single-image (inference) input -> [B, 1, Q, input_dim].
    single = backend.extract_vision_features(video[:, 0])
    assert single.shape == (2, 1, 8, 1024), single.shape


def test_get_latent_action_shape():
    backend, _ = _build_backend_and_ckpt()
    out = backend.get_latent_action(_video())
    assert out["quantized"].shape == (2, 8, 32), out["quantized"].shape
    assert out["indices"].shape[-1] == 2  # 2 RVQ codebooks


def test_dispatch_unit_backend():
    backend, _ = _build_backend_and_ckpt()
    ckpt = _synthetic_ckpt(backend.model)
    try:
        lam = load_latent_action_model(ckpt, _CONFIG_PATH, backend="unit", device="cpu")
    finally:
        os.unlink(ckpt)
    assert type(lam).__name__ == "UnitLAMBackend"
    assert lam.code_dim == 32 and lam.input_dim == 1024
    assert lam.get_latent_action(_video())["quantized"].shape == (2, 8, 32)


def test_decoder_identity():
    backend, _ = _build_backend_and_ckpt()
    feats = torch.randn(2, 8, 1024)
    emb = torch.randn(2, 8, 32)
    assert torch.equal(backend.decoder(feats, emb), feats)
