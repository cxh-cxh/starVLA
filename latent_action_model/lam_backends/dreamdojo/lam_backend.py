#!/usr/bin/env python
"""DreamDojo LAM backend adapter.

Exposes the DreamDojo pixel-space Latent Action Model (`external/lam` in the
DreamDojo repo, vendored here under `lam_backends/dreamdojo/modules`) through
the same interface the StarVLA `LatentWorldPolicyBackend` expects from its LAM,
so the two LAMs (LaWAM's DINOv3 feature-space VAE and DreamDojo's pixel VAE) can
be swapped behind one policy.

DreamDojo LAM is a 2-frame-motion VAE:

    z = Encoder([frame_t, frame_{t+1}])         # z in R^32
    frame_{t+1} = Decoder(frame_t, z)

It has no per-frame patch-token "vision features" of its own and no separate
"future feature" decode. The policy (laWAM.py) conditions its flow-matching
action head on `h_t` (current visual subgoal) and `h_t1_star` (future subgoal)
as `[B, num_vision_tokens, vision_dim]` tensors. We therefore expose the single
32-dim motion latent as a one-token subgoal:

  * `extract_vision_features(videos)` -> `[B, T, 1, 32]`, with every frame slot
    carrying the same latent `z` (so h_t == h_t1_gt == z): the "subgoal" of the
    pair is the latent itself.
  * `get_latent_action(...)["quantized"]` -> `[B, 1, 32]` (the distill-teacher
    latent, matching `pred_latent` when `num_action_queries == 1`).
  * `decoder(h_t, z)` -> identity (future-feature decode is disabled for this
    backend via `future_prediction: false`, so the policy never calls it with a
    pixel-decoder output it can't massage back to `[B, 1, 32]`).

The policy feeds the LAM ImageNet-normalized `[B, T, C, H, W]` float frames
(train) or a single `[B, C, H, W]` frame (infer). DreamDojo's LAM expects
`[B, 2, H, W, C]` in [0, 1]. We invert the ImageNet normalization and permute to
NHWC before encoding; `patchify` is resolution-flexible, so the policy's native
resolution (image_resolution=256) is accepted as-is.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .modules import LatentActionModel

# ImageNet normalization applied by the collator (batch_utils.IMAGENET_*).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# DreamDojo LAM hyperparameters; matches external/lam_project/config/lam_0.yaml
# used to train the released LAM_400k.ckpt.
DREAMDOJO_HYPERPARAMS = {
    "in_dim": 3,
    "model_dim": 1024,
    "latent_dim": 32,
    "patch_size": 16,
    "enc_blocks": 24,
    "dec_blocks": 24,
    "num_heads": 16,
    "dropout": 0.0,
}


class _EncoderShim:
    """Minimal stand-in for `LAMEncoder` exposing the attributes the policy reads."""

    grid_height = 1
    grid_width = 1
    num_frames = 2


def _to_pixel_nhwc(videos: torch.Tensor) -> torch.Tensor:
    """ImageNet-normalized [B,(T,)C,H,W] float -> [B,T,H,W,C] in [0,1].

    Accepts 4D (single frame, infer) or 5D (video, train) input.
    """
    x = videos.unsqueeze(1) if videos.dim() == 4 else videos  # [B,T,C,H,W]
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 1, 3, 1, 1)
    x = x * std + mean
    x = x.clamp(0.0, 1.0)
    return x.permute(0, 1, 3, 4, 2).contiguous()  # [B,T,H,W,C]


class DreamDojoLAMBackend(nn.Module):
    """Wraps the DreamDojo LAM behind the policy's LAM interface."""

    def __init__(
        self,
        model: LatentActionModel,
        *,
        code_dim: int = 32,
        num_frames: int = 2,
    ) -> None:
        super().__init__()
        self.model = model
        self.code_dim = int(code_dim)
        self.input_dim = int(code_dim)  # one-token subgoal: per-token feature dim == latent dim
        self.encoder = _EncoderShim()
        self.num_frames = int(num_frames)

    # -- conversion helpers ------------------------------------------------
    def _encode_pair(self, first: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        """Encode the motion from `first` to `last` into a 32-dim latent.

        first/last: [B, C, H, W] ImageNet-normalized. Returns z_mu [B, latent_dim].
        """
        pair = torch.stack([first, last], dim=1)  # [B,2,C,H,W]
        pair = _to_pixel_nhwc(pair)  # [B,2,H,W,C] in [0,1]
        out = self.model.encode(pair)  # {"z_mu": [B*1, latent_dim], ...}
        return out["z_mu"]

    def _extract_single_subgoal(self, videos: torch.Tensor) -> torch.Tensor:
        """Return the single-token subgoal z [B, 1, code_dim] for the clip/motion."""
        if videos.dim() == 4:
            first = videos
            last = videos
        else:
            first = videos[:, 0, :, :, :]
            last = videos[:, -1, :, :, :]
        z = self._encode_pair(first, last)  # [B, latent_dim]
        return z.unsqueeze(1)  # [B, 1, code_dim]

    # -- policy interface ---------------------------------------------------
    @torch.no_grad()
    def extract_vision_features(self, videos: torch.Tensor) -> torch.Tensor:
        """videos: [B, T, C, H, W] (train) or [B, C, H, W] (infer) ImageNet-norm.

        Returns [B, T, 1, code_dim]: every frame slot carries the pair's latent z,
        so h_t = features[:, 0] and h_t1_gt = features[:, -1] are both z.
        """
        z = self._extract_single_subgoal(videos)  # [B, 1, code_dim]
        t = videos.shape[1] if videos.dim() == 5 else 1
        return z.unsqueeze(1).expand(-1, t, -1, -1)

    @torch.no_grad()
    def get_latent_action(
        self,
        videos: torch.Tensor,
        states: Optional[torch.Tensor] = None,
        dec_videos: Optional[torch.Tensor] = None,
        state_mask: Optional[torch.Tensor] = None,
        predict_future_frame: bool = False,
        user_specific: Any = None,
        embodiment_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Return the distill-teacher latent. `quantized` is [B, 1, code_dim]."""
        z = self._extract_single_subgoal(videos)  # [B, 1, code_dim]
        return {"quantized": z}

    @torch.no_grad()
    def decoder(self, features: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Identity future-feature decode.

        The policy only calls `decoder` when `future_prediction=true`, which is
        disabled for this backend (there is no separate future feature to decode).
        """
        return features


def load_dreamdojo_lam(
    ckpt_path: str | Path,
    yaml_path: str | Path | None = None,
    *,
    device: str = "cuda",
) -> DreamDojoLAMBackend:
    """Build the frozen DreamDojo LAM from the released checkpoint.

    The checkpoint's state_dict uses the Lightning `lam.` prefix; we strip it and
    strict-load into a bare `LatentActionModel`. Hyperparameters are hardcoded
    from `lam_0.yaml` (the released LAM_400k.ckpt was trained with them).
    """
    model = LatentActionModel(**DREAMDOJO_HYPERPARAMS).to("cpu")

    state = torch.load(str(ckpt_path), map_location="cpu")["state_dict"]
    renamed = {k.replace("lam.", "", 1): v for k, v in state.items()}
    # Strict load surfaces any missing / shape-mismatched keys.
    model.load_state_dict(renamed, strict=True)

    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return DreamDojoLAMBackend(model=model, code_dim=DREAMDOJO_HYPERPARAMS["latent_dim"]).to(device)