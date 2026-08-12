#!/usr/bin/env python
"""UniT LAM backend adapter.

Exposes the UniT VQ latent-action tokenizer (XPENG, built on GR00T N1.5) through
the same interface the StarVLA ``LatentWorldPolicyBackend`` expects from its LAM,
so UniT can be swapped behind the LaWAM policy alongside LaWAM's native DINOv3 VAE
(``lawam``) and DreamDojo's pixel VAE (``dreamdojo``).

UniT is a tri-branch cross-reconstruction VQ tokenizer (action→vision,
vision→action, fusion → RVQ discrete latent). The LaWAM policy, however, is
**video-only**: its ``get_latent_action`` teacher call passes no ground-truth
actions. We therefore drive UniT's **vision-only path** (``pv=1, pa=0``), which is
exactly the "vision-only" scenario UniT itself trains with:

  * ``extract_vision_features(videos)`` -> ``[B, T, query_num, hidden]``.
    Runs the UniT *vision branch* on (obs = first frame, goal = last frame) to
    produce the M-Former query tokens ``[B, query_num, hidden]`` and replicates
    them across the ``T`` frame slots, so ``h_t == h_t1_gt`` (the policy's current
    and future subgoals are both the vision-anchored physical intent).
  * ``get_latent_action(...)["quantized"]`` -> ``[B, query_num, e_dim]``.
    Runs the vision-only fusion → ``vq_down_resampler`` → RVQ to return the
    quantized latent (the distill-teacher target, matching ``pred_latent``).

Backend parameters (derived from UniT's ``config.json``): ``code_dim = vq_cfg.e_dim``
(32), ``input_dim = hidden_size`` (1024), ``num_vision_tokens = query_num`` (8),
``encoder.num_frames = 2``. The **policy config must set ``num_action_queries: 8``**
to match UniT's ``query_num``, and ``image_resolution: 224`` (DINOv2-large's native
patch grid).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .tokenizer import GR00T_Tokenizer, GR00T_Tokenizer_Config

# ImageNet normalization applied by the collator (batch_utils.IMAGENET_*).
# UniT's vision branch / DINOv2 expect ImageNet-normalized pixels, which is what
# the policy already feeds the LAM, so no denormalization is needed here.


class _EncoderShim:
    """Minimal stand-in exposing the attributes the policy reads off ``lam.encoder``."""

    def __init__(self, num_vision_tokens: int, num_frames: int) -> None:
        self.grid_height = 1
        self.grid_width = int(num_vision_tokens)
        self.num_frames = int(num_frames)


class UnitLAMBackend(nn.Module):
    """Wraps the UniT tokenizer behind the policy's LAM interface (vision-only path)."""

    def __init__(
        self,
        model: GR00T_Tokenizer,
        *,
        code_dim: int,
        input_dim: int,
        num_vision_tokens: int,
        num_frames: int = 2,
    ) -> None:
        super().__init__()
        self.model = model
        self.code_dim = int(code_dim)
        self.input_dim = int(input_dim)
        self.num_frames = int(num_frames)
        self.query_num = int(getattr(model, "query_num", num_vision_tokens))
        self.encoder = _EncoderShim(num_vision_tokens=num_vision_tokens, num_frames=num_frames)

    # ------------------------------------------------------------------ #
    # vision-only UniT encode helpers
    # ------------------------------------------------------------------ #
    def _vision_tokens(self, first: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        """Encode the obs→goal pair into UniT vision-branch query tokens.

        first/last: [B, C, H, W] ImageNet-normalized. Returns [B, query_num, hidden].
        """
        batch_size = first.shape[0]
        visual_tokens, _, _ = self.model.vision_branch(
            obs_input=first,
            goal_input=last,
            batch_size=batch_size,
        )
        return visual_tokens

    def _vision_latent(self, first: torch.Tensor, last: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Vision-only fused latent: vision tokens → vq_down_resampler → RVQ.

        first/last: [B, C, H, W]. Returns {"quantized": [B, Q, e_dim],
        "indices": [B, Q, num_codebooks]}.
        """
        batch_size = first.shape[0]
        visual_tokens = self._vision_tokens(first, last)  # [B, Q, hidden]
        device, dtype = first.device, first.dtype
        # pa=0 zeroes the action contribution in the fusion router, so the action
        # tokens only need to be a well-shaped tensor (all paths are computed).
        action_tokens = torch.zeros(batch_size, self.query_num, self.input_dim, device=device, dtype=dtype)
        pv = torch.ones(batch_size, device=device, dtype=torch.long)
        pa = torch.zeros(batch_size, device=device, dtype=torch.long)

        unit_tokens = self.model.fusion(visual_tokens, action_tokens, pv, pa)  # [B, Q, hidden]
        unit_tokens_down = self.model.vq_down_resampler(unit_tokens)  # [B, Q, e_dim]
        quantized, indices, _ = self.model.vq(unit_tokens_down)
        return {"quantized": quantized, "indices": indices}

    # ------------------------------------------------------------------ #
    # policy interface
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def extract_vision_features(self, videos: torch.Tensor) -> torch.Tensor:
        """videos: [B, T, C, H, W] (train) or [B, C, H, W] (infer) ImageNet-norm.

        Returns [B, T, query_num, hidden]: every frame slot carries UniT's
        vision-anchored query tokens for the (first, last) pair, so
        h_t = features[:, 0] and h_t1_gt = features[:, -1] are both the subgoal.
        """
        if videos.dim() == 4:
            first = videos
            last = videos
        else:
            first = videos[:, 0, :, :, :]
            last = videos[:, -1, :, :, :]
        tokens = self._vision_tokens(first, last)  # [B, query_num, hidden]
        t = videos.shape[1] if videos.dim() == 5 else 1
        return tokens.unsqueeze(1).expand(-1, t, -1, -1)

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
        """Return the distill-teacher latent. ``quantized`` is [B, query_num, e_dim]."""
        if videos.dim() == 4:
            first = videos
            last = videos
        else:
            first = videos[:, 0, :, :, :]
            last = videos[:, -1, :, :, :]
        return self._vision_latent(first, last)

    @torch.no_grad()
    def decoder(self, features: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Identity future-feature decode.

        The policy only calls ``decoder`` when ``future_prediction=true``, which is
        disabled for this backend (there is no separate future feature to decode).
        """
        return features


def _load_safetensors_sharded(dir_path: Path) -> Dict[str, torch.Tensor]:
    """Load a sharded ``model.safetensors`` checkpoint (index in the same dir)."""
    import json as _json

    from safetensors.torch import load_file

    with open(dir_path / "model.safetensors.index.json", "r", encoding="utf-8") as f:
        weight_map = _json.load(f)["weight_map"]
    state: Dict[str, torch.Tensor] = {}
    shard_cache: Dict[str, Dict[str, torch.Tensor]] = {}
    for name, shard_file in weight_map.items():
        if shard_file not in shard_cache:
            shard_cache[shard_file] = load_file(str(dir_path / shard_file))
        if name in shard_cache[shard_file]:
            state[name] = shard_cache[shard_file][name]
    return state


def _resolve_state_dict(ckpt_path: str) -> Dict[str, torch.Tensor]:
    """Load a UniT tokenizer state dict from a ``.pt``/``.bin``/safetensors file or an HF dir."""
    path = Path(ckpt_path)
    if path.is_dir():
        # Sharded safetensors (HF checkpoint format) -> model.safetensors.index.json.
        if (path / "model.safetensors.index.json").exists():
            return _load_safetensors_sharded(path)
        for name in ("pytorch_model.bin", "model.safetensors", "model.pt", "pytorch_model.pt"):
            candidate = path / name
            if candidate.exists():
                path = candidate
                break
        else:
            raise FileNotFoundError(f"No UniT tokenizer checkpoint found under {ckpt_path}")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path))
    else:
        state = torch.load(str(path), map_location="cpu")
    if isinstance(state, dict):
        # Unwrap a Lightning / trainer wrapper if present.
        for key in ("state_dict", "model", "model_state_dict"):
            if key in state and isinstance(state[key], dict):
                if any(k.startswith(("vision_branch", "action_branch", "fusion", "vq", "bridge")) for k in state[key]):
                    state = state[key]
                    break
    return state


def load_unit_lam(
    ckpt_path: str | Path,
    yaml_path: str | Path | None = None,
    *,
    device: str = "cuda",
) -> UnitLAMBackend:
    """Build the frozen UniT tokenizer and wrap it as a LAM backend.

    ``yaml_path`` points at UniT's architecture ``config.json`` (the vendored
    ``latent_action_model/lam_backends/unit/config.json`` by default). ``ckpt_path``
    is a UniT tokenizer state dict (``.pt``/``.bin``) or a HF-format directory.

    ``UNIT_DINOV2_PATH`` overrides the DINOv2 backbone id / local path (default
    ``facebook/dinov2-large``, downloaded lazily at construction).
    """
    config_path = Path(yaml_path) if yaml_path is not None else Path(__file__).parent / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config_dict = json.load(f)

    # Allow overriding the DINOv2 backbone (e.g. a local path for offline hosts).
    bakc = config_dict.setdefault("backbone_cfg", {})
    bakc.setdefault("dinov2_path", "facebook/dinov2-large")
    bakc["dinov2_path"] = os.environ.get("UNIT_DINOV2_PATH", bakc["dinov2_path"])

    config = GR00T_Tokenizer_Config(**config_dict)
    # Build on CPU first so checkpoint loading works across GPU and non-GPU hosts.
    model = GR00T_Tokenizer(config=config).to("cpu")

    state = _resolve_state_dict(str(ckpt_path))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[UnitLAMBackend] missing checkpoint keys: {len(missing)} (first 5: {missing[:5]})")
    if unexpected:
        print(f"[UnitLAMBackend] unexpected checkpoint keys: {len(unexpected)} (first 5: {unexpected[:5]})")

    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    vq_cfg = config_dict.get("vq_cfg", {})
    backend = UnitLAMBackend(
        model=model,
        code_dim=int(vq_cfg.get("e_dim", config_dict.get("code_dim", 32))),
        input_dim=int(config_dict.get("hidden_size", 1024)),
        num_vision_tokens=int(config_dict.get("query_num", 8)),
        num_frames=2,
    )
    return backend.to(device)
