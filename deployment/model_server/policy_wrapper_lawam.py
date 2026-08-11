# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
"""LaWAM policy server wrapper.

A specialization of :class:`PolicyServerWrapper` for the LaWAM (latent-world
action) framework. The model load is inherited unchanged; the differences are:

  * the normalization processor is the lawam-specific
    :class:`~deployment.model_server.policy_norm_processor_lawam.LaWAMNormProcessor`
    (the generic gr00t processor cannot resolve LaWAM ``data_mix`` values and
    expects a per-key ``unapply`` input rather than LaWAM's flat tensor);
  * the handshake ``metadata`` advertises the LaWAM inference contract
    (required example keys, ``horizon_sec``, ``action_hz``, latent ``action_dim``,
    flow parameters and the per-embodiment ``embodiment_id``) so eval clients
    can build correct ``examples`` without guessing.

LaWAM inference contract (see ``LatentWorldPolicyInferExample``): each request's
``examples`` is a list of dicts, every one requiring ``primary_image`` (list of
``(H, W, 3)`` uint8 arrays, whole-view), ``lang`` (str), ``embodiment_id`` (int)
and ``action_hz`` (float > 0). ``state`` / ``state_mask`` / ``wrist_image`` are
optional. State is fed **raw** (the framework pads it to ``flow_cfg.state_dim``
internally), so the server never normalizes state. The returned action chunk
length is ``floor(horizon_sec * action_hz)``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch

from deployment.model_server.policy_norm_processor_lawam import LaWAMNormProcessor
from deployment.model_server.policy_wrapper import PolicyServerWrapper
from starVLA.model.framework.base_framework import baseframework, merge_config_overrides
from starVLA.model.framework.share_tools import read_mode_config


def _flow_cfg(model_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the lawam ``action_model.flow_cfg`` dict (empty if absent)."""
    am = model_cfg.get("framework", {}).get("action_model", {})
    flow = am.get("flow_cfg", {})
    return flow if isinstance(flow, dict) else {}


def _training_obs_image_hw(model_cfg: Dict[str, Any]) -> Optional[list]:
    """Training image resolution (H, W) from the lawam vla_data config."""
    vla = model_cfg.get("datasets", {}).get("vla_data", {})
    size = vla.get("image_resolution") or vla.get("obs_image_size")
    if isinstance(size, (list, tuple)) and len(size) == 2:
        return [int(size[0]), int(size[1])]
    return None


class LaWAMPolicyWrapper(PolicyServerWrapper):
    """``PolicyServerWrapper`` that advertises the LaWAM inference contract.

    Inherits the base single-dataset/multi-dataset unnorm_key handling and the
    framework's ``predict_action`` forwarding; overrides the norm processor and
    the handshake metadata.
    """

    def __init__(
        self,
        ckpt_path: str,
        device: str = "cuda",
        use_bf16: bool = False,
        unnorm_key: Optional[str] = None,
        config_overrides: Sequence[str] | None = None,
    ) -> None:
        self._ckpt_path = str(ckpt_path)

        logging.info("LaWAMPolicyWrapper: loading framework from %s", ckpt_path)
        framework = baseframework.from_pretrained(ckpt_path, config_overrides=config_overrides)
        if use_bf16:
            framework = framework.to(torch.bfloat16)
        framework = framework.to(device).eval()
        self._framework = framework

        model_cfg, norm_stats = read_mode_config(ckpt_path)
        model_cfg = merge_config_overrides(model_cfg, config_overrides)
        self._model_cfg = model_cfg

        action_model_cfg = model_cfg["framework"]["action_model"]
        if "action_horizon" in action_model_cfg:
            self._action_chunk_size = int(action_model_cfg["action_horizon"])
        elif "future_action_window_size" in action_model_cfg:
            self._action_chunk_size = int(action_model_cfg["future_action_window_size"]) + 1
        else:
            raise ValueError(
                f"LaWAMPolicyWrapper: no action_horizon/future_action_window_size " f"in model config for {ckpt_path}"
            )

        self._default_unnorm_key = unnorm_key
        self._norm_processors: Dict[str, LaWAMNormProcessor] = {}
        self._available_unnorm_keys: list[str] = list(norm_stats.keys())
        self._image_hw = _training_obs_image_hw(model_cfg)

        if unnorm_key is not None or len(self._available_unnorm_keys) == 1:
            default_proc = self._get_processor(unnorm_key)
            self._default_unnorm_key = default_proc.unnorm_key
            logging.info(
                "LaWAMPolicyWrapper ready: action_chunk_size=%d, default_unnorm_key=%s, "
                "robot_type=%s, real_action_dim=%d, embodiment_id=%d, "
                "action_keys=%s, state_keys=%s, available_unnorm_keys=%s",
                self._action_chunk_size,
                default_proc.unnorm_key,
                default_proc.robot_type,
                default_proc.real_action_dim,
                default_proc.embodiment_id,
                default_proc.action_keys,
                default_proc.state_keys,
                default_proc.available_unnorm_keys,
            )
        else:
            logging.info(
                "LaWAMPolicyWrapper ready (multi-key): action_chunk_size=%d, "
                "available_unnorm_keys=%s — clients must pass unnorm_key per request.",
                self._action_chunk_size,
                self._available_unnorm_keys,
            )

    def _get_processor(self, unnorm_key: Optional[str]) -> LaWAMNormProcessor:
        cache_key = unnorm_key if unnorm_key is not None else "__default__"
        if cache_key not in self._norm_processors:
            self._norm_processors[cache_key] = LaWAMNormProcessor(
                self._ckpt_path, unnorm_key=unnorm_key, image_hw=self._image_hw
            )
        return self._norm_processors[cache_key]

    @property
    def metadata(self) -> Dict[str, Any]:
        """Model metadata + the LaWAM inference contract, sent at handshake."""
        flow = _flow_cfg(self._model_cfg)
        base = {
            "env": "starvla_policy_server",
            "policy_type": "LaWAM",
            "ckpt_path": self._ckpt_path,
            "action_chunk_size": self._action_chunk_size,
            "available_unnorm_keys": self._available_unnorm_keys,
            "default_unnorm_key": self._default_unnorm_key,
            "training_data_mix": self._model_cfg.get("datasets", {}).get("vla_data", {}).get("data_mix"),
            "training_obs_image_hw": self._image_hw,
            # LaWAM inference contract
            "horizon_sec": float(flow.get("horizon_sec", 0.4)),
            "latent_action_dim": int(flow.get("action_dim", -1)),
            "latent_state_dim": int(flow.get("state_dim", -1)),
            "use_state": bool(flow.get("use_state", False)),
            "default_cfg_guidance_scale": float(flow.get("cfg_guidance_scale", 1.0)),
            "default_num_inference_steps": int(flow.get("num_inference_steps", 10)),
            "required_example_keys": ["lang", "primary_image", "action_hz", "embodiment_id"],
            "optional_example_keys": ["state", "state_mask", "wrist_image"],
            "state_contract": (
                "LaWAM feeds state RAW (never normalized). `state` may be [D] or [T, D]; "
                "the framework pads it to latent_state_dim internally. If the policy was "
                "trained with use_state=false you may omit it."
            ),
            "action_length_contract": (
                "Returned action chunk length = floor(horizon_sec * action_hz). "
                "The client picks action_hz to match its control loop."
            ),
        }
        if self._default_unnorm_key is not None:
            proc = self._get_processor(self._default_unnorm_key)
            base.update(
                {
                    "robot_type": proc.robot_type,
                    "real_action_dim": proc.real_action_dim,
                    "real_state_dim": proc.real_state_dim,
                    "embodiment_id": proc.embodiment_id,
                    "action_keys": proc.action_keys,
                    "state_keys": proc.state_keys,
                    "action_key_dims": proc.action_key_dims,
                }
            )
        return base

    def predict_action(
        self,
        examples,
        unnorm_key: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, np.ndarray]:
        """Run the LaWAM framework, then un-normalize via training-time transforms.

        ``examples`` are forwarded verbatim to ``LaWAMFramework.predict_action``
        (a list of dicts with the keys in ``metadata["required_example_keys"]``).
        ``kwargs`` (``guidance_scale``, ``num_inference_steps``,
        ``return_intermediates``) are forwarded to the flow inference.

        Returns ``{"actions": np.ndarray[B, T, D]}`` -- un-normalized.
        """
        effective_key = unnorm_key if unnorm_key is not None else self._default_unnorm_key
        if effective_key is None:
            if len(self._available_unnorm_keys) == 1:
                effective_key = self._available_unnorm_keys[0]
            else:
                raise ValueError(
                    f"predict_action: unnorm_key not specified and no default set. "
                    f"Pass one of {self._available_unnorm_keys}."
                )
        proc = self._get_processor(effective_key)

        out = self._framework.predict_action(examples=examples, **kwargs)
        normalized = np.asarray(out["normalized_actions"])  # (B, T, D)

        unnorm = np.stack(
            [proc.unapply_actions(normalized[b]) for b in range(normalized.shape[0])],
            axis=0,
        )
        return {"actions": unnorm}
