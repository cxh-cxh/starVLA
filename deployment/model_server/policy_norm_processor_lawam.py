# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
"""LaWAM policy normalization processor.

Mirror of :class:`PolicyNormProcessor` for the LaWAM (latent-world) framework.
Two differences from the gr00t path make a dedicated processor necessary:

  1. **Registry.** The training-time ``DataConfig`` is resolved from the
     LaWAM registry (``starVLA.dataloader.lawam.data_config.ROBOT_TYPE_CONFIG_MAP``)
     instead of the gr00t one. The gr00t ``PolicyNormProcessor`` cannot resolve
     LaWAM ``data_mix`` values (e.g. ``libero``, ``robotwin``).

  2. **Flat action tensor.** Every lawam ``transform()`` pipeline terminates in
     a :class:`ConcatTransform` (unlike gr00t, where it is optional). Its
     ``unapply`` pops a *flat* ``"action": (T, D)`` tensor and splits it into
     per-key channels, which the per-key ``StateActionTransform`` then
     denormalizes. So ``unapply_actions`` feeds ``{"action": flat}`` rather than
     the per-key dict the gr00t processor builds.

The video channels are also handled here: the lawam ``DataConfig``s include
video transforms whose ``set_metadata`` requires per-view ``VideoMetadata``
(resolution/channels/fps), which the generic gr00t metadata builder does not
produce. This processor injects that video metadata before binding.

State is **not** normalized for LaWAM: the framework feeds raw state (padded to
``flow_cfg.state_dim``) at inference, so only actions round-trip through the
training-time transform here.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from deployment.model_server.policy_norm_processor import (
    _build_dataset_metadata,
    _infer_key_dims,
)
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag as GRootEmbodimentTag
from starVLA.dataloader.gr00t_lerobot.schema import DatasetMetadata, VideoMetadata
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
from starVLA.dataloader.lawam.data_config import (
    ROBOT_TYPE_CONFIG_MAP as LAWAM_ROBOT_TYPE_CONFIG_MAP,
)
from starVLA.dataloader.lawam.embodiment_tags import (
    EMBODIMENT_TAG_MAPPING,
    ROBOT_TYPE_TO_EMBODIMENT_TAG,
)
from starVLA.dataloader.lawam.mixtures import (
    DATASET_NAMED_MIXTURES as LAWAM_DATASET_NAMED_MIXTURES,
)
from starVLA.model.framework.share_tools import read_mode_config

logger = logging.getLogger(__name__)


def _resolve_lawam_robot_type(
    model_cfg: dict,
    unnorm_key: Optional[str] = None,
) -> str:
    """Resolve the training-time robot_type from a lawam checkpoint config.

    Identical convention to the gr00t path: ``cfg.datasets.vla_data.data_mix``
    is a key in the lawam ``DATASET_NAMED_MIXTURES`` whose value is a list of
    ``(dataset_name, weight, robot_type)`` tuples. Multi-robot mixtures are
    disambiguated via ``unnorm_key`` (which matches the top-level stats key).
    """
    try:
        data_mix = model_cfg["datasets"]["vla_data"]["data_mix"]
    except (KeyError, TypeError) as e:
        raise KeyError(
            "ckpt config.yaml is missing `datasets.vla_data.data_mix`; "
            "cannot resolve the lawam training-time robot_type."
        ) from e

    if data_mix not in LAWAM_DATASET_NAMED_MIXTURES:
        raise KeyError(
            f"data_mix={data_mix!r} not in the lawam DATASET_NAMED_MIXTURES "
            f"(available: {sorted(LAWAM_DATASET_NAMED_MIXTURES.keys())[:20]} ...)."
        )

    mixture = LAWAM_DATASET_NAMED_MIXTURES[data_mix]
    robot_types = sorted({entry[2] for entry in mixture})

    if len(robot_types) == 1:
        return robot_types[0]
    if unnorm_key is not None and unnorm_key in robot_types:
        return unnorm_key
    raise ValueError(
        f"data_mix={data_mix!r} contains multiple robot_types {robot_types}. "
        f"Pass `unnorm_key` matching one of them to disambiguate "
        f"(e.g. unnorm_key={robot_types[0]!r})."
    )


# Per-key dims for the lawam DataConfigs whose action/state keys are
# non-uniform (the gr00t `_infer_key_dims` uniform-division heuristic cannot
# split them). Keyed by robot_type; `sum(dims) == action_dim` must hold.
# The ALOHA/Agilex dual-arm 14-DoF layout is the real-robot target.
_LAWAM_KEY_DIMS: Dict[str, Tuple[Dict[str, int], Dict[str, int]]] = {
    "agilex": (
        {
            "action.left_joints": 6,
            "action.left_gripper": 1,
            "action.right_joints": 6,
            "action.right_gripper": 1,
        },
        {
            "state.left_joints": 6,
            "state.left_gripper": 1,
            "state.right_joints": 6,
            "state.right_gripper": 1,
        },
    ),
    "robotwin_joint": (
        {
            "action.left_joints": 6,
            "action.left_gripper": 1,
            "action.right_joints": 6,
            "action.right_gripper": 1,
        },
        {
            "state.left_joints": 6,
            "state.left_gripper": 1,
            "state.right_joints": 6,
            "state.right_gripper": 1,
        },
    ),
    "robotwin_eef": (
        {
            "action.left_eef_position": 3,
            "action.left_eef_orientation_quat": 4,
            "action.left_gripper": 1,
            "action.right_eef_position": 3,
            "action.right_eef_orientation_quat": 4,
            "action.right_gripper": 1,
        },
        {
            "state.left_eef_position": 3,
            "state.left_eef_orientation_quat": 4,
            "state.left_gripper": 1,
            "state.right_eef_position": 3,
            "state.right_eef_orientation_quat": 4,
            "state.right_gripper": 1,
        },
    ),
    "libero_franka": (
        {
            "action.eef_position": 3,
            "action.eef_orientation": 3,
            "action.gripper": 1,
        },
        {
            "state.eef_position": 3,
            "state.eef_orientation": 3,
            "state.gripper": 1,
        },
    ),
}


def _lawam_key_dims(
    data_config: Any,
    robot_type: str,
    combined_stats: Dict[str, Any],
    modality_keys: Sequence[str],
    modality: str,
) -> Dict[str, int]:
    """Per-key dims for a lawam DataConfig.

    Lookup priority: explicit ``<modality>_key_dims`` classvar on the DataConfig,
    then the robot_type table above, then the generic uniform heuristic.
    """
    attr = f"{modality}_key_dims"
    if hasattr(data_config, attr):
        return dict(getattr(data_config, attr))
    if robot_type in _LAWAM_KEY_DIMS:
        action_dims, state_dims = _LAWAM_KEY_DIMS[robot_type]
        table = action_dims if modality == "action" else state_dims
        # Only use the table if it covers every requested key.
        if all(k in table for k in modality_keys):
            return {k: table[k] for k in modality_keys}
    return _infer_key_dims(data_config, combined_stats, modality_keys, modality)


# gr00t DatasetMetadata.embodiment_tag is a strict pydantic enum without the
# lawam-specific values (e.g. 'agilex'). It is *metadata only* — never used in
# the normalization math — so map lawam tags onto the closest gr00t enum value.
_LAWAM_TO_GROOT_EMBODIMENT = {
    "franka": GRootEmbodimentTag.FRANKA,
    "franka_fr3_dual": GRootEmbodimentTag.FRANKA,
    "agilex": GRootEmbodimentTag.ALOHA,
    "ur": GRootEmbodimentTag.UR5,
    "oxe_bridge": GRootEmbodimentTag.OXE_BRIDGE,
    "oxe_rt1": GRootEmbodimentTag.OXE_RT1,
    "oxe_droid": GRootEmbodimentTag.OXE_DROID,
    "agibot_genie1": GRootEmbodimentTag.AGIBOT_GENIE1,
    "gr1": GRootEmbodimentTag.GR1,
    "new_embodiment": GRootEmbodimentTag.NEW_EMBODIMENT,
}


def _groot_embodiment_tag(robot_type: str) -> GRootEmbodimentTag:
    lawam_tag = ROBOT_TYPE_TO_EMBODIMENT_TAG.get(robot_type, "new_embodiment")
    lawam_tag = lawam_tag.value if hasattr(lawam_tag, "value") else lawam_tag
    return _LAWAM_TO_GROOT_EMBODIMENT.get(lawam_tag, GRootEmbodimentTag.NEW_EMBODIMENT)


def _build_lawam_dataset_metadata(
    stats_for_key: Dict[str, Any],
    data_config: Any,
    robot_type: str,
    action_key_dims: Dict[str, int],
    state_key_dims: Dict[str, int],
    image_hw: Optional[Sequence[int]] = None,
) -> DatasetMetadata:
    """Build a full DatasetMetadata (state/action + video) for a lawam DataConfig.

    Starts from the generic gr00t builder (state/action stats + per-key shape
    metadata) and injects per-view ``VideoMetadata`` for the DataConfig's
    ``video_keys``, which the lawam video transforms' ``set_metadata`` requires.
    """
    action_keys = list(data_config.action_keys)
    state_keys = list(getattr(data_config, "state_keys", []))
    base = _build_dataset_metadata(
        stats_for_key=stats_for_key,
        embodiment_tag=_groot_embodiment_tag(robot_type),
        action_keys=action_keys,
        state_keys=state_keys,
        action_key_dims=action_key_dims,
        state_key_dims=state_key_dims,
    )

    video_keys = list(getattr(data_config, "video_keys", []))
    if not video_keys:
        return base

    h, w = (int(image_hw[0]), int(image_hw[1])) if image_hw else (256, 256)
    video_meta = {
        full_key.split(".", 1)[1]: VideoMetadata(resolution=(w, h), channels=3, fps=30) for full_key in video_keys
    }
    modalities = base.modalities.model_dump()
    modalities["video"] = video_meta
    return DatasetMetadata.model_validate(
        {
            "statistics": base.statistics,
            "modalities": modalities,
            "embodiment_tag": base.embodiment_tag,
        }
    )


class LaWAMNormProcessor:
    """Server-side normalization helper for LaWAM checkpoints.

    Builds the training-time ``ComposedModalityTransform`` for the lawam
    ``DataConfig`` resolved from the checkpoint config, binds the saved
    ``dataset_statistics.json`` (+ injected video metadata), and exposes
    :meth:`unapply_actions` to convert a normalized latent future-action chunk
    ``(T, D)`` back to env space.

    Args:
        ckpt_path: Path to the ``*.pt`` checkpoint (the loader looks for
            ``config.yaml`` and ``dataset_statistics.json`` two dirs up).
        unnorm_key: Which top-level key in ``dataset_statistics.json`` to use.
            ``None`` → auto-pick the only key.
        image_hw: ``(H, W)`` training image resolution, used for the injected
            video metadata. Falls back to 256x256.
    """

    def __init__(
        self,
        ckpt_path: str,
        unnorm_key: Optional[str] = None,
        image_hw: Optional[Sequence[int]] = None,
    ) -> None:
        self._ckpt_path = str(ckpt_path)
        cfg, norm_stats = read_mode_config(self._ckpt_path)
        self._model_cfg = cfg
        self._norm_stats = norm_stats

        if unnorm_key is None:
            if len(norm_stats) == 1:
                unnorm_key = next(iter(norm_stats.keys()))
        elif unnorm_key not in norm_stats:
            raise KeyError(f"unnorm_key={unnorm_key!r} not in {list(norm_stats.keys())}")
        self._unnorm_key = unnorm_key

        # 1) Resolve the lawam DataConfig used at training.
        robot_type = _resolve_lawam_robot_type(cfg, unnorm_key=unnorm_key)
        if robot_type not in LAWAM_ROBOT_TYPE_CONFIG_MAP:
            raise KeyError(
                f"robot_type={robot_type!r} not in the lawam ROBOT_TYPE_CONFIG_MAP "
                f"(available: {sorted(LAWAM_ROBOT_TYPE_CONFIG_MAP.keys())})."
            )
        self._robot_type = robot_type
        self._data_config = LAWAM_ROBOT_TYPE_CONFIG_MAP[robot_type]
        self._action_keys: List[str] = list(self._data_config.action_keys)
        self._state_keys: List[str] = list(getattr(self._data_config, "state_keys", []))

        # 2) Build the training-time transform pipeline.
        transform = self._data_config.transform(image_hw=tuple(image_hw) if image_hw else None)
        if not isinstance(transform, ComposedModalityTransform):
            transform = ComposedModalityTransform(transforms=[transform])
        self._transform = transform

        # 3) Finalize unnorm_key.
        if self._unnorm_key is None:
            raise ValueError(
                f"Multiple unnorm_keys in dataset_statistics.json: "
                f"{list(norm_stats.keys())}. Pass unnorm_key explicitly."
            )
        unnorm_key = self._unnorm_key
        stats_for_unnorm = norm_stats[unnorm_key]

        # 4) Per-key dims (handles non-uniform ALOHA 6+1+6+1 layout).
        self._action_key_dims: Dict[str, int] = _lawam_key_dims(
            self._data_config, robot_type, stats_for_unnorm, self._action_keys, "action"
        )
        self._state_key_dims: Dict[str, int] = _lawam_key_dims(
            self._data_config, robot_type, stats_for_unnorm, self._state_keys, "state"
        )

        # 5) Build & bind metadata (state/action + injected video).
        ds_meta = _build_lawam_dataset_metadata(
            stats_for_key=stats_for_unnorm,
            data_config=self._data_config,
            robot_type=robot_type,
            action_key_dims=self._action_key_dims,
            state_key_dims=self._state_key_dims,
            image_hw=image_hw,
        )
        self._transform.set_metadata(ds_meta)
        self._transform.eval()

        # Sanity: the split must reconstruct the combined action_dim.
        total_action = sum(self._action_key_dims[k] for k in self._action_keys)
        combined_len = len(stats_for_unnorm.get("action", {}).get("min", []))
        if combined_len and total_action != combined_len:
            logger.warning(
                "LaWAMNormProcessor: sum(action_key_dims)=%d != combined action_dim=%d "
                "for robot_type=%s. Check the key-dims table for this embodiment.",
                total_action,
                combined_len,
                robot_type,
            )

        logger.info(
            "LaWAMNormProcessor ready: robot_type=%s, unnorm_key=%s, "
            "action_keys=%s (dims=%s), state_keys=%s, embodiment_id=%s",
            robot_type,
            unnorm_key,
            self._action_keys,
            [self._action_key_dims[k] for k in self._action_keys],
            self._state_keys,
            self.embodiment_id,
        )

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------
    @property
    def robot_type(self) -> str:
        return self._robot_type

    @property
    def action_keys(self) -> List[str]:
        return list(self._action_keys)

    @property
    def state_keys(self) -> List[str]:
        return list(self._state_keys)

    @property
    def action_key_dims(self) -> Dict[str, int]:
        return dict(self._action_key_dims)

    @property
    def state_key_dims(self) -> Dict[str, int]:
        return dict(self._state_key_dims)

    @property
    def real_action_dim(self) -> int:
        return sum(self._action_key_dims[k] for k in self._action_keys)

    @property
    def real_state_dim(self) -> int:
        return sum(self._state_key_dims[k] for k in self._state_keys)

    @property
    def unnorm_key(self) -> str:
        return self._unnorm_key

    @property
    def available_unnorm_keys(self) -> List[str]:
        return list(self._norm_stats.keys())

    @property
    def embodiment_id(self) -> int:
        """Int projector index for this embodiment (what the client sends)."""
        tag = ROBOT_TYPE_TO_EMBODIMENT_TAG.get(self._robot_type)
        if tag is None:
            logger.warning(
                "robot_type=%r not in ROBOT_TYPE_TO_EMBODIMENT_TAG; using NEW_EMBODIMENT idx=31.",
                self._robot_type,
            )
            return 31
        return EMBODIMENT_TAG_MAPPING.get(tag.value, 31)

    @property
    def transform(self) -> ComposedModalityTransform:
        return self._transform

    # ------------------------------------------------------------------
    # Inverse path (model output → env action)
    # ------------------------------------------------------------------
    def unapply_actions(self, normalized_actions: np.ndarray) -> np.ndarray:
        """Invert action normalization using the training-time lawam pipeline.

        Args:
            normalized_actions: shape ``(T, D)`` where
                ``D == sum(action_key_dims.values())``.

        Returns:
            ``(T, D)`` un-normalized actions in env coordinates.
        """
        normalized_actions = np.asarray(normalized_actions)
        if normalized_actions.ndim != 2:
            raise ValueError(f"Expected (T, D); got shape {normalized_actions.shape}")
        # The lawam pipeline's terminal ConcatTransform.unapply pops a FLAT
        # "action" tensor and splits it into per-key channels itself.
        data: Dict[str, torch.Tensor] = {"action": torch.as_tensor(normalized_actions, dtype=torch.float32)}
        out = self._transform.unapply(data)

        parts: List[np.ndarray] = []
        for full_key in self._action_keys:
            v = out[full_key]
            if isinstance(v, torch.Tensor):
                v = v.detach().cpu().numpy()
            parts.append(np.asarray(v))
        return np.concatenate(parts, axis=-1)
