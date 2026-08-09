# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
#
# Parallel LaWAM latent-world trainer.
#
# This is an ADDITIVE port of LaWAM's trainer into upstream starVLA. It is a
# sibling of `train_starvla.py` (which is left 100% untouched) and only activates
# when `cfg.framework.name == "LaWAM"`. It subclasses the upstream `VLATrainer`
# and overrides the divergent methods (init, prepare, checkpoint init, train
# step, eval, finalize). All LaWAM-only helpers that upstream shadow-lacks
# (`build_param_lr_groups` dict form, `build_per_group_scheduler`,
# `load_finetune_init_weights`, `validate_full_checkpoint_state_dict`,
# `log_full_checkpoint_summary`, `LATENT_WORLD_*` constants, ...) are embedded
# here self-contained so upstream `trainer_tools.py` / `base_framework.py` stay
# byte-for-byte unchanged.
#
# Entry: python -m starVLA.training.train_starvla_lawam --config_yaml=...

# Standard Library
import argparse
import json
import math
import os
import time
from functools import partial
from numbers import Number
from pathlib import Path
from typing import Optional, Tuple

# Third-Party Libraries
import torch
import torch.distributed as dist
import wandb
import yaml
from accelerate import Accelerator
from accelerate.state import PartialState
from accelerate.logging import get_logger
from accelerate.utils import DataLoaderConfiguration, DistributedDataParallelKwargs, set_seed
from omegaconf import OmegaConf
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_scheduler

# Local Modules
from starVLA.dataloader import build_dataloaders
from starVLA.model.framework.base_framework import build_framework
from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.training.train_starvla import VLATrainer
from starVLA.training.trainer_utils.config_tracker import AccessTrackedConfig, wrap_config
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, normalize_dotlist_args

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# LaWAM latent-world constants (embedded self-contained; upstream shadows none)
# ─────────────────────────────────────────────────────────────────────────────
LATENT_WORLD_FRAMEWORK_NAMES = {"lawam"}
LATENT_WORLD_REQUIRED_PREFIXES = (
    "policy_backend.vlm.",
    "policy_backend.lam.",
    "policy_backend.vlm_to_lam.",
    "policy_backend.flow.",
    "policy_backend.act_query",
    "policy_backend.flow_action_query",
)

LEGACY_METRIC_KEY_ALIASES = {
    "train_total_loss": "train_loss_total",
    "train_flow_loss": "train_loss_flow",
    "train_perceptual_loss": "train_loss_perceptual",
    "train_distill_loss": "train_loss_distill",
    "train_mse_loss": "train_loss_mse",
    "train_lpips_loss": "train_loss_lpips",
    "val_total_loss": "val_loss_total",
    "val_flow_loss": "val_loss_flow",
    "val_perceptual_loss": "val_loss_perceptual",
    "val_distill_loss": "val_loss_distill",
    "val_mse_loss": "val_loss_mse",
    "val_lpips_loss": "val_loss_lpips",
}

TRAIN_COMPONENT_METRIC_ALIASES = {
    "train_loss_total": ("total_loss", "loss_total"),
    "train_loss_flow": ("loss_flow", "flow_loss"),
    "train_loss_perceptual": ("loss_perceptual", "perceptual_loss"),
    "train_loss_distill": ("loss_distill", "distill_loss"),
    "train_loss_mse": ("loss_mse", "mse_loss"),
    "train_loss_lpips": ("loss_lpips", "lpips_loss"),
}


def _accumulate_eval_scalar(metric_numerator: torch.Tensor, metric_denominator: torch.Tensor, value) -> None:
    """Accumulate an optional scalar metric as float64 sum/count."""
    if not torch.is_tensor(value):
        return
    scalar = value.detach()
    if scalar.numel() != 1:
        scalar = scalar.mean()
    metric_numerator += scalar.to(dtype=torch.float64)
    metric_denominator += 1


def _coerce_config_bool(value, *, default: bool, field_name: str) -> bool:
    """Parse config booleans explicitly to avoid `bool("false") == True` surprises."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off"}:
            return False
    raise ValueError(f"Invalid boolean value for `{field_name}`: {value!r}")


def build_accelerator(cfg) -> Accelerator:
    """Build accelerator in DDP mode (LaWAM: no DeepSpeed plugin)."""
    # Upstream `train_starvla.py` creates a module-level DeepSpeed accelerator on
    # import, which pollutes accelerate's global `PartialState` singleton (its
    # `distributed_type` ends up DEEPSPEED). Reset the base state so LaWAM's trainer
    # runs under DDP (matching the LaWAM reference repo) rather than inheriting the
    # DeepSpeed state from the upstream import.
    PartialState._reset_state()
    trainer_cfg = getattr(cfg, "trainer", None)
    gradient_accumulation_steps = int(getattr(trainer_cfg, "gradient_accumulation_steps", 1))
    ddp_find_unused_parameters = bool(getattr(trainer_cfg, "ddp_find_unused_parameters", True))
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=ddp_find_unused_parameters)
    dataloader_config = DataLoaderConfiguration(non_blocking=True)

    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        kwargs_handlers=[ddp_kwargs],
        dataloader_config=dataloader_config,
    )
    accelerator.print(accelerator.state)
    return accelerator


def setup_directories(cfg) -> Path:
    """Create output directory and save config (LaWAM run-id + timestamp layout)."""
    base_run_id = str(cfg.run_id)
    run_timestamp = os.environ.get("LAWAM_RUN_TIMESTAMP")
    if dist.is_initialized():
        timestamp_list = [run_timestamp if dist.get_rank() == 0 else None]
        if dist.get_rank() == 0 and not timestamp_list[0]:
            timestamp_list[0] = time.strftime("%m%d_%H%M%S")
        dist.broadcast_object_list(timestamp_list, src=0)
        timestamp = timestamp_list[0]
    else:
        timestamp = run_timestamp or time.strftime("%m%d_%H%M%S")
    run_folder_name = f"{timestamp}+{base_run_id}"

    cfg.output_dir = os.path.join(cfg.run_root_dir, run_folder_name)
    cfg.log_dir = os.path.join(cfg.output_dir, "logs")
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)
        os.makedirs(output_dir / "logs", exist_ok=True)

        serialized_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        OmegaConf.save(serialized_cfg, output_dir / "config.yaml")
        with open(output_dir / "config.yaml", "r", encoding="utf-8") as f_yaml, open(
            output_dir / "config.json", "w", encoding="utf-8"
        ) as f_json:
            yaml_cfg = yaml.safe_load(f_yaml)
            json.dump(yaml_cfg, f_json, indent=2)

    return output_dir


def prepare_data(cfg, accelerator) -> tuple[DataLoader, Optional[DataLoader]]:
    """Prepare (train, val) dataloaders via the latent-world collator routing."""
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    vla_train_dataloader, vla_val_dataloader = build_dataloaders(cfg=cfg)

    if accelerator.dataloader_config is not None:
        accelerator.dataloader_config.dispatch_batches = False

    return vla_train_dataloader, vla_val_dataloader


# ─────────────────────────────────────────────────────────────────────────────
# LaWAM LR-group / scheduler helpers (embedded; upstream has only the simple form)
# ─────────────────────────────────────────────────────────────────────────────
def _linear_warmup_then_linear_decay_lambda(current_step, *, num_warmup_steps, num_training_steps):
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    return max(0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps)))


def _cosine_with_min_lr_lambda(current_step, *, num_warmup_steps, num_training_steps, num_cycles, min_lr_rate):
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    factor = 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))
    factor = factor * (1 - min_lr_rate) + min_lr_rate
    return max(0, factor)


def _cosine_warmup_lambda(current_step, *, num_warmup_steps, num_training_steps, num_cycles):
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))


def _constant_with_warmup_lambda(current_step, *, num_warmup_steps):
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    return 1.0


def build_param_lr_groups(model, cfg):
    """Build optimizer param groups supporting named multi-module groups + per-group warmup."""
    lr_cfg = cfg.trainer.learning_rate
    base_lr = lr_cfg.get("base", 1e-4)

    used_params = set()
    param_groups = []

    for group_name, group_spec in lr_cfg.items():
        if group_name == "base":
            continue

        group_warmup = None

        # Backward-compatible form: module_path: lr
        if isinstance(group_spec, Number):
            group_lr = float(group_spec)
            module_paths = [str(group_name)]
        else:
            # New form: group_name: {lr: <float>, modules: [path, ...], num_warmup_steps: <int> (optional)}
            if not hasattr(group_spec, "get"):
                logger.warning(f"learning_rate group `{group_name}` has invalid spec `{group_spec}`; skip custom lr group")
                continue
            group_lr = group_spec.get("lr", None)
            raw_modules = group_spec.get("modules", None)
            if group_lr is None or raw_modules is None:
                logger.warning(
                    f"learning_rate group `{group_name}` requires both `lr` and `modules`; skip custom lr group"
                )
                continue
            try:
                group_lr = float(group_lr)
            except (TypeError, ValueError):
                logger.warning(f"learning_rate group `{group_name}` has non-numeric lr `{group_lr}`; skip custom lr group")
                continue
            raw_warmup = group_spec.get("num_warmup_steps", None)
            if raw_warmup is not None:
                try:
                    group_warmup = int(raw_warmup)
                except (TypeError, ValueError):
                    logger.warning(
                        f"learning_rate group `{group_name}` has non-integer num_warmup_steps `{raw_warmup}`; ignore"
                    )
            if isinstance(raw_modules, str):
                module_paths = [raw_modules]
            else:
                try:
                    module_paths = [str(path) for path in raw_modules]
                except TypeError:
                    logger.warning(
                        f"learning_rate group `{group_name}` has non-iterable modules `{raw_modules}`; skip custom lr group"
                    )
                    continue

        if len(module_paths) == 0:
            logger.warning(f"learning_rate group `{group_name}` has empty modules; skip custom lr group")
            continue

        params = []
        for module_path in module_paths:
            module = model
            try:
                for attr in str(module_path).split("."):
                    module = getattr(module, attr)
                for p in module.parameters():
                    pid = id(p)
                    if not p.requires_grad or pid in used_params:
                        continue
                    params.append(p)
                    used_params.add(pid)
            except AttributeError:
                logger.warning(f"module path `{module_path}` not found in model; skip this module in group `{group_name}`")

        if params:
            group_dict = {"params": params, "lr": group_lr, "name": str(group_name)}
            if group_warmup is not None:
                group_dict["num_warmup_steps"] = group_warmup
            param_groups.append(group_dict)

    # assign base learning rate to remaining trainable parameters
    other_params = []
    for p in model.parameters():
        pid = id(p)
        if not p.requires_grad or pid in used_params:
            continue
        other_params.append(p)
        used_params.add(pid)
    if other_params:
        param_groups.append({"params": other_params, "lr": base_lr, "name": "base"})

    if not param_groups:
        raise ValueError("No trainable parameters found when building optimizer parameter groups.")

    return param_groups


def build_per_group_scheduler(optimizer, cfg):
    """Build a LambdaLR scheduler that supports per-group num_warmup_steps."""
    base_warmup = int(cfg.trainer.num_warmup_steps)
    num_training_steps = int(cfg.trainer.max_train_steps)
    scheduler_type = str(cfg.trainer.lr_scheduler_type).lower().replace("-", "_")
    raw_kwargs = getattr(cfg.trainer, "scheduler_specific_kwargs", None) or {}
    scheduler_kwargs = dict(raw_kwargs) if not isinstance(raw_kwargs, dict) else raw_kwargs

    lr_lambdas = []
    for group in optimizer.param_groups:
        warmup = group.get("num_warmup_steps", base_warmup)
        group_name = group.get("name", "?")

        if scheduler_type in ("cosine_with_min_lr",):
            min_lr = scheduler_kwargs.get("min_lr", None)
            min_lr_rate = scheduler_kwargs.get("min_lr_rate", None)
            if min_lr is not None and min_lr_rate is None:
                min_lr_rate = float(min_lr) / float(optimizer.defaults["lr"])
            elif min_lr_rate is None:
                min_lr_rate = 0.0
            num_cycles = float(scheduler_kwargs.get("num_cycles", 0.5))
            lr_lambdas.append(partial(
                _cosine_with_min_lr_lambda,
                num_warmup_steps=warmup,
                num_training_steps=num_training_steps,
                num_cycles=num_cycles,
                min_lr_rate=min_lr_rate,
            ))
        elif scheduler_type in ("cosine", "cosine_with_warmup"):
            num_cycles = float(scheduler_kwargs.get("num_cycles", 0.5))
            lr_lambdas.append(partial(
                _cosine_warmup_lambda,
                num_warmup_steps=warmup,
                num_training_steps=num_training_steps,
                num_cycles=num_cycles,
            ))
        elif scheduler_type in ("linear",):
            lr_lambdas.append(partial(
                _linear_warmup_then_linear_decay_lambda,
                num_warmup_steps=warmup,
                num_training_steps=num_training_steps,
            ))
        elif scheduler_type in ("constant_with_warmup",):
            lr_lambdas.append(partial(_constant_with_warmup_lambda, num_warmup_steps=warmup))
        else:
            raise ValueError(
                f"Per-group warmup is not supported for scheduler type `{scheduler_type}`. "
                f"Supported types: cosine_with_min_lr, cosine, linear, constant_with_warmup."
            )

        logger.info("Scheduler group `%s`: lr=%.2e, warmup_steps=%d (base=%d)", group_name, group["lr"], warmup, base_warmup)

    return LambdaLR(optimizer, lr_lambdas)


def apply_training_freeze_policy(model, cfg):
    """Apply the latent-world framework's `apply_training_freeze_policy`, if present."""
    trainer_cfg = getattr(cfg, "trainer", None)
    freeze_cfg = getattr(trainer_cfg, "freeze", None) if trainer_cfg is not None else None

    freeze_fn = getattr(model, "apply_training_freeze_policy", None)
    if callable(freeze_fn):
        freeze_fn(freeze_cfg)
    return model


def setup_optimizer_and_scheduler(model, cfg) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """Set optimizer and scheduler (LaWAM: optional per-group warmup)."""
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
    )

    base_warmup = int(cfg.trainer.num_warmup_steps)
    if dist.is_initialized() and dist.get_rank() == 0:
        for i, group in enumerate(optimizer.param_groups):
            warmup = group.get("num_warmup_steps", base_warmup)
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, warmup_steps={warmup}, num_params={len(group['params'])}")

    has_per_group_warmup = any("num_warmup_steps" in g for g in optimizer.param_groups)
    if has_per_group_warmup:
        lr_scheduler = build_per_group_scheduler(optimizer=optimizer, cfg=cfg)
    else:
        lr_scheduler = get_scheduler(
            name=cfg.trainer.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=cfg.trainer.num_warmup_steps,
            num_training_steps=cfg.trainer.max_train_steps,
            scheduler_specific_kwargs=cfg.trainer.scheduler_specific_kwargs,
        )

    return optimizer, lr_scheduler


# ─────────────────────────────────────────────────────────────────────────────
# LaWAM checkpoint-init validation helpers (embedded; upstream base_framework shadows none)
# ─────────────────────────────────────────────────────────────────────────────
def validate_full_checkpoint_state_dict(
    *,
    checkpoint_keys: set[str],
    framework_name: str,
    checkpoint_path: str | Path,
) -> dict[str, int]:
    """Validate a latent-world init checkpoint (full LaWAM or VLM-only)."""
    framework_name = str(framework_name).lower()
    if framework_name not in LATENT_WORLD_FRAMEWORK_NAMES:
        return {}

    prefix_counts = {
        prefix: sum(1 for key in checkpoint_keys if key == prefix or key.startswith(prefix))
        for prefix in LATENT_WORLD_REQUIRED_PREFIXES
    }
    missing_prefixes = [prefix for prefix, count in prefix_counts.items() if count == 0]
    is_vlm_only_checkpoint = (
        prefix_counts["policy_backend.vlm."] > 0
        and all(prefix_counts[prefix] == 0 for prefix in LATENT_WORLD_REQUIRED_PREFIXES if prefix != "policy_backend.vlm.")
    )
    if missing_prefixes and not is_vlm_only_checkpoint:
        raise RuntimeError(
            "[LatentWorldPolicy] invalid init checkpoint: "
            f"missing required key prefixes {missing_prefixes} in `{checkpoint_path}`."
        )
    return prefix_counts


def log_full_checkpoint_summary(
    *,
    framework_name: str,
    checkpoint_path: str | Path,
    checkpoint_keys: set[str],
    prefix_counts: dict[str, int],
) -> None:
    framework_name = str(framework_name).lower()
    if framework_name not in LATENT_WORLD_FRAMEWORK_NAMES:
        return

    is_full_checkpoint = all(prefix_counts[prefix] > 0 for prefix in LATENT_WORLD_REQUIRED_PREFIXES)
    checkpoint_kind = "Full checkpoint" if is_full_checkpoint else "VLM-only checkpoint"
    logger.info(
        "[LatentWorldPolicy] %s loaded | path=%s | total_keys=%d | %s=%d | %s=%d | %s=%d | %s=%d | %s=%d | %s=%d",
        checkpoint_kind,
        str(checkpoint_path),
        len(checkpoint_keys),
        "policy_backend.vlm.",
        prefix_counts["policy_backend.vlm."],
        "policy_backend.lam.",
        prefix_counts["policy_backend.lam."],
        "policy_backend.vlm_to_lam.",
        prefix_counts["policy_backend.vlm_to_lam."],
        "policy_backend.flow.",
        prefix_counts["policy_backend.flow."],
        "policy_backend.act_query",
        prefix_counts["policy_backend.act_query"],
        "policy_backend.flow_action_query",
        prefix_counts["policy_backend.flow_action_query"],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Parallel LaWAM trainer (subclasses upstream VLATrainer; overrides divergence)
# ─────────────────────────────────────────────────────────────────────────────
class LaWAMVLATrainer(VLATrainer):
    def __init__(
        self,
        cfg,
        model,
        vla_train_dataloader,
        optimizer,
        lr_scheduler,
        accelerator,
        vla_val_dataloader=None,
    ):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.vla_val_dataloader = vla_val_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator

        # training status tracking
        self.completed_steps = 0
        self.total_batch_size = self._calculate_total_batch_size()
        trackers = list(getattr(self.config, "trackers", [])) if hasattr(self.config, "trackers") else []
        self.use_wandb = "wandb" in trackers if trackers else True

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        # Strict finetune initialization from a full model checkpoint, if configured.
        self._init_checkpointing()

        # print model trainable parameters:
        self.print_trainable_parameters(self.model)

        # initialize distributed training components
        if self.vla_val_dataloader is None:
            self.model, self.optimizer, self.vla_train_dataloader = self.setup_distributed_training(
                self.accelerator,  # must be the first param
                self.model,
                self.optimizer,
                self.vla_train_dataloader,
            )
        else:
            self.model, self.optimizer, self.vla_train_dataloader, self.vla_val_dataloader = (
                self.setup_distributed_training(
                    self.accelerator,  # must be the first param
                    self.model,
                    self.optimizer,
                    self.vla_train_dataloader,
                    self.vla_val_dataloader,
                )
            )

        self._init_wandb()

    def _init_wandb(self):
        """Initialize Weights & Biases (offline, best-effort)."""
        if not self.use_wandb:
            return
        if self.accelerator.is_main_process:
            try:
                os.environ["WANDB_MODE"] = "offline"
                wandb.init(
                    name=Path(self.config.output_dir).name,
                    dir=os.path.join(self.config.output_dir, "wandb"),
                    project=self.config.wandb_project,
                    entity=self.config.wandb_entity,
                    group="vla-train",
                    mode="offline",
                )
            except Exception as e:
                self.use_wandb = False
                logger.warning(f"W&B init failed, disable wandb logging for this run: {e}")

    def _init_checkpointing(self):
        """Initialize checkpoint dir and optionally strict-load finetune init weights."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        load_pretrained_policy_flow = _coerce_config_bool(
            getattr(self.config.trainer, "load_pretrained_policy_flow", True),
            default=True,
            field_name="trainer.load_pretrained_policy_flow",
        )

        if pretrained_checkpoint:
            self.model = self.load_finetune_init_weights(
                self.model,
                checkpoint_path=pretrained_checkpoint,
                load_pretrained_policy_flow=load_pretrained_policy_flow,
            )
            self.completed_steps = 0
            logger.info(
                "Initialized model weights for finetune from `%s`; load_pretrained_policy_flow=%s; training starts from step 0.",
                pretrained_checkpoint,
                load_pretrained_policy_flow,
            )
        else:
            logger.info("No pretrained checkpoint provided. Starting training from scratch.")
            self.completed_steps = 0

    def load_finetune_init_weights(self, model, checkpoint_path: str, load_pretrained_policy_flow: bool = True):
        """Initialize a model from a finetune checkpoint with relaxed key/shape matching."""

        def _info(msg, *args):
            try:
                logger.info(msg, *args)
            except RuntimeError:
                formatted = msg % args if args else msg
                print(formatted)

        def _warn(msg, *args):
            try:
                logger.warning(msg, *args)
            except RuntimeError:
                formatted = msg % args if args else msg
                print(f"⚠️ {formatted}")

        if not checkpoint_path:
            raise ValueError("`checkpoint_path` must be a non-empty path for finetune initialization.")

        if (not dist.is_initialized()) or dist.get_rank() == 0:
            print(f"📦 relaxed finetune init checkpoint: {checkpoint_path}")

        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
        except Exception as e:
            raise RuntimeError(f"❌ loading checkpoint failed: {e}") from e

        if not isinstance(checkpoint, dict):
            raise RuntimeError(
                f"❌ expected checkpoint state_dict to be a dict, got `{type(checkpoint).__name__}` from `{checkpoint_path}`"
            )

        checkpoint_keys = set(checkpoint.keys())
        model_state_dict = model.state_dict()
        framework_cfg = getattr(getattr(model, "config", None), "framework", None)
        framework_name = str(getattr(framework_cfg, "name", "")).lower()

        prefix_counts = validate_full_checkpoint_state_dict(
            checkpoint_keys=checkpoint_keys,
            framework_name=framework_name,
            checkpoint_path=checkpoint_path,
        )

        filtered_checkpoint = {}
        unexpected_keys = []
        incompatible_shapes = []
        skipped_policy_flow_keys = []
        for key, value in checkpoint.items():
            if (not load_pretrained_policy_flow) and (
                key == "policy_backend.flow" or key.startswith("policy_backend.flow.")
            ):
                skipped_policy_flow_keys.append(key)
                continue

            if key not in model_state_dict:
                unexpected_keys.append(key)
                continue

            model_value = model_state_dict[key]
            if hasattr(value, "shape") and hasattr(model_value, "shape"):
                if tuple(value.shape) != tuple(model_value.shape):
                    incompatible_shapes.append((key, tuple(value.shape), tuple(model_value.shape)))
                    continue

            filtered_checkpoint[key] = value

        try:
            incompatible_keys = {key for key, _, _ in incompatible_shapes}
            load_result = model.load_state_dict(filtered_checkpoint, strict=False)
        except RuntimeError as e:
            raise RuntimeError(f"❌ relaxed finetune init failed: {e}") from e

        missing_keys = sorted(load_result.missing_keys)
        intentionally_skipped_keys = []
        if skipped_policy_flow_keys:
            skipped_policy_flow_key_set = set(skipped_policy_flow_keys)
            intentionally_skipped_keys = sorted(skipped_policy_flow_key_set.intersection(missing_keys))
            missing_keys = sorted(set(missing_keys) - skipped_policy_flow_key_set)
            _info(
                "Relaxed finetune init skipped `policy_backend.flow` weights for `%s`: count=%d sample=%s",
                checkpoint_path,
                len(skipped_policy_flow_keys),
                skipped_policy_flow_keys[:10],
            )
        if unexpected_keys:
            _warn(
                "Relaxed finetune init ignored unexpected checkpoint keys for `%s`: count=%d sample=%s",
                checkpoint_path,
                len(unexpected_keys),
                sorted(unexpected_keys)[:10],
            )
        if incompatible_shapes:
            sample = [
                f"{key}: ckpt{ckpt_shape} != model{model_shape}"
                for key, ckpt_shape, model_shape in incompatible_shapes[:10]
            ]
            _warn(
                "Relaxed finetune init ignored shape-mismatched checkpoint keys for `%s`: count=%d sample=%s",
                checkpoint_path,
                len(incompatible_shapes),
                sample,
            )
        if intentionally_skipped_keys:
            _info(
                "Relaxed finetune init kept `policy_backend.flow` at existing initialization for `%s`: count=%d sample=%s",
                checkpoint_path,
                len(intentionally_skipped_keys),
                intentionally_skipped_keys[:10],
            )
        if missing_keys:
            random_init_only = sorted(set(missing_keys) - incompatible_keys)
            _warn(
                "Relaxed finetune init left model keys at existing initialization for `%s`: count=%d sample=%s",
                checkpoint_path,
                len(missing_keys),
                missing_keys[:10],
            )
            if random_init_only:
                _warn(
                    "Relaxed finetune init random-init-only keys for `%s`: count=%d sample=%s",
                    checkpoint_path,
                    len(random_init_only),
                    random_init_only[:10],
                )
        if load_result.unexpected_keys:
            _warn(
                "Relaxed finetune init reported unexpected load_state_dict keys for `%s`: count=%d sample=%s",
                checkpoint_path,
                len(load_result.unexpected_keys),
                load_result.unexpected_keys[:10],
            )

        log_full_checkpoint_summary(
            framework_name=framework_name,
            checkpoint_path=checkpoint_path,
            checkpoint_keys=checkpoint_keys,
            prefix_counts=prefix_counts,
        )
        if (not dist.is_initialized()) or dist.get_rank() == 0:
            print("✅ relaxed full-model checkpoint loaded")
        return model

    def _save_checkpoint(self):
        """Save current training state."""
        if self.accelerator.is_main_process:
            checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")
            state_dict = self.accelerator.get_state_dict(self.model)
            torch.save(state_dict, checkpoint_path + "_pytorch_model.pt")

            summary_data = {"steps": self.completed_steps}
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")

            if isinstance(self.config, AccessTrackedConfig):
                logger.info("📊 Saving accessed configuration...")
                output_dir = Path(self.config.output_dir)
                self.config.save_accessed_config(
                    output_dir / "config.yaml",
                    use_original_values=False,
                )
                logger.info("✅ Configuration files saved")

        self.accelerator.wait_for_everyone()

    def _get_learning_rate_metrics(self):
        """Collect learning-rate metrics for all optimizer parameter groups."""
        lr_metrics = {}
        for idx, group in enumerate(self.optimizer.param_groups):
            group_name = str(group.get("name") or f"group_{idx}")
            lr_metrics[f"learning_rate/{group_name}"] = float(group["lr"])

        if self.optimizer.param_groups:
            lr_metrics["learning_rate"] = float(self.optimizer.param_groups[0]["lr"])

        return lr_metrics

    def _normalize_metric_aliases(self, metrics):
        """Collapse legacy metric spellings onto the canonical W&B keys."""
        normalized_metrics = dict(metrics)
        for alias_key, canonical_key in LEGACY_METRIC_KEY_ALIASES.items():
            if alias_key not in normalized_metrics:
                continue
            if canonical_key not in normalized_metrics:
                normalized_metrics[canonical_key] = normalized_metrics[alias_key]
            normalized_metrics.pop(alias_key, None)
        return normalized_metrics

    def _log_metrics(self, metrics):
        """Record training metrics."""
        if self.completed_steps % self.config.trainer.logging_frequency == 0:
            if (not dist.is_initialized()) or dist.get_rank() == 0:
                metrics = self._normalize_metric_aliases(metrics)
                metrics.update(self._get_learning_rate_metrics())

                metrics["epoch"] = round(self.completed_steps / len(self.vla_train_dataloader), 2)

                if self.use_wandb:
                    wandb.log(metrics, step=self.completed_steps)
                logger.info(f"Step {self.completed_steps}, Loss: {metrics})")

    def train(self):
        """Execute the training loop (eval gated by `trainer.eval_interval`)."""
        self._log_training_config()
        self._create_data_iterators()

        progress_bar = tqdm(
            range(self.config.trainer.max_train_steps),
            desc=str(getattr(self.config, "run_id", "train")),
            disable=not self.accelerator.is_local_main_process,
        )

        while self.completed_steps < self.config.trainer.max_train_steps:
            t_start_data_wait = time.perf_counter()
            batch_vla = self._get_next_batch()
            t_end_data_wait = time.perf_counter()

            t_start_compute = time.perf_counter()
            step_metrics = self._train_step(batch_vla)
            t_end_compute = time.perf_counter()

            step_advanced = False
            if self.accelerator.sync_gradients:
                progress_bar.update(1)
                self.completed_steps += 1
                step_advanced = True

            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                    {
                        "data_times": f"{t_end_data_wait - t_start_data_wait:.3f}",
                        "model_times": f"{t_end_compute - t_start_compute:.3f}",
                    }
                )

            if step_advanced:
                if self.completed_steps % self.config.trainer.eval_interval == 0:
                    step_metrics = self.eval_action_model(step_metrics)

                step_metrics["data_time"] = t_end_data_wait - t_start_data_wait
                step_metrics["model_time"] = t_end_compute - t_start_compute
                self._log_metrics(step_metrics)

                if self.completed_steps % self.config.trainer.save_interval == 0 and self.completed_steps > 0:
                    self._save_checkpoint()

            if self.completed_steps >= self.config.trainer.max_train_steps:
                break

        self._finalize_training()

    def eval_action_model(self, step_metrics: dict = None) -> float:
        """Evaluate the latent-world model over the validation dataloader."""
        if step_metrics is None:
            step_metrics = {}

        if self.vla_val_dataloader is None:
            if (not dist.is_initialized()) or dist.get_rank() == 0:
                logger.warning("Validation dataloader is None, skip eval_action_model for this step.")
            if dist.is_initialized():
                dist.barrier()
            return step_metrics

        eval_batches = int(getattr(self.config.trainer, "eval_batches", 50))
        if eval_batches <= 0:
            if (not dist.is_initialized()) or dist.get_rank() == 0:
                logger.warning(f"`trainer.eval_batches` must be > 0, got {eval_batches}; skip eval.")
            if dist.is_initialized():
                dist.barrier()
            return step_metrics

        eval_model = self.accelerator.unwrap_model(self.model)
        model_was_training = bool(getattr(eval_model, "training", True))
        eval_model.eval()

        if not hasattr(eval_model, "policy_runner"):
            if self.accelerator.is_main_process:
                logger.warning(
                    "eval_action_model requires `model.policy_runner.infer_step_with_aligned_targets_from_train_batch`; "
                    "skip eval for framework `%s`.",
                    str(getattr(getattr(self.config, "framework", None), "name", "")),
                )
            if model_was_training:
                eval_model.train()
            if dist.is_initialized():
                dist.barrier()
            return step_metrics

        metric_numerator = torch.zeros((), dtype=torch.float64, device=self.accelerator.device)
        metric_denominator = torch.zeros((), dtype=torch.float64, device=self.accelerator.device)
        val_loss_perceptual_numerator = torch.zeros((), dtype=torch.float64, device=self.accelerator.device)
        val_loss_perceptual_denominator = torch.zeros((), dtype=torch.float64, device=self.accelerator.device)
        val_loss_distill_numerator = torch.zeros((), dtype=torch.float64, device=self.accelerator.device)
        val_loss_distill_denominator = torch.zeros((), dtype=torch.float64, device=self.accelerator.device)
        val_iter = iter(self.vla_val_dataloader)
        policy_backend = getattr(eval_model, "policy_backend", None)
        if policy_backend is not None and hasattr(policy_backend, "set_flow_train_step"):
            policy_backend.set_flow_train_step(self.completed_steps)

        try:
            with torch.no_grad():
                for _ in range(eval_batches):
                    try:
                        batch = next(val_iter)
                    except StopIteration:
                        break

                    try:
                        eval_output_dict = eval_model.forward(batch)
                    except Exception as exc:
                        if self.accelerator.is_main_process:
                            logger.warning(f"LatentWorld eval skip forward loss metrics due to runtime error: {exc}")
                    else:
                        _accumulate_eval_scalar(
                            val_loss_perceptual_numerator,
                            val_loss_perceptual_denominator,
                            eval_output_dict.get("loss_perceptual"),
                        )
                        _accumulate_eval_scalar(
                            val_loss_distill_numerator,
                            val_loss_distill_denominator,
                            eval_output_dict.get("loss_distill"),
                        )

                    try:
                        pred_actions, gt_actions, action_mask = (
                            eval_model.policy_runner.infer_step_with_aligned_targets_from_train_batch(batch)
                        )
                    except Exception as exc:
                        if self.accelerator.is_main_process:
                            logger.warning(f"LatentWorld eval skip action MSE metrics due to runtime error: {exc}")
                        continue

                    if pred_actions.shape != gt_actions.shape or pred_actions.shape != action_mask.shape:
                        if self.accelerator.is_main_process:
                            logger.warning(
                                "LatentWorld eval skip batch due to shape mismatch: "
                                f"pred={tuple(pred_actions.shape)}, gt={tuple(gt_actions.shape)}, mask={tuple(action_mask.shape)}"
                            )
                        continue

                    valid_count = action_mask.sum()
                    if int(valid_count.item()) <= 0:
                        if self.accelerator.is_main_process:
                            logger.warning("LatentWorld eval skip batch: empty valid action mask.")
                        continue

                    sq_error_sum = ((pred_actions - gt_actions) ** 2).masked_select(action_mask).sum()
                    metric_numerator += sq_error_sum.to(dtype=torch.float64)
                    metric_denominator += valid_count.to(dtype=torch.float64)
        finally:
            if model_was_training:
                eval_model.train()

        if dist.is_initialized():
            dist.all_reduce(metric_numerator, op=dist.ReduceOp.SUM)
            dist.all_reduce(metric_denominator, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_loss_perceptual_numerator, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_loss_perceptual_denominator, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_loss_distill_numerator, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_loss_distill_denominator, op=dist.ReduceOp.SUM)

        if self.accelerator.is_main_process:
            if float(metric_denominator.item()) > 0:
                val_mse_score = float((metric_numerator / metric_denominator).item())
                step_metrics["val_mse_score"] = val_mse_score
            else:
                logger.warning("Validation eval produced no valid batches/elements; skip metric logging for this eval step.")

            if float(val_loss_perceptual_denominator.item()) > 0:
                step_metrics["val_loss_perceptual"] = float(
                    (val_loss_perceptual_numerator / val_loss_perceptual_denominator).item()
                )
            else:
                logger.warning("Validation eval produced no valid batches for `val_loss_perceptual`.")

            if float(val_loss_distill_denominator.item()) > 0:
                step_metrics["val_loss_distill"] = float(
                    (val_loss_distill_numerator / val_loss_distill_denominator).item()
                )
            else:
                logger.warning("Validation eval produced no valid batches for `val_loss_distill`.")

        if dist.is_initialized():
            dist.barrier()
        return step_metrics

    def _train_step(self, batch_vla):
        """Execute a single latent-world training step."""
        # Guard against mode leakage from eval_action_model().
        self.model.train()
        base_model = self.accelerator.unwrap_model(self.model)
        policy_backend = getattr(base_model, "policy_backend", None)
        if policy_backend is not None and hasattr(policy_backend, "set_flow_train_step"):
            policy_backend.set_flow_train_step(self.completed_steps)
        with self.accelerator.accumulate(self.model):
            # VLA task forward propagation
            output_dict = self.model.forward(batch_vla)
            if "total_loss" not in output_dict:
                raise KeyError("Model forward must return `total_loss`.")
            total_loss = output_dict["total_loss"]

            # VLA backward propagation
            self.accelerator.backward(total_loss)

            # Clip gradients only on the accumulation boundary right before the real optimizer update.
            if self.accelerator.sync_gradients and self.config.trainer.gradient_clipping is not None:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)

            # optimizer step
            self.optimizer.step()
            self.optimizer.zero_grad()

        if self.accelerator.sync_gradients:
            self.lr_scheduler.step()

        metrics = {"train_loss": float(total_loss.detach().item())}
        # Optional component losses with stable logging keys.
        for log_key, raw_keys in TRAIN_COMPONENT_METRIC_ALIASES.items():
            for raw_key in raw_keys:
                if raw_key in output_dict and torch.is_tensor(output_dict[raw_key]):
                    metrics[log_key] = float(output_dict[raw_key].detach().item())
                    break
        return self._normalize_metric_aliases(metrics)

    def _finalize_training(self):
        """Training end processing."""
        if self.accelerator.is_main_process:
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_checkpoint, exist_ok=True)
            state_dict = self.accelerator.get_state_dict(self.model)
            torch.save(state_dict, os.path.join(final_checkpoint, "pytorch_model.pt"))
            logger.info(f"Training complete. Final model saved at {final_checkpoint}")

        if self.accelerator.is_main_process and self.use_wandb:
            try:
                wandb.finish()
            except Exception:
                pass

        self.accelerator.wait_for_everyone()


def main(cfg) -> None:
    accelerator = build_accelerator(cfg)
    logger.info("VLA Training :: Warming Up")

    # Wrap config to enable access tracking
    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")

    # create output directory and save config
    setup_directories(cfg=cfg)
    # build model
    vla = build_framework(cfg)
    vla = apply_training_freeze_policy(vla, cfg)
    # prepare data
    vla_train_dataloader, vla_val_dataloader = prepare_data(cfg=cfg, accelerator=accelerator)

    # set optimizer and scheduler
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)

    # create trainer
    trainer = LaWAMVLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        vla_val_dataloader=vla_val_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    trainer.prepare_training()
    trainer.train()

    logger.info("... and that's all, folks!")
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="starVLA/config/training/train_libero.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    dotlist = normalize_dotlist_args(clipargs)
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    # Normalise legacy YAML keys into the current schema (idempotent).
    cfg = apply_config_compat(cfg)

    cfg.config_yaml = args.config_yaml

    if cfg.is_debug and dist.is_initialized() and dist.get_rank() == 0:
        import debugpy

        debugpy.listen(("0.0.0.0", 10092))
        print("🔍 Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    main(cfg)