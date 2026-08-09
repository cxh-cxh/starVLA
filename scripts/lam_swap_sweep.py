#!/usr/bin/env python
"""LAM-swap alignment posttraining sweep driver.

Renders a per-cell `train_*.yaml` (LAWAM / StarVLA config) with OmegaConf
overrides for one (lam_backend, data_scale, steps) cell, writes it under
`results/sweep/<cell>/`, and optionally launches `train_lawam.sh` on it.

The two arms differ only by `lam_backend`; everything else is pinned to the
shared sweep convention so the swap experiment is controlled:
  - num_action_queries=1, flow_action_num_queries=1, future_prediction=false
    (the released LAM is num_queries=1; the DreamDojo LAM is a single 32-dim
    latent, so both arms condition the flow head on a single subgoal).
  - pretrained_checkpoint = lawam_pretrain (native init) unless a native-LAM
    SFT checkpoint is supplied, which serves as the swapped-LAM baseline.
  - data scale via `datasets.vla_data.subsample_fraction`.

Usage:
  python scripts/lam_swap_sweep.py \
      --config starVLA/config/training/train_libero.yaml \
      --backend lawam --scale 1.0 --steps 2500 \
      --run_root results/sweep --dry-run
  (drop --dry-run to launch training via train_lawam.sh)
"""
import argparse
import os
import subprocess
from pathlib import Path

from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
LAWAM_CKPT = "weights/lawam_lam/checkpoints/pytorch_model.pt"
LAWAM_YAML = "latent_action_model/logs/dino_large_vae/dino_large_vae_LOCAL.yaml"
DREAMDOJO_CKPT = (
    "/inspire/qb-ilm/project/robot-reasoning/public/model/nvidia/DreamDojo/LAM_400k.ckpt"
)
DREAMDOJO_YAML = LAWAM_YAML  # adapter builds from hyperparams; yaml only for the interface
PRETRAIN_CKPT = "results/Checkpoints/pretrain/lawam_pretrain/final_model/pytorch_model.pt"


def render_cell(base_cfg: Path, backend: str, scale: float, steps: int,
                run_root: Path, run_id: str, pretrain: str) -> Path:
    cfg = OmegaConf.load(base_cfg)
    am = cfg.framework.action_model
    # Shared sweep convention (see module docstring).
    am.num_action_queries = 1
    am.flow_action_num_queries = 1
    am.future_prediction = False
    am.lam_backend = backend
    if backend == "lawam":
        am.lam_ckpt_path = LAWAM_CKPT
        am.lam_yaml_path = LAWAM_YAML
    elif backend == "dreamdojo":
        am.lam_ckpt_path = DREAMDOJO_CKPT
        am.lam_yaml_path = DREAMDOJO_YAML
    else:
        raise ValueError(f"Unknown backend: {backend}")
    # Data-scale + posttrain length.
    cfg.datasets.vla_data.subsample_fraction = scale
    cfg.trainer.max_train_steps = int(steps)
    cfg.trainer.pretrained_checkpoint = pretrain
    # Save_interval: keep at least one checkpoint at the final step.
    cfg.trainer.save_interval = int(steps)
    # Unique run identity + output root.
    cfg.run_id = run_id
    cfg.run_root_dir = str(run_root)
    # Debug-safe: no wandb in the sweep unless WANDB is authorised on the box.
    cfg.trackers = ["wandb"] if os.environ.get("LAWAM_SWEEP_WANDB") else ["{}"]
    cfg.wandb_project = "lawam-swap-alignment"

    out = run_root / f"{run_id}"
    out.mkdir(parents=True, exist_ok=True)
    out_yaml = out / "config.yaml"
    OmegaConf.save(cfg, out_yaml)
    return out_yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="base train_*.yaml")
    ap.add_argument("--backend", required=True, choices=["lawam", "dreamdojo"])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--run_root", default="results/sweep")
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--pretrain", default=PRETRAIN_CKPT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    run_root = Path(args.run_root).resolve()
    run_id = args.run_id or f"{Path(args.config).stem}_{args.backend}_s{args.scale:.2f}_st{args.steps}"
    out_yaml = render_cell(
        Path(args.config), args.backend, args.scale, args.steps,
        run_root, run_id, args.pretrain,
    )
    print(f"[sweep] rendered -> {out_yaml}")
    print(f"[sweep] backend={args.backend} scale={args.scale} steps={args.steps} run_id={run_id}")
    if args.dry_run:
        print("[sweep] DRY RUN — not launching training.")
        return

    train_sh = REPO / "train_lawam.sh"
    cmd = ["bash", str(train_sh), f"--config_yaml={out_yaml}"]
    print("[sweep] launching:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(REPO), check=True)


if __name__ == "__main__":
    main()