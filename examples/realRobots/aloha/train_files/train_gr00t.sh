#!/bin/bash
# Plain GR00T N1.7 (NO TTT) training launcher for the ALOHA bimanual setup.
# Uses train_starvla.py (VLA SFT). All heavy settings live in the YAML; the CLI flags
# below are convenience overrides / environment knobs.
set -e

# ========== Required parameter ==========
config_yaml=./examples/realRobots/aloha/train_files/aloha_gr00t_n1d7.yaml

# ========== Optional overrides (CLI takes priority over YAML) ==========
Framework_name=Gr00tN1d7
# N1.7's backbone = Cosmos-Reason2-2B (gated, hidden 2048). Required for the DiT
# cross-attn K/V ([., 2048]) to load from the warm-start .pt.
base_vlm=playground/Pretrained_models/nvidia/Cosmos-Reason2-2B
data_root=data
data_mix=task350
run_root_dir=./results/Checkpoints
run_id=aloha_gr00t_n1d7
per_device_batch_size=16        # plain N1.7: normal batched training (no trajectory/B=1)

# NCCL / communication settings
export NCCL_SOCKET_IFNAME=bond0
export NCCL_IB_HCA=mlx5_2,mlx5_3
export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=10000
export NCCL_SOCKET_TIMEOUT_MS=360000

output_dir=${run_root_dir}/${run_id}
mkdir -p ${output_dir}
cp "$0" ${output_dir}/

num_processes=${NUM_PROCESSES:-$(nvidia-smi -L | wc -l)}

accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes ${num_processes} \
  starVLA/training/train_starvla.py \
  --config_yaml ${config_yaml} \
  --framework.name ${Framework_name} \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --datasets.vla_data.data_root_dir ${data_root} \
  --datasets.vla_data.data_mix ${data_mix} \
  --datasets.vla_data.per_device_batch_size ${per_device_batch_size} \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id}
