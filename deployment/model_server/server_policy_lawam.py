# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
"""LaWAM policy server (websocket).

A thin specialization of the generic websocket policy server for the LaWAM
framework (``starVLA/model/framework/lawam_framework.py``). The transport is
identical to ``server_policy.py``/``server_policy_robottt.py`` — the ``examples``
field is forwarded straight to ``LaWAMFramework.predict_action`` — but the
inference contract differs from the single-step policies:

  * each ``examples`` entry needs ``lang``, ``primary_image`` (list of
    ``(H, W, 3)`` uint8 arrays), ``embodiment_id`` (int) and ``action_hz``
    (float > 0); ``state`` / ``state_mask`` / ``wrist_image`` are optional;
  * state is fed **raw** (never normalized); the framework pads it to the
    latent ``state_dim`` internally;
  * the returned action chunk length is ``floor(horizon_sec * action_hz)``.

This script's only job beyond the generic server is to build the LaWAM norm
processor/wrapper and advertise that contract in the handshake metadata so eval
clients can cross-check before trusting actions.

Example::

    python deployment/model_server/server_policy_lawam.py \
        --ckpt_path /path/to/steps_N_pytorch_model.pt \
        --port 10093 --use_bf16
"""

import argparse
import logging
import os
import socket

from deployment.model_server.policy_wrapper_lawam import LaWAMPolicyWrapper
from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer


def main(args) -> None:
    """Build the LaWAM policy wrapper and start the websocket server."""
    config_overrides = getattr(args, "config_override", [])
    if config_overrides:
        override_keys = [item.split("=", 1)[0] for item in config_overrides]
        logging.info("Applying config override keys: %s", override_keys)
    wrapper = LaWAMPolicyWrapper(
        ckpt_path=args.ckpt_path,
        device="cuda",
        use_bf16=args.use_bf16,
        unnorm_key=args.unnorm_key,
        config_overrides=config_overrides,
    )

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating LaWAM server (host: %s, ip: %s)", hostname, local_ip)

    # =========================================================================
    # !!! TRAIN / TEST CONSISTENCY — READ BEFORE SERVING !!!
    # -------------------------------------------------------------------------
    # LaWAM is a latent-world action policy. A silent mismatch in any of these
    # silently drops the success rate (no error is raised):
    #   - lang / embodiment_id / action_hz : required per example
    #   - primary_image : whole-view frames (H, W, 3) uint8 list; the framework
    #     resizes/crops internally to the training resolution
    #   - state : raw (never normalized); dim/order must match training if used
    #   - action_hz : pick so floor(horizon_sec * action_hz) == real chunk length
    #   - action normalization : unnorm_key / dataset stats must match training
    # `wrapper.metadata` (logged below and sent at handshake) exposes the
    # required/optional keys, horizon_sec, latent dims, embodiment_id, and the
    # per-embodiment action keys — cross-check these against the training config
    # that produced `args.ckpt_path`.
    # =========================================================================
    logging.warning(
        "[TRAIN/TEST CONSISTENCY CHECK] serving LaWAM ckpt=%s — each example needs "
        "lang/primary_image/action_hz/embodiment_id (state/wrist_image optional, "
        "state is RAW). Verify eval observations (image resolution / state dim & "
        "order / action_hz / action normalization) match the training config. "
        "metadata=%s",
        args.ckpt_path,
        wrapper.metadata,
    )

    server = WebsocketPolicyServer(
        policy=wrapper,
        host="0.0.0.0",
        port=args.port,
        idle_timeout=args.idle_timeout,
        metadata=wrapper.metadata,
    )
    logging.info("LaWAM server running ... metadata=%s", wrapper.metadata)
    server.serve_forever()


def build_argparser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--unnorm_key", default=None, help="dataset stats key for un-normalization")
    parser.add_argument("--idle_timeout", type=int, default=1800, help="Idle timeout in seconds, -1 means never close")
    parser.add_argument(
        "--config_override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Repeatable OmegaConf dotlist override applied before model construction.",
    )
    return parser


def start_debugpy_once():
    """start debugpy once"""
    import debugpy

    if getattr(start_debugpy_once, "_started", False):
        return
    debugpy.listen(("0.0.0.0", 10095))
    print("🔍 Waiting for VSCode attach on 0.0.0.0:10095 ...")
    debugpy.wait_for_client()
    start_debugpy_once._started = True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = build_argparser()
    args = parser.parse_args()
    if os.getenv("DEBUG", False):
        print("🔍 DEBUGPY is enabled")
        start_debugpy_once()
    main(args)
