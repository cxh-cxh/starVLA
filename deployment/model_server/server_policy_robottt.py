# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].
"""RoboTTT policy server (websocket).

A thin specialization of ``server_policy.py`` for the RoboTTT framework
(``starVLA/model/framework/VLM4A/RoboTTT.py``). RoboTTT is wire-compatible with
the generic websocket protocol — the ``examples`` field is forwarded straight
to ``RoboTTT.predict_action`` — but its observation contract differs from a
single-step policy: the client must send a **context trajectory**, i.e. a list
of per-timestep dicts whose LAST element is the current step. The TTT layers
roll fast weights over the entire list at every request (stateless inference;
no server-side session state is carried between requests, matching the
framework's stateless ``predict_action``).

This script's only job beyond ``server_policy.py`` is to advertise that
context-trajectory contract and the RoboTTT-specific dims in the handshake
metadata, so eval clients can cross-check before trusting actions.

Example::

    python deployment/model_server/server_policy_robottt.py \
        --ckpt_path /path/to/steps_N_pytorch_model.pt \
        --port 10093 --use_bf16
"""

import argparse
import logging
import os
import socket
from typing import Any, Dict

from deployment.model_server.policy_wrapper import PolicyServerWrapper
from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer


class RoboTTTPolicyWrapper(PolicyServerWrapper):
    """``PolicyServerWrapper`` that advertises RoboTTT's context-trajectory contract.

    The wrapper logic (model load, un-normalization, chunk-size discovery) is
    inherited unchanged; only the handshake ``metadata`` is enriched with the
    RoboTTT-specific fields the eval client needs to verify train/test
    consistency (real_action_dim / action_horizon / state dims + the explicit
    "send the full context trajectory every step" contract).
    """

    @property
    def metadata(self) -> Dict[str, Any]:
        base = super().metadata
        fw = self._framework  # the RoboTTT baseframework instance
        base.update(
            {
                "policy_type": "RoboTTT",
                "real_action_dim": int(getattr(fw, "real_action_dim", -1)),
                "action_horizon": int(getattr(fw, "action_horizon", -1)),
                "real_state_dim": int(getattr(fw, "real_state_dim", -1)),
                "state_history_length": int(getattr(fw, "state_history_length", -1)),
                "context_contract": (
                    "RoboTTT inference is STATELESS per request. `examples` MUST be a "
                    "list of per-timestep dicts (a trajectory); the LAST element is the "
                    "current step. TTT fast weights are rolled over the entire list on "
                    "every call. Resend the full context trajectory each step."
                ),
            }
        )
        return base


def main(args) -> None:
    """Build the RoboTTT policy wrapper and start the websocket server."""
    config_overrides = getattr(args, "config_override", [])
    if config_overrides:
        override_keys = [item.split("=", 1)[0] for item in config_overrides]
        logging.info("Applying config override keys: %s", override_keys)
    wrapper = RoboTTTPolicyWrapper(
        ckpt_path=args.ckpt_path,
        device="cuda",
        use_bf16=args.use_bf16,
        config_overrides=config_overrides,
    )

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating RoboTTT server (host: %s, ip: %s)", hostname, local_ip)

    # =========================================================================
    # !!! TRAIN / TEST CONSISTENCY — READ BEFORE SERVING !!!
    # -------------------------------------------------------------------------
    # RoboTTT is a context-scaling policy. Unlike single-step heads, the eval
    # client must feed a *trajectory* of observations per request — the TTT
    # layers update fast weights across that trajectory before denoising the
    # final action chunk. A silent mismatch in any of these silently drops the
    # success rate (no error is raised):
    #   - context : the client MUST resend the full context trajectory each step
    #                (last element = current obs); the server carries no state
    #   - state   : is proprioceptive state used? (use_state) and its dim/order
    #   - img size: resize / crop resolution (e.g. 224x224)
    #   - img num : how many camera views per timestep
    #   - img order: the ordering of those camera views (per timestep)
    #   - action normalization: unnorm_key / dataset stats must match training
    # `wrapper.metadata` (logged below and sent at handshake) exposes the
    # RoboTTT-specific dims + the context contract — cross-check these against
    # the training config that produced `args.ckpt_path`.
    # =========================================================================
    logging.warning(
        "[TRAIN/TEST CONSISTENCY CHECK] serving RoboTTT ckpt=%s — send a CONTEXT "
        "TRAJECTORY per request (list of per-timestep dicts, last = current) and "
        "verify eval observations (context / state / image size / image count / "
        "image order / action normalization) match the training config. metadata=%s",
        args.ckpt_path,
        wrapper.metadata,
    )

    # start websocket server; wrapper.metadata is sent at handshake.
    server = WebsocketPolicyServer(
        policy=wrapper,
        host="0.0.0.0",
        port=args.port,
        idle_timeout=args.idle_timeout,
        metadata=wrapper.metadata,
    )
    logging.info("RoboTTT server running ... metadata=%s", wrapper.metadata)
    server.serve_forever()


def build_argparser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--use_bf16", action="store_true")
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
