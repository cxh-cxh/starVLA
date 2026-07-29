# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].
"""Dummy client for the RoboTTT policy server.

Smoke-tests ``deployment/model_server/server_policy_robottt.py`` end-to-end:
connects over the websocket/msgpack protocol, reads the handshake metadata,
builds a FAKE context trajectory (random images + a per-timestep language +
proprioceptive state), sends one ``infer`` request, and prints the returned
action chunk. The random observations carry no signal — this only validates
transport + the trajectory contract, never policy quality.

RoboTTT contract reminder (see server log): ``examples`` MUST be a list of
per-timestep dicts (a trajectory); the LAST element is the current step. The
server is stateless per request, so resend the full context each step.

Usage::

    # 1. in one terminal, start the server
    python deployment/model_server/server_policy_robottt.py \
        --ckpt_path /path/to/steps_N_pytorch_model.pt --port 10093 --use_bf16

    # 2. in another terminal, run this dummy client
    python deployment/model_server/dummy_client_robottt.py --host 127.0.0.1 --port 10093
"""

import argparse
import logging
from typing import Any, Dict, List

import numpy as np

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy


def _build_fake_trajectory(
    context_length: int,
    image_hw: int,
    real_action_dim: int,
    real_state_dim: int,
    num_cameras: int,
) -> List[Dict[str, Any]]:
    """Build a fake RoboTTT context trajectory (list of per-timestep dicts).

    Last element is the "current" step, as the contract requires.
    """
    langs = [
        "Assemble the car roof.",
        "Screw the bolt.",
        "Drill the hole.",
        "Hand off the part.",
        "Place the bracket onto the frame.",
    ]
    traj = []
    for t in range(context_length):
        cams = [np.random.randint(0, 256, (image_hw, image_hw, 3), dtype=np.uint8) for _ in range(num_cameras)]
        traj.append(
            {
                "image": cams,  # list[ndarray(H,W,3) uint8] per timestep; to_pil_preserve converts
                "lang": langs[t % len(langs)],
                "state": np.zeros((real_state_dim,), dtype=np.float32),
                # `action` is NOT required at inference time — the head denoises from
                # noise; included only so the raw-dict shape matches training samples.
                "action": np.zeros((real_action_dim,), dtype=np.float32),
            }
        )
    return traj


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="server hostname/IP (do not use 0.0.0.0)")
    parser.add_argument("--port", type=int, default=10093, help="server port")
    parser.add_argument("--api_key", default="", help="optional API key for auth")
    parser.add_argument("--context_length", type=int, default=4, help="#timesteps in the fake context trajectory")
    parser.add_argument("--image_hw", type=int, default=224, help="fake image H=W")
    parser.add_argument("--num_cameras", type=int, default=1, help="#camera views per timestep")
    parser.add_argument(
        "--unnorm_key",
        default=None,
        help="dataset stats key for un-normalization (required for multi-dataset ckpts)",
    )
    parser.add_argument("--log_level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), force=True)

    client = WebsocketClientPolicy(host=args.host, port=args.port, api_key=(args.api_key or None))
    metadata = client.get_server_metadata()
    logging.info("Connected. Server metadata:")
    for k, v in metadata.items():
        logging.info("  %s = %s", k, v)

    # Derive dims from the handshake metadata when available so the fake
    # trajectory matches the checkpoint (falls back to ALOHA-ish defaults).
    real_action_dim = int(metadata.get("real_action_dim", 7) or 7)
    real_state_dim = int(metadata.get("real_state_dim", 7) or 7)
    action_horizon = metadata.get("action_horizon")
    logging.info(
        "RoboTTT context contract: send a trajectory of length=%d (last=current), "
        "real_action_dim=%d, real_state_dim=%d, action_horizon=%s",
        args.context_length,
        real_action_dim,
        real_state_dim,
        action_horizon,
    )

    traj = _build_fake_trajectory(
        context_length=args.context_length,
        image_hw=args.image_hw,
        real_action_dim=max(real_action_dim, 1),
        real_state_dim=max(real_state_dim, 1),
        num_cameras=max(args.num_cameras, 1),
    )
    logging.info("Built fake trajectory: %d timesteps, %d camera(s) each", len(traj), args.num_cameras)

    payload: Dict[str, Any] = {
        "type": "infer",
        "request_id": "robottt-dummy-0",
        "payload": {"examples": traj},
    }
    if args.unnorm_key is not None:
        payload["payload"]["unnorm_key"] = args.unnorm_key

    logging.info("Sending infer request ...")
    response = client.predict_action(payload)

    if response.get("status") != "ok":
        logging.error("Server returned an error: %s", response)
        client.close()
        raise SystemExit(1)

    data = response.get("data", {})
    actions = data.get("actions")
    if actions is None:
        logging.error("Response had no `actions` field: %s", data)
        client.close()
        raise SystemExit(1)

    actions = np.asarray(actions)
    logging.info("✅ Got actions: shape=%s, dtype=%s", actions.shape, actions.dtype)
    logging.info("   first step action: %s", actions[0, 0] if actions.ndim == 3 else actions[0])
    logging.info("   (dummy random obs — values are meaningless, only shape/transport is validated)")

    client.close()
    logging.info("Dummy client done.")


if __name__ == "__main__":
    _main()
