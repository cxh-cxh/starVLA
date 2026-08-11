# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
"""Dummy client for the LaWAM policy server.

Smoke-tests ``deployment/model_server/server_policy_lawam.py`` end-to-end:
connects over the websocket/msgpack protocol, reads the handshake metadata,
builds a FAKE LaWAM inference example (random whole-view images + a language
instruction + the negotiated embodiment_id/action_hz), sends one ``infer``
request, and prints the returned action chunk. The random observations carry no
signal — this only validates transport + the LaWAM example contract, never
policy quality.

LaWAM contract reminder (see ``server_policy_lawam.py`` docstring): ``examples``
is a list of dicts, each requiring ``primary_image`` (list of (H, W, 3) uint8
arrays), ``lang`` (str), ``embodiment_id`` (int) and ``action_hz`` (float > 0).
``state`` / ``state_mask`` / ``wrist_image`` are optional, and state is fed raw.

Usage::

    # 1. in one terminal, start the server
    python deployment/model_server/server_policy_lawam.py \\
        --ckpt_path /path/to/steps_N_pytorch_model.pt --port 10093 --use_bf16

    # 2. in another terminal, run this dummy client
    python deployment/model_server/dummy_client_lawam.py --host 127.0.0.1 --port 10093
"""

import argparse
import logging
from typing import Any, Dict, List

import numpy as np

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy


def _build_fake_examples(
    batch_size: int,
    image_hw: int,
    num_primary_views: int,
    embodiment_id: int,
    action_hz: float,
    real_state_dim: int,
) -> List[Dict[str, Any]]:
    """Build fake LaWAM inference examples (one dict per batch sample)."""
    example = {
        "lang": "Assemble the car roof.",
        # list of (H, W, 3) uint8 whole-view frames; the framework resizes/crops
        # internally to the training resolution.
        "primary_image": [
            np.random.randint(0, 256, (image_hw, image_hw, 3), dtype=np.uint8) for _ in range(num_primary_views)
        ],
        "embodiment_id": embodiment_id,
        "action_hz": action_hz,
    }
    if real_state_dim > 0:
        # Optional; fed RAW (never normalized). Shape [D] or [T, D].
        example["state"] = np.random.rand(real_state_dim).astype(np.float32)
    return [dict(example) for _ in range(batch_size)]


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="server hostname/IP (do not use 0.0.0.0)")
    parser.add_argument("--port", type=int, default=10093, help="server port")
    parser.add_argument("--api_key", default="", help="optional API key for auth")
    parser.add_argument("--batch_size", type=int, default=1, help="number of examples in the request")
    parser.add_argument("--image_hw", type=int, default=256, help="fake image H=W")
    parser.add_argument("--num_primary_views", type=int, default=1, help="#whole-view frames per example")
    parser.add_argument("--action_hz", type=float, default=50.0, help="control frequency (Hz)")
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

    # Derive the LaWAM contract from handshake metadata when available.
    horizon_sec = float(metadata.get("horizon_sec", 0.4) or 0.4)
    embodiment_id = int(metadata.get("embodiment_id", 1) or 1)
    real_action_dim = int(metadata.get("real_action_dim", 14) or 14)
    real_state_dim = int(metadata.get("real_state_dim", 0) or 0)
    use_state = bool(metadata.get("use_state", False))
    if not use_state:
        real_state_dim = 0
    expected_len = int(horizon_sec * args.action_hz)
    logging.info(
        "LaWAM contract: horizon_sec=%.2f, action_hz=%.1f -> chunk_len=%d, "
        "embodiment_id=%d, real_action_dim=%d, use_state=%s",
        horizon_sec,
        args.action_hz,
        expected_len,
        embodiment_id,
        real_action_dim,
        use_state,
    )

    examples = _build_fake_examples(
        batch_size=args.batch_size,
        image_hw=args.image_hw,
        num_primary_views=args.num_primary_views,
        embodiment_id=embodiment_id,
        action_hz=args.action_hz,
        real_state_dim=real_state_dim,
    )
    logging.info(
        "Built %d fake example(s), %d primary view(s) each, state_dim=%d",
        len(examples),
        args.num_primary_views,
        real_state_dim,
    )

    payload: Dict[str, Any] = {
        "type": "infer",
        "request_id": "lawam-dummy-0",
        "payload": {"examples": examples},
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
    logging.info(
        "✅ Got actions: shape=%s, dtype=%s, real_action_dim=%d",
        actions.shape,
        actions.dtype,
        actions.shape[-1] if actions.ndim >= 2 else -1,
    )
    if actions.ndim >= 2:
        logging.info("   first step action[:4]: %s", actions[0, 0][:4] if actions.ndim == 3 else actions[0][:4])
    logging.info(
        "   expected chunk_len=%d (floor(horizon_sec*action_hz)); "
        "dummy random obs — values meaningless, only shape/transport validated",
        expected_len,
    )

    client.close()
    logging.info("Dummy client done.")


if __name__ == "__main__":
    _main()
