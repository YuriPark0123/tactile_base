"""Serve an N0-VTLA policy to the OpenViTac evaluation client (OpenViTac/policy/openpi/deploy_policy.py).

Run inside the N0-VTLA environment (see docs/sota_n0vtla.md), from third_party/N0-VTLA:

    PYTHONPATH=$PWD python ../../sota/n0vtla/serve_openvitac.py \
        --config sim_single_arm_tactile --dir <ckpt>/<step> --port 8000

The OpenViTac client (deploy yml with send_tactile: true) sends, per step:
    observation/image                      HWC uint8  head camera
    observation/wrist_image                HWC uint8  wrist camera
    observation/state                      float[8]   7 joints + gripper
    observation/{left,right}_tactile_history     [T, H, W, 3] uint8, last = current frame
    observation/{left,right}_tactile_background  [H, W, 3]    first tactile frame of the episode
    prompt                                 str
This adapter builds the dict N0-VTLA's FlexivTactileInputs expects for `sim_single_arm_tactile`:
    images  {cam_high, cam_left_wrist}     (no right wrist -> zero slot, mask False, as in training)
    state   float[8]
    tactile {tactile_a: [baseline, current], tactile_b: [baseline, current]}   (baseline = background)
    prompt
N0_TACTILE_FREEZE=1 replaces the current tactile frame by the background (test-time touch ablation).
Returns {"actions": [horizon, 8]} absolute joint targets (N0-VTLA's output transforms undo the delta).
"""
from __future__ import annotations

import dataclasses
import logging
import os

import pathlib
import sys

import numpy as np
import tyro


def _asset_id_from_checkpoint() -> None:
    """Training sets VTLA_ASSET_ID (e.g. openvitac_insert_USB); the config reads it at import time, and the policy
    loads <dir>/assets/<asset_id>/norm_stats.json. Take the asset id from the checkpoint so serving needs no env."""
    if "--dir" in sys.argv and "VTLA_ASSET_ID" not in os.environ:
        assets = pathlib.Path(sys.argv[sys.argv.index("--dir") + 1]) / "assets"
        ids = [d.name for d in assets.iterdir() if (d / "norm_stats.json").exists()] if assets.is_dir() else []
        if len(ids) == 1:
            os.environ["VTLA_ASSET_ID"] = ids[0]


_asset_id_from_checkpoint()

from n0vtla.policies import policy_config as _policy_config
from n0vtla.serving import websocket_policy_server
from n0vtla.training import config as _config


@dataclasses.dataclass
class Args:
    dir: str  # checkpoint step dir (model.safetensors + assets/<asset_id>/norm_stats.json)
    config: str = "sim_single_arm_tactile"
    default_prompt: str | None = None
    port: int = 8000


class OpenViTacAdapter:
    def __init__(self, policy):
        self._policy = policy

    @property
    def metadata(self):
        return self._policy.metadata

    def infer(self, obs: dict) -> dict:
        tactile = {}
        for side, view in (("left", "tactile_a"), ("right", "tactile_b")):
            hist = np.asarray(obs[f"observation/{side}_tactile_history"])
            current = hist[-1] if hist.ndim == 4 else hist
            background = np.asarray(obs.get(f"observation/{side}_tactile_background", hist[0]))
            if os.environ.get("N0_TACTILE_FREEZE"):  # test-time touch ablation: tac_t = tac_0 (no contact signal)
                current = background
            tactile[view] = np.stack([background, current])
        data = {
            "images": {"cam_high": np.asarray(obs["observation/image"]),
                       "cam_left_wrist": np.asarray(obs["observation/wrist_image"])},
            "state": np.asarray(obs["observation/state"], dtype=np.float32),
            "tactile": tactile,
        }
        if obs.get("prompt"):
            data["prompt"] = obs["prompt"]
        out = self._policy.infer(data)
        return {"actions": np.asarray(out["actions"])[:, :8], **{k: v for k, v in out.items() if k != "actions"}}

    def reset(self):
        if hasattr(self._policy, "reset"):
            self._policy.reset()


def main(a: Args) -> None:
    policy = _policy_config.create_trained_policy(_config.get_config(a.config), a.dir, default_prompt=a.default_prompt)
    adapter = OpenViTacAdapter(policy)
    logging.info("serving N0-VTLA %s from %s on port %d", a.config, a.dir, a.port)
    websocket_policy_server.WebsocketPolicyServer(policy=adapter, host="0.0.0.0", port=a.port,
                                                  metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
