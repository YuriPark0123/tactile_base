"""Which evidence does the MoE use, when? (routing weights + causal expert knockout, docs/moe.md)

On frames of the task's DAgger dataset, grouped by contact-state label (v2 labels), sample an action chunk (10 flow
steps, fixed noise) and report per contact state
  * routing: mean top-k weight of each expert (over flow steps, frames and action tokens), also along the action chunk;
  * knockout: mean |a - a'| (normalized units, 8 dims x horizon) when one expert is removed from the routing.
Routing weights alone are not evidence that a sense matters; read them together with the knockout column, and with
"noise" (only the noise seed changes) as the scale of "no effect". Frames are training frames: this describes the
mechanism, it does not measure performance.

    uv run scripts/moe_routing.py --config openvtla_grasp_chip_dagger_moe --ckpt <.../4999> --out r.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True, help="checkpoint step dir (with params/ and assets/)")
    ap.add_argument("--label", default=None, help="event_<label>.npy of the DAgger dataset (default: the task's v2 label)")
    ap.add_argument("--per-class", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from flax import nnx
    import jax
    import jax.numpy as jnp
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME

    from openpi.models import model as _model
    from openpi.models import tactile_moe as _moe
    from openpi.training import checkpoints as _checkpoints
    from openpi.training import config as _config
    from openpi.training import data_loader as _dl

    cfg = _config.get_config(a.config)
    if not cfg.model.tactile_moe:
        raise SystemExit(f"{a.config} has no MoE")
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    ckpt = pathlib.Path(a.ckpt)
    data_config = dataclasses.replace(
        data_config, norm_stats=_checkpoints.load_norm_stats(ckpt / "assets", data_config.asset_id))
    repo = data_config.repo_ids[1]
    task = next(t for t in _config.DAGGER_TASKS if f"_{t}_" in a.config)
    label = a.label or _config._V2[task][1]  # noqa: SLF001
    tac = HF_LEROBOT_HOME / repo / "tactile"
    y = np.load(tac / f"event_{label}.npy")
    cls_file = tac / "event_v2_classes.json"
    names = json.loads(cls_file.read_text()).get(label[3:]) if cls_file.exists() and label.startswith("v2_") else None
    names = names or [str(c) for c in range(int(y.max()) + 1)]

    base = _dl.TransformedDataset(_dl._create_lerobot_dataset(repo, data_config, cfg.model.action_horizon),  # noqa: SLF001
                                  [_dl._SetDatasetIndex(1)])  # noqa: SLF001
    ds = _dl.transform_dataset(base, data_config)

    gates: list[np.ndarray] = []
    _moe.GATE_HOOK = lambda w: gates.append(np.asarray(w, np.float32))
    model = cfg.model.load(_model.restore_params(ckpt / "params", dtype=jnp.float32))
    experts = ["+".join({"base_0_rgb": "head", "left_wrist_0_rgb": "wrist", _moe.TOUCH: "touch"}[s] for s in e)
               for e in model.tactile_moe.experts]

    def sampler(knockout):
        model.tactile_moe.knockout = knockout
        graphdef, state = nnx.split(model)
        f = jax.jit(lambda st, obs, noise: nnx.merge(graphdef, st).sample_actions(jax.random.key(0), obs, noise=noise))
        return lambda obs, noise: np.asarray(f(state, obs, noise))[..., :8]

    full = sampler(())
    knock = [sampler((i,)) for i in range(len(experts))]
    rng = np.random.default_rng(a.seed)
    report = {}
    for c, name in enumerate(names):
        pool = np.where(y == c)[0]
        if len(pool) < a.batch:
            print(f"{name}: only {len(pool)} frames, skipped")
            continue
        idx = rng.choice(pool, size=min(a.per_class, len(pool)) // a.batch * a.batch, replace=False)
        w_all, d_noise, d_knock = [], [], [[] for _ in experts]
        for s in range(0, len(idx), a.batch):
            obs = _model.Observation.from_dict(
                jax.tree.map(lambda *x: np.stack(x), *[ds[int(i)] for i in idx[s:s + a.batch]]))
            shape = (a.batch, cfg.model.action_horizon, cfg.model.action_dim)
            noise = jax.random.normal(jax.random.key(a.seed + s), shape)
            gates.clear()
            act = full(obs, noise)
            jax.effects_barrier()
            w_all.append(np.stack(gates).mean(0))  # [b, T, E], mean over flow steps
            d = lambda x, ref=act: np.abs(x - ref).mean(axis=(1, 2))  # noqa: E731
            d_noise.append(d(full(obs, jax.random.normal(jax.random.key(a.seed + 10_000 + s), shape))))
            for i, f in enumerate(knock):
                d_knock[i].append(d(f(obs, noise)))
        w = np.concatenate(w_all)
        report[name] = {
            "frames": len(idx),
            "routing": dict(zip(experts, w.mean((0, 1)).round(4).tolist(), strict=True)),
            "routing_along_chunk": {e: w[..., i].mean(0).round(4).tolist() for i, e in enumerate(experts)},
            "knockout_delta": {e: float(np.concatenate(d_knock[i]).mean()) for i, e in enumerate(experts)},
            "noise_delta": float(np.concatenate(d_noise).mean()),
        }
        r = report[name]
        print(f"{name} ({r['frames']} frames, noise {r['noise_delta']:.4f}) | "
              + " | ".join(f"{e}: w {r['routing'][e]:.2f}, knockout {r['knockout_delta'][e]:.4f}" for e in experts), flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(
            {"config": a.config, "ckpt": str(ckpt), "label": label, "experts": experts, "states": report}, indent=1))


if __name__ == "__main__":
    main()
