"""How much does a trained policy actually use touch? (attention mass + input-ablation sensitivity)

On frames of a converted DAgger dataset, grouped by their contact-state label (e.g. empty_can_selection v2_state:
no can held / holding the empty can / holding the heavy can), the policy samples an action chunk (10 flow steps, fixed
noise) and we measure
  * attention mass: share of the action tokens' attention (all layers, heads, flow steps) that lands on the tactile
    tokens, each camera's image tokens, the text (+ discretized state) tokens and the action tokens themselves;
    also per token (mass / number of tokens);
  * sensitivity: mean |a - a'| (normalized action units, 8 dims x horizon) when
      - touch is swapped with that of a frame from another contact class (same task),
      - all cameras / only the wrist camera / only the head camera are masked out,
      - only the noise seed changes (reference: what "no effect" looks like).
A policy that relies on touch in contact states shows a tactile swap effect well above the noise reference there, and
a non-trivial tactile attention mass. Vision-only models have no tactile tokens (swap = 0 by construction).

    JAX_PLATFORMS=cpu uv run scripts/tactile_reliance.py --config openvtla_empty_can_selection_dagger \
        --data-config openvtla_empty_can_selection_dagger_state_v2 --ckpt <.../4999> --per-class 24 --out r.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="training config of the checkpoint")
    ap.add_argument("--data-config", required=True, help="config whose DAgger dataset + v2 label define the frames")
    ap.add_argument("--ckpt", required=True, help="checkpoint step dir (with params/ and assets/)")
    ap.add_argument("--per-class", type=int, default=24)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default=None, help="label file event_<label>.npy (default: the data config's event_name)")
    a = ap.parse_args()

    import jax
    import jax.numpy as jnp

    from openpi.models import gemma
    from openpi.models import model as _model
    from openpi.training import checkpoints as _checkpoints
    from openpi.training import config as _config
    from openpi.training import data_loader as _dl
    from openpi import transforms as _transforms

    cfg = _config.get_config(a.config)
    dcfg = _config.get_config(a.data_config)
    data_config = dcfg.data.create(dcfg.assets_dirs, dcfg.model)
    ckpt = pathlib.Path(a.ckpt)
    norm = _checkpoints.load_norm_stats(ckpt / "assets", data_config.asset_id)
    data_config = dataclasses.replace(data_config, norm_stats=norm)
    dagger_repo = data_config.repo_ids[1]
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME

    tac = HF_LEROBOT_HOME / dagger_repo / "tactile"
    label_name = a.label or dcfg.data.event_name
    y = np.load(tac / f"event_{label_name}.npy")
    classes = json.loads((tac / "event_v2_classes.json").read_text()).get(label_name[3:], None) if label_name.startswith(
        "v2_") else None
    k = int(y.max()) + 1
    names = classes or [str(c) for c in range(k)]
    rng = np.random.default_rng(a.seed)
    sel = {c: rng.choice(np.where(y == c)[0], size=min(a.per_class, int((y == c).sum())), replace=False) for c in range(k)}

    base = _dl.TransformedDataset(_dl._create_lerobot_dataset(dagger_repo, data_config, cfg.model.action_horizon),
                                  [_dl._SetDatasetIndex(1)])
    ds = _dl.transform_dataset(base, data_config)

    model = cfg.model.load(_model.restore_params(ckpt / "params", dtype=jnp.float32))
    has_touch = getattr(model, "tactile_tokens", 0) > 0
    n_tac = (model.tactile_tokens + (1 if getattr(model, "tactile_state_token", False) else 0)) if has_touch else 0

    captured: list[np.ndarray] = []

    def hook(p):
        p = np.asarray(p)
        if p.shape[1] == cfg.model.action_horizon:  # action-token queries (flow steps); skip the prefix pass
            captured.append(p)

    gemma.ATTN_HOOK = hook

    from flax import nnx

    graphdef, state = nnx.split(model)  # params as jit arguments (closed-over params become 13 GB of HLO constants)

    @jax.jit
    def _sample(state, obs, noise):
        return nnx.merge(graphdef, state).sample_actions(jax.random.key(0), obs, noise=noise)

    def sample(obs, noise):
        return _sample(state, obs, noise)

    def batch_obs(idx):
        items = [ds[int(i)] for i in idx]
        batch = jax.tree.map(lambda *x: np.stack(x), *items)
        return _model.Observation.from_dict(batch)

    def masked(obs, keys):
        return dataclasses.replace(obs, image_masks={n: (np.zeros_like(m) if n in keys else m)
                                                     for n, m in obs.image_masks.items()})

    report = {}
    all_idx = np.concatenate(list(sel.values()))
    lab_all = y[all_idx]
    for c in range(k):
        idx_c = sel[c]
        acc = {key: [] for key in ("noise", "swap", "cams", "wrist", "head")}
        mass = []
        for s in range(0, len(idx_c), a.batch):
            idx = idx_c[s:s + a.batch]
            obs = batch_obs(idx)
            img_names = list(obs.images)
            b = len(idx)
            noise = jax.random.normal(jax.random.key(a.seed + s), (b, cfg.model.action_horizon, cfg.model.action_dim))
            noise2 = jax.random.normal(jax.random.key(a.seed + 10_000 + s), noise.shape)
            captured.clear()
            act = np.asarray(sample(obs, noise))
            att = np.stack(captured)  # [steps*layers, b, T, S]
            text_len = obs.tokenized_prompt.shape[1]
            S = att.shape[-1]
            n_img = (S - cfg.model.action_horizon - n_tac - text_len) // len(img_names)
            bounds = {"tactile": (0, n_tac)}
            o = n_tac
            for n in img_names:
                bounds[f"img:{n}"] = (o, o + n_img)
                o += n_img
            bounds["text+state"] = (o, o + text_len)
            bounds["actions"] = (o + text_len, S)
            m = att.mean(axis=(0, 2))  # [b, S]  (avg over layers/steps and action queries)
            mass.append({g: m[:, lo:hi].sum(-1) for g, (lo, hi) in bounds.items()})
            d = lambda x: np.abs(np.asarray(x)[..., :8] - act[..., :8]).mean(axis=(1, 2))  # noqa: E731
            captured.clear()
            acc["noise"].append(d(sample(obs, noise2)))
            if has_touch:
                other = rng.choice(all_idx[lab_all != c], size=b, replace=False)
                tob = batch_obs(other)
                acc["swap"].append(d(sample(dataclasses.replace(obs, tactile=tob.tactile), noise)))
            wrist = [n for n in img_names if "wrist" in n]
            head = [n for n in img_names if "wrist" not in n]
            acc["cams"].append(d(sample(masked(obs, img_names), noise)))
            acc["wrist"].append(d(sample(masked(obs, wrist), noise)))
            acc["head"].append(d(sample(masked(obs, head), noise)))
            captured.clear()
            print(f"  class {names[c]}: {s + b}/{len(idx_c)}", flush=True)
        groups = mass[0].keys()
        mm = {g: float(np.concatenate([x[g] for x in mass]).mean()) for g in groups}
        ntok = {g: (hi - lo) for g, (lo, hi) in bounds.items()}
        r = {"frames": int(len(idx_c)),
             "attn_mass": mm,
             "attn_mass_per_token": {g: (mm[g] / ntok[g] if ntok[g] else 0.0) for g in groups},
             "delta": {key: float(np.concatenate(v).mean()) for key, v in acc.items() if v}}
        report[names[c]] = r
        print(names[c], json.dumps(r), flush=True)
    gemma.ATTN_HOOK = None
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps({"config": a.config, "ckpt": str(ckpt), "label": label_name,
                                                   "classes": report}, indent=1))


if __name__ == "__main__":
    main()
