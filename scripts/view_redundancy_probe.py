"""Which camera is redundant with touch in contact? (which camera to drop in contact-gated camera dropout)

On DAgger frames grouped by the task's v2 contact-state label (e.g. empty_can v2_state: not held / holding the empty
can / holding the heavy can), held-out linear probes (rollout-grouped 5-fold CV) decode the contact state from
  * touch : the AnyTouch2 tokens the policy receives (cls_pool2, per-sensor mean),
  * head / wrist : the policy's own SigLIP image tokens (mean-pooled) from the given checkpoint,
  * and their combinations.
Reported per contrast (one-vs-rest AUROC, macro over classes; also only among the in-contact classes, label > 0).
A camera is redundant given touch when dropping it from {head, wrist, touch} loses ~nothing:
    cost(cam) = AUROC(head+wrist+touch) - AUROC(other camera + touch).
Prediction under test: the camera to drop in contact is the one with the lower cost (touch can replace it), while the
policy still leans on it (scripts/tactile_reliance.py mask deltas).

    JAX_PLATFORMS=cpu uv run scripts/view_redundancy_probe.py --config openvtla_empty_can_selection_dagger \
        --data-config openvtla_empty_can_selection_dagger_state_v2 --label v2_state --ckpt <.../4999> --out r.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from diag_event_head import auroc, probe  # noqa: E402


def ovr_auroc(feats, y, groups, classes):
    out = []
    for c in classes:
        yc = (y == c).astype(np.float32)
        if 0 < yc.sum() < len(yc):
            out.append(auroc(probe(feats, yc, groups), yc))
    return float(np.mean(out)) if out else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-config", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import jax
    import jax.numpy as jnp

    from openpi.models import model as _model
    from openpi.training import checkpoints as _checkpoints
    from openpi.training import config as _config
    from openpi.training import data_loader as _dl

    cfg = _config.get_config(a.config)
    dcfg = _config.get_config(a.data_config)
    data_config = dcfg.data.create(dcfg.assets_dirs, dcfg.model)
    ckpt = pathlib.Path(a.ckpt)
    data_config = dataclasses.replace(data_config, norm_stats=_checkpoints.load_norm_stats(ckpt / "assets", data_config.asset_id))
    repo = data_config.repo_ids[1]
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME

    tac = HF_LEROBOT_HOME / repo / "tactile"
    y_all = np.round(np.load(tac / f"event_{a.label}.npy")).astype(int)
    seeds = np.load(tac / "frame_info.npz")["seed"]
    names = json.loads((tac / "event_v2_classes.json").read_text()).get(a.label[3:], None)
    k = int(y_all.max()) + 1
    rng = np.random.default_rng(0)
    idx = np.sort(np.concatenate([rng.choice(np.where(y_all == c)[0], size=min(a.per_class, int((y_all == c).sum())),
                                             replace=False) for c in range(k)]))
    y, groups = y_all[idx], seeds[idx]

    ds = _dl.transform_dataset(
        _dl.TransformedDataset(_dl._create_lerobot_dataset(repo, data_config, cfg.model.action_horizon), [_dl._SetDatasetIndex(1)]),
        data_config)
    model = cfg.model.load(_model.restore_params(ckpt / "params", dtype=jnp.float32))
    from flax import nnx

    img_gd, img_state = nnx.split(model.PaliGemma.img)

    @jax.jit
    def enc(state, im):
        t, _ = nnx.merge(img_gd, state)(im, train=False)
        return jnp.mean(t.astype(jnp.float32), axis=1)

    feats = {"head": [], "wrist": [], "touch": []}
    for s in range(0, len(idx), a.batch):
        items = [ds[int(i)] for i in idx[s:s + a.batch]]
        batch = jax.tree.map(lambda *x: np.stack(x), *items)
        obs = _model.preprocess_observation(None, _model.Observation.from_dict(jax.tree.map(jnp.asarray, batch)), train=False)
        feats["head"].append(np.asarray(enc(img_state, obs.images["base_0_rgb"])))
        feats["wrist"].append(np.asarray(enc(img_state, obs.images["left_wrist_0_rgb"])))
        t = np.asarray(obs.tactile, np.float32)
        feats["touch"].append(t.reshape(t.shape[0], 2, -1, t.shape[-1]).mean(2).reshape(t.shape[0], -1))
        print(f"  features {s + len(items)}/{len(idx)}", flush=True)
    F = {n: np.concatenate(v) for n, v in feats.items()}
    combos = {"head": ["head"], "wrist": ["wrist"], "touch": ["touch"], "head+wrist": ["head", "wrist"],
              "head+touch": ["head", "touch"], "wrist+touch": ["wrist", "touch"], "all": ["head", "wrist", "touch"]}
    report = {"label": a.label, "classes": names, "counts": {int(c): int((y == c).sum()) for c in range(k)}}
    for scope, cls in (("all_classes", list(range(k))), ("in_contact", list(range(1, k)))):
        m = np.isin(y, cls)
        res = {c: ovr_auroc(np.concatenate([F[n][m] for n in parts], axis=1), y[m], groups[m], cls)
               for c, parts in combos.items()}
        res["cost_drop_head"] = res["all"] - res["wrist+touch"]
        res["cost_drop_wrist"] = res["all"] - res["head+touch"]
        report[scope] = res
        print(scope, json.dumps({c: round(v, 3) for c, v in res.items()}), flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
