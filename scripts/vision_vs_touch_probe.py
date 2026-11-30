"""Can the cameras tell the contact states apart, or only touch? (premise of the tactile event method)

For a contact-state contrast (gear_assembly: held gear blocked on the teeth vs seated on the shaft), compare held-out
linear probes (rollout-grouped 5-fold CV, scripts/diag_event_head.py) on
  * touch : frozen AnyTouch2 tokens the policy receives (cls_pool2, per-sensor mean),
  * wrist / head camera : the policy's own SigLIP image tokens (mean-pooled), from the given checkpoint,
  * both cameras, and cameras + touch.
Frames come from the converted DAgger dataset (tactile cache, frame_info seed/frame); labels and images from the raw
rollouts. If the cameras separate the states as well as touch does, a tactile event method has no edge on that contrast.

    JAX_PLATFORMS=cpu uv run scripts/vision_vs_touch_probe.py --dataset <.../gear_assembly_dagger_still_gelsight> \
        --raw <.../raw/gear_assembly_dagger_r1> <...r2> --ckpt checkpoints/<cfg>/<r>/4999 --config <cfg>
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import sys

import h5py
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from diag_event_head import auroc, avg_precision, probe  # noqa: E402

from openpi.tactile import anytouch2 as at2  # noqa: E402


def gear_contrast(f) -> np.ndarray:
    """1 = held gear blocked on the teeth (2.5-10 mm above the assembly height), 0 = seated (< 2 mm), -1 = neither;
    both within 6 mm of the shaft axis and with the fingers closed on the gear."""
    rel, xy = f["red_rel"][()], f["red_xy"][()]
    dz = rel[:, 2]
    near = xy < 0.006
    held = np.ones(len(dz), bool)
    if "grip" in f:
        g = f["grip"][()]
        held = (g > 0.005) & (g < 0.016)
    lab = np.full(len(dz), -1, np.int64)
    lab[near & held & (dz > 0.0025) & (dz < 0.010)] = 1
    lab[near & held & (dz < 0.002)] = 0
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--raw", nargs="+", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-per-class", type=int, default=3000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tac = pathlib.Path(a.dataset) / "tactile"
    fi = np.load(tac / "frame_info.npz")
    files = {int(pathlib.Path(p).name.split("_")[0]): p for r in a.raw for p in glob.glob(f"{r}/*.hdf5")}
    rows, labs = [], []
    for seed in np.unique(fi["seed"]):
        idx = np.where(fi["seed"] == seed)[0]
        with h5py.File(files[int(seed)], "r") as f:
            lab = gear_contrast(f)[fi["frame"][idx]]
        keep = lab >= 0
        rows.append(idx[keep]); labs.append(lab[keep])
    rows, y = np.concatenate(rows), np.concatenate(labs).astype(np.float32)
    rng = np.random.default_rng(0)
    sel = np.concatenate([rng.permutation(np.where(y == c)[0])[: a.max_per_class] for c in (0, 1)])
    sel.sort()
    rows, y = rows[sel], y[sel]
    groups = fi["seed"][rows]
    print(f"frames: {len(y)} (blocked {int(y.sum())}, seated {int((1 - y).sum())}), rollouts {len(np.unique(groups))}", flush=True)

    mm = np.load(tac / "anytouch2_checkpoint-4frames.npy", mmap_mode="r")
    tok = at2.select_tokens(np.asarray(mm[rows]), "cls_pool2").reshape(len(rows), -1, at2.FEATURE_DIM)
    touch = np.concatenate([tok[:, :9].mean(1), tok[:, 9:].mean(1)], -1).astype(np.float32)

    # images of the selected frames
    imgs = {"head": [], "wrist": []}
    for seed in np.unique(groups):
        m = groups == seed
        fr = fi["frame"][rows[m]]
        with h5py.File(files[int(seed)], "r") as f:
            for k in imgs:
                imgs[k].append((m, f[k][np.sort(fr)], np.argsort(np.argsort(fr))))
    cams = {}
    import jax
    import jax.numpy as jnp

    from openpi.models import model as _model
    from openpi.training import config as _config

    cfg = _config.get_config(a.config).model
    model = cfg.load(_model.restore_params(pathlib.Path(a.ckpt) / "params", dtype=jnp.bfloat16))
    enc = jax.jit(lambda x: model.PaliGemma.img(x, train=False)[0].astype(jnp.float32).mean(1))
    for k, parts in imgs.items():
        feats = None
        for m, arr, inv in parts:
            arr = arr[inv]  # back to the order of rows[m]
            e = np.concatenate([np.asarray(enc(jnp.asarray(arr[i:i + 32], jnp.float32) / 255.0 * 2.0 - 1.0))
                                for i in range(0, len(arr), 32)])
            if feats is None:
                feats = np.zeros((len(rows), e.shape[1]), np.float32)
            feats[m] = e
        cams[k] = feats
        print(f"encoded {k}", flush=True)

    sets = {"touch": touch, "wrist camera": cams["wrist"], "head camera": cams["head"],
            "both cameras": np.concatenate([cams["wrist"], cams["head"]], -1),
            "cameras + touch": np.concatenate([cams["wrist"], cams["head"], touch], -1)}
    report = {}
    for name, x in sets.items():
        s = probe(x, y, groups)
        report[name] = {"auroc": auroc(s, y), "ap": avg_precision(s, y)}
        print(f"{name:16s} AUROC {report[name]['auroc']:.3f}  AP {report[name]['ap']:.3f} (chance {y.mean():.3f})", flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps({"frames": int(len(y)), "pos_rate": float(y.mean()), **report}, indent=1))


if __name__ == "__main__":
    main()
