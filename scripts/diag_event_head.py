"""Diagnose the DAgger tactile event labels / heads.

For each task's DAgger dataset (cached AnyTouch2 features + event labels, as used in training):
  1. probe: is the label decodable from touch at all? L2 logistic regression on the frozen AnyTouch2 tokens the model
     receives (cls_pool2, mean over the 9 tokens of each sensor -> 2 x 768), 5-fold cross-validation grouped by rollout
     seed (no frame of a held-out rollout is seen in training).
  2. head: how well does the trained event head of the `*_dagger_event` checkpoint fit the label (same forward as
     training: LayerNorm -> MLP projector -> mean over the 18 tokens -> l2-normalize -> linear / temperature)?
     These are training frames, so this is the head's fit, not held-out accuracy.
Reports AUROC and average precision (AP; chance level = positive rate) on the frames with a known label (label >= 0).

    JAX_PLATFORMS=cpu uv run scripts/diag_event_head.py --root <dir with lerobot/openvitac/...> --ckpt-root <dir>
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from openpi.tactile import anytouch2 as at2

TASKS = {  # task: (dataset, event name, checkpoint dir name, BCE positive weight used in training)
    "insert_USB": ("insert_USB_dagger_gelsight", "jam", "insert_USB-dagger_event-r1", 5.0),
    "gear_assembly": ("gear_assembly_dagger_still_gelsight", "blocked", "gear_assembly-dagger_event_still-r3", 5.0),
    "empty_can_selection": ("empty_can_selection_dagger_gelsight", "empty", "empty_can_selection-dagger_event-r2", 0.15),
    "grasp_chip": ("grasp_chip_dagger_gelsight", "impact", "grasp_chip-dagger_event-r2", 5.0),
}


def auroc(score, y):
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s_sorted = score[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    npos, nneg = y.sum(), (1 - y).sum()
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def avg_precision(score, y):
    order = np.argsort(-score)
    y = y[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def fit_logreg(x, y, l2=1e-2, steps=300, lr=0.5):
    import jax
    import jax.numpy as jnp

    wpos = (1 - y).sum() / max(y.sum(), 1)  # class-balanced
    sw = jnp.where(y == 1, wpos, 1.0)
    x, y = jnp.asarray(x), jnp.asarray(y)

    def loss(p):
        z = x @ p["w"] + p["b"]
        return jnp.sum(sw * (y * jax.nn.softplus(-z) + (1 - y) * jax.nn.softplus(z))) / jnp.sum(sw) + l2 * jnp.sum(p["w"] ** 2)

    p = {"w": jnp.zeros(x.shape[1]), "b": jnp.zeros(())}
    g = jax.jit(jax.grad(loss))
    # plain gradient descent with Nesterov momentum is enough for a convex problem of this size
    v = jax.tree.map(jnp.zeros_like, p)
    for _ in range(steps):
        look = jax.tree.map(lambda a, b: a + 0.9 * b, p, v)
        gr = g(look)
        v = jax.tree.map(lambda b, d: 0.9 * b - lr * d, v, gr)
        p = jax.tree.map(lambda a, b: a + b, p, v)
    return lambda q: np.asarray(jnp.asarray(q) @ p["w"] + p["b"])


def probe(feat, y, groups, folds=5, seed=0):
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % folds for i, g in enumerate(uniq)}
    fid = np.array([fold_of[g] for g in groups])
    score = np.zeros(len(y))
    for k in range(folds):
        tr, te = fid != k, fid == k
        mu, sd = feat[tr].mean(0), feat[tr].std(0) + 1e-6
        f = fit_logreg((feat[tr] - mu) / sd, y[tr])
        score[te] = f((feat[te] - mu) / sd)
    return score


def head_scores(ckpt: pathlib.Path, tokens: np.ndarray, temp: float = 0.1) -> np.ndarray:
    import jax
    import jax.numpy as jnp

    from openpi.models import model as _model

    params = _model.restore_params(ckpt, restore_type=np.ndarray)
    p = {k: params[k] for k in ("tactile_norm", "tactile_proj_in", "tactile_proj_out", "tactile_event_head")}
    p = jax.tree.map(lambda a: jnp.asarray(a, jnp.float32), p)

    @jax.jit
    def fwd(t):
        mu = t.mean(-1, keepdims=True); var = ((t - mu) ** 2).mean(-1, keepdims=True)
        t = (t - mu) * jax.lax.rsqrt(var + 1e-6) * p["tactile_norm"]["scale"] + p["tactile_norm"]["bias"]
        t = t @ p["tactile_proj_in"]["kernel"] + p["tactile_proj_in"]["bias"]
        t = jax.nn.gelu(t, approximate=True) @ p["tactile_proj_out"]["kernel"] + p["tactile_proj_out"]["bias"]
        pooled = t.mean(1)
        pooled = pooled * jax.lax.rsqrt(jnp.sum(pooled ** 2, -1, keepdims=True) + 1e-6)
        return (pooled @ p["tactile_event_head"]["kernel"] + p["tactile_event_head"]["bias"])[:, 0] / temp

    out = [np.asarray(fwd(jnp.asarray(tokens[i:i + 512]))) for i in range(0, len(tokens), 512)]
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = {}
    for task in a.tasks:
        ds, ev, ck, posw = TASKS[task]
        d = pathlib.Path(a.root) / "lerobot/openvitac" / ds / "tactile"
        y_all = np.load(d / f"event_{ev}.npy")
        fi = np.load(d / "frame_info.npz")
        known = y_all >= 0
        idx = np.where(known)[0]
        mm = np.load(d / "anytouch2_checkpoint-4frames.npy", mmap_mode="r")
        tok = np.concatenate([at2.select_tokens(mm[idx[i:i + 1024]], "cls_pool2") for i in range(0, len(idx), 1024)])
        tok = tok.reshape(len(idx), -1, tok.shape[-1]).astype(np.float32)  # [n, 18, 768]
        y = (y_all[idx] > 0.5).astype(np.float32)
        groups = fi["seed"][idx]
        feat = np.concatenate([tok[:, :9].mean(1), tok[:, 9:].mean(1)], -1)  # per-sensor mean -> [n, 1536]
        s_probe = probe(feat, y, groups)
        r = {"frames_known": int(len(y)), "positives": int(y.sum()), "pos_rate": float(y.mean()),
             "rollouts": int(len(np.unique(groups))),
             "probe_auroc": auroc(s_probe, y), "probe_ap": avg_precision(s_probe, y)}
        ckpt = pathlib.Path(a.ckpt_root) / ck / "4999/params"
        if ckpt.exists():
            s_head = head_scores(ckpt, tok)
            r.update(head_auroc=auroc(s_head, y), head_ap=avg_precision(s_head, y),
                     head_logit_pos=float(np.median(s_head[y == 1])), head_logit_neg=float(np.median(s_head[y == 0])))
        rows[task] = r
        print(task, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
