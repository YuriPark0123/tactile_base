"""Fit the touch-based contact detector that gates contact-only training augmentations (vision view dropout).

A logistic regression on the frozen AnyTouch2 tokens the policy receives (cls_pool2, per-sensor mean -> 2 x 768), trained
on the DAgger frames whose v2 contact-state label is known: positive = the label's contact classes (default: every class
but 0, i.e. held / touching), negative = class 0 (not held / free). The detector only reads touch, so the gate is defined
for every frame of every dataset (demos have no labels) and the policy input transform computes it on the fly from the
same features (OpenViTacInputs.contact_probe). Reports the held-out (rollout-grouped 5-fold) AUROC and the positive rate.

    uv run scripts/fit_contact_probe.py --dataset <.../lerobot/openvitac/<task>_dagger_gelsight> --label v2_state \
        --out src/openpi/tactile/contact_probes/<task>.npz
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from diag_event_head import auroc, probe  # noqa: E402

from openpi.tactile import anytouch2 as at2  # noqa: E402


def features(compact: np.ndarray) -> np.ndarray:
    """[..., 2, N_COMPACT, D] AnyTouch2 cache rows -> [..., 2*D] per-sensor mean of the cls_pool2 tokens."""
    tok = at2.select_tokens(compact, "cls_pool2")  # [..., 2, 9, D]
    return tok.mean(axis=-2).reshape(*tok.shape[:-3], -1).astype(np.float32)


def fit(x, y, l2=1e-2, steps=400, lr=0.5):
    import jax
    import jax.numpy as jnp

    wpos = (1 - y).sum() / max(y.sum(), 1)
    sw = jnp.where(y == 1, wpos, 1.0)
    x, y = jnp.asarray(x), jnp.asarray(y)

    def loss(p):
        z = x @ p["w"] + p["b"]
        return jnp.sum(sw * (y * jax.nn.softplus(-z) + (1 - y) * jax.nn.softplus(z))) / jnp.sum(sw) + l2 * jnp.sum(p["w"] ** 2)

    p = {"w": jnp.zeros(x.shape[1]), "b": jnp.zeros(())}
    g = jax.jit(jax.grad(loss))
    v = jax.tree.map(jnp.zeros_like, p)
    for _ in range(steps):
        look = jax.tree.map(lambda a, b: a + 0.9 * b, p, v)
        gr = g(look)
        v = jax.tree.map(lambda b, d: 0.9 * b - lr * d, v, gr)
        p = jax.tree.map(lambda a, b: a + b, p, v)
    return np.asarray(p["w"], np.float32), float(p["b"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--contact-classes", type=int, nargs="*", default=None, help="default: all classes > 0")
    ap.add_argument("--max-frames", type=int, default=20000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tac = pathlib.Path(a.dataset) / "tactile"
    lab = np.load(tac / f"event_{a.label}.npy")
    fi = np.load(tac / "frame_info.npz")
    idx = np.where(lab >= 0)[0]
    rng = np.random.default_rng(0)
    if len(idx) > a.max_frames:
        idx = np.sort(rng.choice(idx, a.max_frames, replace=False))
    cls = np.round(lab[idx]).astype(int)
    pos = set(a.contact_classes) if a.contact_classes else set(range(1, cls.max() + 1))
    y = np.isin(cls, list(pos)).astype(np.float32)
    mm = np.load(tac / "anytouch2_checkpoint-4frames.npy", mmap_mode="r")
    x = np.concatenate([features(np.asarray(mm[idx[i:i + 2048]])) for i in range(0, len(idx), 2048)])
    groups = fi["seed"][idx]
    s = probe(x, y, groups)
    print(f"{a.dataset}: frames {len(y)}, contact rate {y.mean():.3f}, held-out AUROC {auroc(s, y):.3f}, "
          f"acc@0 {((s > 0) == (y > 0.5)).mean():.3f}", flush=True)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    w, b = fit((x - mu) / sd, y)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, mu=mu, sd=sd, w=w, b=np.float32(b), auroc=np.float32(auroc(s, y)), label=a.label,
             contact_classes=np.array(sorted(pos)))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
