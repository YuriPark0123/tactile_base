"""How much does each sense contribute to the action? Exact Shapley values over the policy's inputs (docs/moe.md).

Senses: top camera, gripper camera, touch (vision-only models: the cameras). For every subset S of the senses the trained policy is run with only S in its input, on the same frames, flow
noise and flow time, giving its action error err(S) against the expert action. The contribution of a sense is the
average reduction of err when it is added, over all orders of adding senses (Shapley value). Contributions add up
exactly to err(no sense) - err(all senses); a negative one means the sense makes the action worse.

Also reported per sense: delta_action = mean |a(all) - a(without it)| of the sampled action chunk (normalized units), and
the router weight. Intervals: 95% bootstrap over episodes.

Only for models trained with sense dropout (`*_sense` configs): other policies never saw missing inputs, so err(S) would
measure how badly they handle them. The default frames come from the training data: good for comparing contact states,
not a measure of performance. --repo takes another converted dataset (rollouts not trained on).

    uv run scripts/sense_contribution.py --config openvtla_gear_assembly_dagger_sel_sense --ckpt <.../4999> --out contrib
    -> contrib.json, contrib.png (contribution per contact state); --episode N adds contrib_ep<N>.png (over time)
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import pathlib

import numpy as np

NAMES = {"base_0_rgb": "top camera", "left_wrist_0_rgb": "gripper camera", "tactile": "touch"}
COLORS = {"top camera": "#2f6fb7", "gripper camera": "#2a9d8f", "touch": "#d9542b"}


def shapley(err: np.ndarray, subsets: np.ndarray) -> np.ndarray:
    """err [2^n, N], subsets [2^n, n] bool -> contributions [n, N]; sum over n == err(none) - err(all)."""
    n = subsets.shape[1]
    index = {tuple(s): i for i, s in enumerate(subsets.tolist())}
    phi = np.zeros((n, err.shape[1]))
    for s, i in index.items():
        for j in range(n):
            if not s[j]:
                k = sum(s)
                with_j = index[(*s[:j], True, *s[j + 1 :])]
                phi[j] += math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) * (err[i] - err[with_j])
    return phi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True, help="checkpoint step dir (with params/ and assets/)")
    ap.add_argument("--repo", default=None, help="dataset to measure on (default: the config's DAgger dataset)")
    ap.add_argument("--label", default=None, help="event_<label>.npy grouping the frames (default: the task's v2 label)")
    ap.add_argument("--per-class", type=int, default=128)
    ap.add_argument("--episode", type=int, default=None, help="also measure this episode over time")
    ap.add_argument("--stride", type=int, default=5, help="frame stride of --episode")
    ap.add_argument("--noise", type=int, default=8, help="flow noise/time draws per frame")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="contrib")
    a = ap.parse_args()

    from flax import nnx
    import jax
    import jax.numpy as jnp
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from openpi.models import model as _model
    from openpi.models import tactile_moe as _moe
    from openpi.training import checkpoints as _checkpoints
    from openpi.training import config as _config
    from openpi.training import data_loader as _dl

    cfg = _config.get_config(a.config)
    if not cfg.model.tactile_moe_per_sense:
        raise SystemExit(f"{a.config} is not a per-sense model")
    if cfg.model.sense_drop_prob == 0:
        print("WARNING: trained without sense dropout; contributions are not meaningful")
    task = next(t for t in _config.DAGGER_TASKS if f"_{t}_" in a.config)
    data_cfg = cfg.data if a.repo is None else dataclasses.replace(cfg.data, repo_ids=(cfg.data.repo_ids[0], a.repo))
    data_config = data_cfg.create(cfg.assets_dirs, cfg.model)
    ckpt = pathlib.Path(a.ckpt)
    data_config = dataclasses.replace(
        data_config, norm_stats=_checkpoints.load_norm_stats(ckpt / "assets", data_config.asset_id))
    repo = data_config.repo_ids[1]
    raw = _dl._create_lerobot_dataset(repo, data_config, cfg.model.action_horizon)  # noqa: SLF001
    ds = _dl.transform_dataset(_dl.TransformedDataset(raw, [_dl._SetDatasetIndex(1)]), data_config)  # noqa: SLF001
    lengths = [json.loads(line)["length"] for line in (HF_LEROBOT_HOME / repo / "meta" / "episodes.jsonl").read_text().splitlines()]
    start = np.concatenate([[0], np.cumsum(lengths)])
    episode_of = np.repeat(np.arange(len(lengths)), lengths)

    tac = HF_LEROBOT_HOME / repo / "tactile"
    label = a.label or _config._V2[task][1]  # noqa: SLF001
    y, states = np.zeros(len(episode_of), int), ["all frames"]
    if (tac / f"event_{label}.npy").exists():
        y = np.load(tac / f"event_{label}.npy").astype(int)
        f = tac / "event_v2_classes.json"
        states = (json.loads(f.read_text()).get(label[3:]) if f.exists() else None) or [str(c) for c in range(y.max() + 1)]

    gates: list[np.ndarray] = []
    _moe.GATE_HOOK = lambda w: gates.append(np.asarray(w, np.float32).mean(1))
    model = cfg.model.load(_model.restore_params(ckpt / "params", dtype=jnp.float32))
    keys = model.senses()
    names = [NAMES[k] for k in keys]
    subsets = np.array(list(itertools.product([False, True], repeat=len(keys))))
    graphdef, state = nnx.split(model)
    merge = lambda st: nnx.merge(graphdef, st)  # noqa: E731

    @jax.jit
    def error(st, obs, act, keep, rng):
        m = merge(st)
        b = act.shape[0]
        return jnp.mean(m.compute_loss(rng, m.keep_senses(obs, jnp.broadcast_to(keep, (b, len(keys)))), act), axis=-1)

    @jax.jit
    def sample(st, obs, keep, noise):
        m = merge(st)
        o = m.keep_senses(obs, jnp.broadcast_to(keep, (noise.shape[0], len(keys))))
        return m.sample_actions(jax.random.key(0), o, noise=noise)[..., :8]

    def measure(idx):
        """-> err [2^n, N], delta_action [n, N], router weight [n, N]."""
        errs, deltas, weights = [], [], []
        for s in range(0, len(idx), a.batch):
            part = idx[s : s + a.batch]
            full = np.concatenate([part, np.repeat(part[-1:], a.batch - len(part))])  # constant batch shape for jit
            items = jax.tree.map(lambda *x: np.stack(x), *[ds[int(i)] for i in full])
            act = jnp.asarray(items.pop("actions"), jnp.float32)
            obs = _model.Observation.from_dict(items)
            rngs = [jax.random.key(a.seed * 100_003 + s * 101 + k) for k in range(a.noise)]
            errs.append(np.stack([np.mean([np.asarray(error(state, obs, act, jnp.asarray(u), r)) for r in rngs], 0)
                                  for u in subsets])[:, : len(part)])
            noise = jax.random.normal(rngs[0], act.shape)
            jax.effects_barrier()
            gates.clear()
            ref = np.asarray(sample(state, obs, jnp.ones(len(keys), bool), noise))
            jax.effects_barrier()
            weights.append(np.mean(gates, 0).T[:, : len(part)])
            deltas.append(np.stack([
                np.abs(np.asarray(sample(state, obs, jnp.asarray(np.arange(len(keys)) != j), noise)) - ref).mean((1, 2))
                for j in range(len(keys))])[:, : len(part)])
        return tuple(np.concatenate(x, axis=1) for x in (errs, deltas, weights))

    rng = np.random.default_rng(a.seed)
    report = {}
    for c, name in enumerate(states):
        pool = np.where(y == c)[0]
        if len(pool) == 0:
            continue
        idx = np.sort(rng.choice(pool, size=min(a.per_class, len(pool)), replace=False))
        err, delta, weight = measure(idx)
        phi = shapley(err, subsets)
        ep = episode_of[idx]
        groups = [np.where(ep == e)[0] for e in np.unique(ep)]
        boot = np.array([phi[:, np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])].mean(1)
                         for _ in range(1000)])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        report[name] = {
            "frames": len(idx), "episodes": len(groups), "error_no_sense": float(err[0].mean()),
            "error_all_senses": float(err[-1].mean()),
            "senses": {n: {"contribution": float(phi[j].mean()), "ci95": [float(lo[j]), float(hi[j])],
                           "delta_action": float(delta[j].mean()), "router_weight": float(weight[j].mean())}
                       for j, n in enumerate(names)}}
        print(f"\n{name}: {len(idx)} frames, {len(groups)} episodes, action error {err[0].mean():.4f} (no sense) -> "
              f"{err[-1].mean():.4f} (all)")
        for n, r in report[name]["senses"].items():
            print(f"  {n:15s} contribution {r['contribution']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]   "
                  f"delta action {r['delta_action']:.4f}   router {r['router_weight']:.2f}", flush=True)
    out = pathlib.Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(
        {"config": a.config, "ckpt": str(ckpt), "repo": repo, "label": label, "states": report}, indent=1))

    fig, ax = plt.subplots(figsize=(2.2 + 1.9 * len(report), 4.2))
    width = 0.8 / len(names)
    for j, n in enumerate(names):
        r = [v["senses"][n] for v in report.values()]
        m = np.array([x["contribution"] for x in r])
        e = np.abs(np.array([x["ci95"] for x in r]).T - m)
        ax.bar(np.arange(len(r)) + (j - (len(names) - 1) / 2) * width, m, width, yerr=e, color=COLORS[n], label=n, capsize=2)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(range(len(report)), [k.replace("_", " ") for k in report])
    ax.set_ylabel("contribution\n(reduction of action error)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=len(names), loc="upper center", bbox_to_anchor=(0.5, 1.14))
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")

    if a.episode is not None:
        idx = np.arange(start[a.episode], start[a.episode + 1], a.stride)
        phi = shapley(measure(idx)[0], subsets)
        t = idx - start[a.episode]
        fig, ax = plt.subplots(figsize=(10, 3.6))
        for j, n in enumerate(names):
            ax.plot(t, np.convolve(np.pad(phi[j], 2, mode="edge"), np.ones(5) / 5, "valid"), color=COLORS[n], label=n)
        for b in np.where(np.diff(y[idx]) != 0)[0]:
            ax.axvline((t[b] + t[b + 1]) / 2, color="#bbb", lw=0.8, ls="--")
        ax.axhline(0, color="#333", lw=0.8)
        ax.set_xlabel(f"frame of episode {a.episode} (dashed: contact state changes)")
        ax.set_ylabel("contribution")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, ncol=len(names))
        fig.savefig(f"{out.with_suffix('')}_ep{a.episode}.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
