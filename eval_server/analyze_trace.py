"""Test-time sense indicators (trace_<tag>.jsonl from OPENPI_MOE_TRACE) joined with the episodes they belong to.

Per policy call the trace has: influence[s] = RMS change of the 50-step action chunk (normalized units) when sense s
is removed (same noise), p = router softmax, w = top-2 weights, vel = |expert velocity| added to the action.
Episodes: trajectory npz (end time = file mtime, gripper width per step) + duration from log.log / summary.json.
Each call is placed at a step of its episode by its share of the episode's wall time, then labelled with the phase:
before grasp (gripper open) / holding (closed).

Usage: python analyze_trace.py <tag> [<tag> ...]   -> analysis/trace_<tag>.json + .png
"""
import collections
import glob
import json
import os
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

L = pathlib.Path(__file__).parent
R = pathlib.Path("/workspace/OpenViTac/eval_result/openpi")
OUT = pathlib.Path("/workspace/openpi_data/analysis")
NAMES = {"base_0_rgb": "top view", "left_wrist_0_rgb": "gripper view", "tactile": "touch"}
CLOSED = {"insert_USB": 0.003, "gear_assembly": 0.012, "grasp_chip": 0.03, "empty_can_selection": 0.03}


def episodes(tag):
    task = next(t for t in CLOSED if t in tag)
    eps = []
    for d in [x for x in (R / task / tag, R / task / f"deploy_{tag}") if x.exists()]:  # exact: not the -5k dirs
        d = pathlib.Path(d)
        dur = {}
        for lp in d.rglob("log.log"):
            for s, t in re.findall(r"Seed (\d+) (?:success|failed) after ([\d.]+) s", lp.read_text(errors="ignore")):
                dur[int(s)] = float(t)
        for sp in d.rglob("summary.json"):
            for s, v in json.loads(sp.read_text())["seeds"].items():
                ok = [t for t in v.get("tries", []) if t.get("status") == "ok"]
                if ok:
                    dur[int(s)] = ok[-1]["wall_s"]
        for f in d.rglob("trajectories/*.npz"):
            seed, res = f.stem.split("_")[:2]
            if int(seed) in dur:
                end = os.path.getmtime(f)
                eps.append({"seed": int(seed), "ok": res == "success", "start": end - dur[int(seed)], "end": end,
                            "grip": np.load(f)["state"][:, 7]})
    return task, eps


def main(tag):
    tp = L / f"trace_{tag}.jsonl"
    recs = [json.loads(x) for x in tp.read_text().splitlines() if x.strip()]
    task, eps = episodes(tag)
    senses = [NAMES.get(s, s) for s in recs[0]["senses"]]
    rows = []
    for e in eps:
        calls = [r for r in recs if e["start"] <= r["time"] <= e["end"]]
        if len(calls) < 3:
            continue
        n = len(e["grip"])
        closed = e["grip"] < e["grip"][0] - 0.005  # closed by >5 mm from the open width
        grasp = int(np.argmax(closed)) if closed.any() else n
        for i, r in enumerate(calls):
            step = min(n - 1, int(round(i / len(calls) * n)))
            rows.append({"seed": e["seed"], "ok": e["ok"], "frac": i / len(calls), "step": step,
                         "phase": "holding" if step >= grasp else "before grasp",
                         **{k: r[k] for k in ("influence", "first_step_influence", "p", "w", "vel")}})
    if not rows:
        print(tag, "no calls matched", len(recs), "calls", len(eps), "episodes")
        return
    summary = {"tag": tag, "senses": senses, "episodes": len({r["seed"] for r in rows}), "calls": len(rows), "groups": {}}
    for key in [("all", lambda r: True)] + [(f"{ph} / {'success' if ok else 'fail'}", (lambda ph, ok: lambda r: r["phase"] == ph and r["ok"] == ok)(ph, ok))
                                             for ph in ("before grasp", "holding") for ok in (True, False)]:
        sel = [r for r in rows if key[1](r)]
        if sel:
            summary["groups"][key[0]] = {"n_calls": len(sel), **{
                m: dict(zip(senses, np.round(np.mean([r[m] for r in sel], axis=0), 4).tolist())) for m in ("influence", "p", "w")}}
    OUT.mkdir(exist_ok=True)
    (OUT / f"trace_{tag}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    # timeline: influence of each sense over normalized episode time, success vs fail
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    bins = np.linspace(0, max(r["step"] for r in rows) + 1, 11)  # absolute steps: success / fail episodes end at different times
    for ax, ok in zip(axes, (True, False)):
        sel = [r for r in rows if r["ok"] == ok]
        for j, s in enumerate(senses):
            ys = [np.mean([r["influence"][j] for r in sel if lo <= r["step"] < hi]) if any(lo <= r["step"] < hi for r in sel) else np.nan
                  for lo, hi in zip(bins[:-1], bins[1:])]
            ax.plot((bins[:-1] + bins[1:]) / 2, ys, marker="o", label=s)
        ax.set_title(f"{'success' if ok else 'fail'} episodes ({len({r['seed'] for r in sel})})")
        ax.set_xlabel("episode step")
    axes[0].set_ylabel("action change when sense removed")
    axes[0].legend()
    fig.suptitle(tag)
    fig.tight_layout()
    fig.savefig(OUT / f"trace_{tag}.png", dpi=120)


if __name__ == "__main__":
    for t in sys.argv[1:]:
        main(t)
