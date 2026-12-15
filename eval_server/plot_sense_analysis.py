"""Figures for docs/sense_analysis.md: failure modes per model (paired seeds 10000-10049) and sense shares."""
import collections
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

A = pathlib.Path("/workspace/openpi_data/analysis")
OUT = pathlib.Path("/workspace/tactile_base/docs/figures")
C = ["#257de0", "#f47230", "#00b894"]
INK, INK2 = "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def failure_modes():
    E = json.loads((A / "episodes.json").read_text())
    modes = {"insert_USB": ["xy misaligned at slot", "aligned but not pushed in"],
             "gear_assembly": ["gear not on shaft", "on shaft, not rotated", "other"]}
    labels = {"xy misaligned at slot": "plug off the slot (>2 mm)", "aligned but not pushed in": "aligned, not pushed in",
              "gear not on shaft": "gear not on the shaft", "on shaft, not rotated": "on shaft, not turned",
              "other": "other"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    for ax, (task, ms) in zip(axes, modes.items()):
        names = [n for n in E[task] if not n.startswith("sense (")]  # main text: no _sense (dropout) model
        for i, name in enumerate(names):
            eps = E[task][name]
            cnt = collections.Counter(e["mode"] for e in eps.values() if not e["ok"])
            left = 0
            for j, m in enumerate(ms):
                k = cnt.get(m, 0) / len(eps) * 100
                if k:
                    ax.barh(i, k, left=left, color=C[j], edgecolor="white", linewidth=2, height=0.62,
                            label=labels[m] if i == 0 or not any(h.get_label() == labels[m] for h in ax.patches) else None)
                left += k
            ax.text(left + 1, i, f"{left:.0f}% fail (n={len(eps)})", va="center", color=INK2, fontsize=8)
        ax.set_yticks(range(len(names)), [{"dagger (5k)": "baseline: DAgger", "sense_nodrop (3k)": "MoE _sense_nodrop (+3k)"}.get(n, n) for n in names])
        ax.invert_yaxis()
        ax.set_xlim(0, 60)
        ax.set_xlabel("episodes failed, by final state (%)")
        ax.set_title(task, loc="left", color=INK, fontsize=10)
        h, l = ax.get_legend_handles_labels()
        seen = dict(zip(l, h))
        ax.legend(seen.values(), seen.keys(), frameon=False, fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(-0.05, -0.22))
    fig.suptitle("Failure modes, same seeds 10000-10049 (OpenViTac success diagnostics)", x=0.01, ha="left",
                 color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "sense_failure_modes.png", dpi=150)
    print("failure modes", names)


def shares():
    rows = []
    for f in sorted(pathlib.Path("/workspace/openpi_data/sense_contrib").glob("*/contribution/*.json")):
        d = json.loads(f.read_text())
        task = "USB" if "USB" in d["config"] else "gear"
        for st, v in d["states"].items():
            c = {s: max(0.0, x["contribution"]) for s, x in v["senses"].items()}
            tot = sum(c.values())
            rows.append((f"{task}: {st}", [c[s] / tot * 100 for s in ("top camera", "gripper camera", "touch")],
                         v["senses"]["touch"]["router_weight"]))
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for i, (name, sh, rw) in enumerate(rows):
        left = 0
        for j, x in enumerate(sh):
            ax.barh(i, x, left=left, color=C[j], edgecolor="white", linewidth=2, height=0.62,
                    label=["top view", "gripper view", "touch"][j] if i == 0 else None)
            if x >= 8:
                ax.text(left + x / 2, i, f"{x:.0f}", ha="center", va="center", color="white", fontsize=8)
            left += x
        ax.text(102, i, f"router weight on touch {rw:.2f}", va="center", color=INK2, fontsize=8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the action-error reduction (Shapley, %), training frames, _sense models")
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.13))
    fig.tight_layout()
    fig.savefig(OUT / "sense_shares.png", dpi=150)


failure_modes()
shares()
