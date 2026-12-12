"""Per task and phase: router weight and test-time influence of each sense, success vs fail (OPENPI_MOE_TRACE).

Phases from the trajectory (EE height by forward kinematics, gripper width):
  approach : before the grasp
  grasp    : grasp step -5 .. +15
  carry    : after the grasp until the EE has come down half way from its carry peak to its final height
  contact  : the rest (USB: on the slot / inserting, gear: onto the shaft / turning, chip: placing)
USB's gripper width does not show the grasp (thin plug): its grasp is the lowest EE point in the first 100 steps.

Usage: python phase_senses.py <trace_dir> <out.json>
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import make_weight_clips as M  # noqa: E402
from analyze_sense import fk  # noqa: E402

PHASES = ["approach", "grasp", "carry", "contact"]
TASKS = {"insert_USB": M.MODELS["insert_USB"], "gear_assembly": M.MODELS["gear_assembly"],
         "grasp_chip": M.MODELS["grasp_chip"], "empty_can_selection": M.MODELS["empty_can_selection"]}


def phases(task, st):
    n = len(st)
    z = np.array([fk(q)[2] for q in st[:, :7]])
    if task == "insert_USB":
        g = int(np.argmin(z[:100]))
    else:
        # first close after the gripper has opened (can starts half closed)
        wmax = st[:50, 7].max()
        o = int(np.argmax(st[:, 7] >= wmax - 1e-3))
        closed = st[o:, 7] < wmax - 0.005
        g = o + int(np.argmax(closed)) if closed.any() else n
    lab = np.array(["approach"] * n, dtype=object)
    lab[max(0, g - 5):min(n, g + 15)] = "grasp"
    if g + 15 < n:
        peak = g + 15 + int(np.argmax(z[g + 15:]))
        zend = z[peak:].min()
        half = (z[peak] + zend) / 2
        below = np.where(z[peak:] < half)[0]
        c = peak + int(below[0]) if len(below) else n
        lab[g + 15:c] = "carry"
        lab[c:] = "contact"
    return lab


def compute(task, tag, tdir):
    """{"episodes": .., "<phase>/<success|fail>": {calls, weight, influence, influence_share}} for one model."""
    recs = [json.loads(x) for x in (pathlib.Path(tdir) / f"trace_{tag}.jsonl").read_text().splitlines() if x.strip()]
    eps = M.episodes(task, tag, recs)
    rows = []
    for s, (ok, v, n, calls) in eps.items():
        npz = next(M.eval_dir(task, tag).rglob(f"trajectories/{s}_*.npz"))
        lab = phases(task, np.load(npz)["state"])
        for i, c in enumerate(calls):
            rows.append((ok, lab[min(n - 1, int(i / len(calls) * n))], np.array(c["w"]), np.array(c["influence"])))
    r = {"episodes": {"success": sum(e[0] for e in eps.values()), "fail": sum(not e[0] for e in eps.values())}}
    for ph in PHASES:
        for ok in (True, False):
            sel = [x for x in rows if x[0] == ok and x[1] == ph]
            if not sel:
                continue
            w = np.mean([x[2] for x in sel], 0)
            inf = np.mean([x[3] for x in sel], 0)
            r[f"{ph}/{'success' if ok else 'fail'}"] = {
                "calls": len(sel), "weight": np.round(w, 3).tolist(), "influence": np.round(inf, 4).tolist(),
                "influence_share": np.round(inf / inf.sum(), 3).tolist()}
    return r


def main():
    tdir, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    res = {task: compute(task, tag, tdir) for task, tag in TASKS.items()}
    out.write_text(json.dumps(res, indent=1))
    for task, r in res.items():
        print(f"== {task} {r['episodes']}   [top, gripper, touch]")
        for k, v in r.items():
            if k != "episodes":
                print(f"  {k:18s} n={v['calls']:4d} w {v['weight']} infl {v['influence']} share {v['influence_share']}")


if __name__ == "__main__":
    main()
