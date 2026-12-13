"""Analysis of every no-dropout MoE model as it is evaluated (run periodically by run_auto_report.sh).

Per model with a test-time trace (OPENPI_MOE_TRACE), into <out>/<tag>/:
  report.json   success rate, failure modes (USB/gear final-state diagnostics), sense use by phase (success vs fail),
                USB: sense use while the plug is pressed on the slot
  clips/        one success and one fail rollout with per-frame sense weights (made once each), uploaded to HF
And <out>/auto_report.md: all models in one table set. Usage: python auto_report.py <trace_dir> <out_dir>
"""
import collections
import json
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import make_weight_clips as M  # noqa: E402
import phase_senses as P  # noqa: E402
from analyze_sense import features, fk  # noqa: E402

HF_REPO = "yrpark/openvitac-presentation-videos"
TASKS = ("insert_USB", "gear_assembly", "grasp_chip", "empty_can_selection")


def task_of(tag):
    return next(t for t in TASKS if t in tag)


def outcomes(task, tag):
    d = M.eval_dir(task, tag)
    res = {}
    for lp in d.rglob("log.log"):
        res |= {int(s): r == "success" for s, r in re.findall(r"Seed (\d+) (success|failed)", lp.read_text(errors="ignore"))}
    for sp in d.rglob("summary.json"):
        res |= {int(s): v["result"] == "success" for s, v in json.loads(sp.read_text())["seeds"].items() if v.get("result") in ("success", "fail")}
    return res


def failure_modes(task, tag):
    if task not in ("insert_USB", "gear_assembly"):
        return {}
    d = M.eval_dir(task, tag)
    meta = {}
    for f in d.rglob("metadata.json"):
        meta |= json.loads(f.read_text())
    modes = collections.Counter()
    for f in d.rglob("trajectories/*.npz"):
        seed, res = f.stem.split("_")[:2]
        if seed in meta and res != "success":
            modes[features(task, False, np.load(f), meta[seed])["mode"]] += 1
    return dict(modes)


def usb_pressing(tag, tdir):
    """Sense use while the plug is held 5-30 mm above the inserted height and pushed down, success vs fail."""
    task = "insert_USB"
    recs = [json.loads(x) for x in (tdir / f"trace_{tag}.jsonl").read_text().splitlines() if x.strip()]
    eps = M.episodes(task, tag, recs)
    data = {}
    for s, (ok, v, n, calls) in eps.items():
        st = np.load(next(M.eval_dir(task, tag).rglob(f"trajectories/{s}_*.npz")))
        ez = np.array([fk(q)[2] for q in st["state"][:, :7]])
        az = np.array([fk(q)[2] for q in st["action"][:, :7]])
        data[s] = (ok, n, calls, ez, az)
    if not any(d[0] for d in data.values()):
        return {}
    zins = np.median([d[3][-1] for d in data.values() if d[0]])
    out = {}
    for ok in (True, False):
        W, I, steps = [], [], []
        for s, (o, n, calls, ez, az) in data.items():
            if o != ok:
                continue
            top = int(np.argmax(ez[60:])) + 60
            h = (ez - zins) * 1000
            push = (np.arange(n) > top) & (h > 5) & (h < 30) & ((az - ez) * 1000 < -0.2)
            step = np.minimum(n - 1, (np.arange(len(calls)) / len(calls) * n).astype(int))
            k = push[step]
            steps.append(int(push.sum()))
            W += [c["w"] for c, kk in zip(calls, k) if kk]
            I += [c["influence"] for c, kk in zip(calls, k) if kk]
        if W:
            out["success" if ok else "fail"] = {"episodes": len(steps), "mean_push_steps": float(np.mean(steps)),
                                                "weight": np.round(np.mean(W, 0), 3).tolist(),
                                                "influence": np.round(np.mean(I, 0), 4).tolist()}
    return out


def clips(task, tag, tdir, odir):
    recs = [json.loads(x) for x in (tdir / f"trace_{tag}.jsonl").read_text().splitlines() if x.strip()]
    eps = M.episodes(task, tag, recs)
    made = []
    for want in (True, False):
        if list(odir.glob(f"{'success' if want else 'fail'}_seed*.mp4")):
            continue
        pick = next(((s, e) for s, e in sorted(eps.items()) if e[0] == want), None)
        if pick is None:
            continue
        s, (ok, video, n, calls) = pick
        dst = odir / f"{'success' if ok else 'fail'}_seed{s}.mp4"
        M.render(task, tag, s, ok, video, calls, dst)
        made.append(dst)
    if made:
        try:
            from huggingface_hub import HfApi
            for f in made:
                HfApi().upload_file(path_or_fileobj=str(f), path_in_repo=f"sense_weights/{tag}/{f.name}", repo_id=HF_REPO,
                                    repo_type="dataset", commit_message=f"sense-weight rollout {tag} {f.stem}")
        except Exception as e:  # noqa: BLE001
            print("upload failed:", e)
    return [f.name for f in made]


def main():
    tdir, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    md = ["# MoE (no dropout) — automatic analysis", "",
          "Columns: [top view, gripper view, touch]. influence = action change when that sense is removed (same noise).", ""]
    for tf in sorted(f for f in tdir.glob("trace_*.jsonl") if "_sense_nodrop" in f.name or "_touchmoe" in f.name):
        tag = tf.stem[len("trace_"):]
        task = task_of(tag)
        odir = out / tag
        (odir / "clips").mkdir(parents=True, exist_ok=True)
        res = outcomes(task, tag)
        rep = {"tag": tag, "task": task, "success": sum(res.values()), "episodes": len(res),
               "failure_modes": failure_modes(task, tag)}
        try:
            rep["phases"] = P.compute(task, tag, tdir)
            if task == "insert_USB":
                rep["usb_pressing"] = usb_pressing(tag, tdir)
            rep["new_clips"] = clips(task, tag, tdir, odir / "clips")
        except Exception as e:  # noqa: BLE001  (e.g. no traced episode finished yet)
            rep["error"] = f"{type(e).__name__}: {e}"
        (odir / "report.json").write_text(json.dumps(rep, indent=1))
        n = rep["episodes"]
        md += [f"## {tag}", f"- success {rep['success']}/{n} ({100 * rep['success'] / max(n, 1):.0f}%)",
               f"- failure modes: {rep['failure_modes'] or '-'}"]
        ph = rep.get("phases", {})
        if ph:
            md += [f"- traced episodes: {ph['episodes']}", "", "| phase | weight | influence | influence share |", "|---|---|---|---|"]
            md += [f"| {k} | {v['weight']} | {v['influence']} | {v['influence_share']} |" for k, v in ph.items() if k != "episodes"]
        if rep.get("usb_pressing"):
            md += ["", "USB pressing on the slot:", ""]
            md += [f"- {k}: {v}" for k, v in rep["usb_pressing"].items()]
        if "error" in rep:
            md.append(f"- analysis pending: {rep['error']}")
        md.append("")
    (out / "auto_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
