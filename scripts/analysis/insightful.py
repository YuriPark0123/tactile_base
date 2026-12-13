"""Pick insightful episodes of every +5k no-dropout MoE model, make clips + key-frame captures, upload, list them.

Picks per model (decisive phase: USB/gear/chip = contact, can = carry):
  success_max_touch   success with the highest touch-expert weight in the decisive phase
  fail_min_touch      failure with the lowest touch-expert weight in the decisive phase
  fail_<mode>         one failure per failure mode (USB/gear diagnostics); chip/can: every failure (max 3)
  success_max_top     success with the highest top-view influence share in the decisive phase
Already processed (model, seed) pairs are skipped, so it can run every 30 min while evaluation goes on.

Out: <out>/<tag>/ captures, <out>/insightful_index.json, <out>/insightful.md (slide placement + what to say).
Uploads to HF <repo>/insightful_5k/<task>/: the weight clip and the 2x2 capture sheet.
Usage: python insightful.py <trace_dir> <out_dir>
"""
import json
import pathlib
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import make_weight_clips as M  # noqa: E402
from analyze_sense import features  # noqa: E402
from auto_report import HF_REPO, task_of  # noqa: E402
from phase_senses import phases  # noqa: E402

DECISIVE = {"insert_USB": "contact", "gear_assembly": "contact", "grasp_chip": "contact", "empty_can_selection": "carry"}
SLIDE = {"insert_USB": "t_usb (USB 성공 vs 실패)", "gear_assembly": "t_gear (gear 성공 vs 실패)",
         "grasp_chip": "t_chip (chip 성공 vs 실패)", "empty_can_selection": "t_can (can 성공 vs 실패)"}
CLIPS = pathlib.Path("/workspace/openpi_data/analysis/auto")
HERE = pathlib.Path(__file__).parent


def per_episode(task, tag, tdir):
    recs = [json.loads(x) for x in (tdir / f"trace_{tag}.jsonl").read_text().splitlines() if x.strip()]
    eps = M.episodes(task, tag, recs)
    meta = {}
    for f in M.eval_dir(task, tag).rglob("metadata.json"):
        meta |= json.loads(f.read_text())
    rows = {}
    for s, (ok, _v, n, calls) in eps.items():
        npz = next(M.eval_dir(task, tag).rglob(f"trajectories/{s}_*.npz"))
        d = np.load(npz)
        lab = phases(task, d["state"])
        cl = [lab[min(n - 1, int(i / len(calls) * n))] for i in range(len(calls))]
        sel = [i for i, x in enumerate(cl) if x == DECISIVE[task]]
        if not sel:
            continue
        w = np.array([calls[i]["w"] for i in sel]).mean(0)
        inf = np.array([calls[i]["influence"] for i in sel]).mean(0)
        mode = None
        if not ok and task in ("insert_USB", "gear_assembly") and str(s) in meta:
            mode = features(task, False, d, meta[str(s)])["mode"]
        rows[s] = {"ok": ok, "touch_w": float(w[2]), "share": (inf / inf.sum()).tolist(), "mode": mode}
    return rows


def picks(task, rows):
    S = {s: r for s, r in rows.items() if r["ok"]}
    F = {s: r for s, r in rows.items() if not r["ok"]}
    out = []
    if S:
        s = max(S, key=lambda k: S[k]["touch_w"])
        out.append((s, "success_max_touch", f"성공 중 {DECISIVE[task]} 구간 촉각 weight 최대 ({S[s]['touch_w']:.3f})"))
        s = max(S, key=lambda k: S[k]["share"][0])
        out.append((s, "success_max_top", f"성공 중 {DECISIVE[task]} 구간 top view 영향 비율 최대 ({S[s]['share'][0]:.0%})"))
    if F:
        s = min(F, key=lambda k: F[k]["touch_w"])
        out.append((s, "fail_min_touch", f"실패 중 {DECISIVE[task]} 구간 촉각 weight 최소 ({F[s]['touch_w']:.3f})"))
        modes = {}
        for s in sorted(F):
            modes.setdefault(F[s]["mode"] or f"fail{len(modes)}", s)
        for m, s in list(modes.items())[:3]:
            out.append((s, f"fail_{m}", f"실패 유형: {m if F[s]['mode'] else '실패'} (촉각 weight {F[s]['touch_w']:.3f})"))
    seen, uniq = set(), []
    for x in out:
        if x[0] not in seen:
            seen.add(x[0])
            uniq.append(x)
    return uniq


def main():
    tdir, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    idx_p = out / "insightful_index.json"
    idx = json.loads(idx_p.read_text()) if idx_p.exists() else {}
    from huggingface_hub import HfApi
    api = HfApi()
    for tf in sorted(tdir.glob("trace_*_sense_nodrop-*-5k.jsonl")):
        tag = tf.stem[len("trace_"):]
        task = task_of(tag)
        try:
            rows = per_episode(task, tag, tdir)
        except Exception as e:  # noqa: BLE001
            print(tag, "skip:", e)
            continue
        for seed, why, reason in picks(task, rows):
            key = f"{tag}/{seed}"
            if key in idx:
                continue
            r = subprocess.run([sys.executable, str(HERE / "make_captures.py"), str(tdir), str(out / tag), task, tag, str(seed)],
                               capture_output=True, text=True)
            line = next((x for x in r.stdout.splitlines() if x.startswith("{")), None)
            if line is None:
                print(key, "capture failed:", r.stderr[-300:])
                continue
            info = json.loads(line)
            clip = CLIPS / tag / "clips" / pathlib.Path(info["clip"]).name
            sheet = out / tag / info["sheet"]
            for f in (clip, sheet):
                api.upload_file(path_or_fileobj=str(f), path_in_repo=f"insightful_5k/{task}/{f.name}", repo_id=HF_REPO,
                                repo_type="dataset", commit_message=f"insightful {task} {f.stem}")
            idx[key] = {"task": task, "seed": seed, "ok": info["ok"], "why": why, "reason": reason,
                        "video": f"insightful_5k/{task}/{clip.name}", "sheet": f"insightful_5k/{task}/{sheet.name}",
                        "moments": [{k: m[k] for k in ("label", "clip_time_s", "phase", "weight")} for m in info["moments"]]}
            idx_p.write_text(json.dumps(idx, indent=1, ensure_ascii=False))
            print("added", key, why)
    md = ["# 유의미한 에피소드 (+5k MoE) — 슬라이드에 넣을 영상", "",
          "weight = [top, gripper, touch] router weight. 시점은 영상(10 fps) 기준.", ""]
    for task in SLIDE:
        items = [v for v in idx.values() if v["task"] == task]
        if not items:
            continue
        md += [f"## {task} → 슬라이드 {SLIDE[task]}", ""]
        for v in items:
            mm = "; ".join(f"{m['label']} {m['clip_time_s']}s w={m['weight']}" for m in v["moments"])
            md.append(f"- **{v['video']}** (캡처 `{v['sheet']}`) — {v['reason']}. 장면: {mm}")
        md.append("")
    (out / "insightful.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
