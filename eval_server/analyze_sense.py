"""Per-episode failure analysis of the sense-MoE evaluations vs the plain DAgger baselines (same seeds).

Inputs per episode (OpenViTac eval_result): metadata.json success diagnostics, trajectories/<seed>_<res>.npz
(state = 7 Panda joints + gripper width), log.log. Outputs a JSON + markdown table under analysis/.
"""
import collections
import glob
import json
import pathlib
import re
import sys

import numpy as np

R = pathlib.Path("/workspace/OpenViTac/eval_result/openpi")
OUT = pathlib.Path("/workspace/openpi_data/analysis")
SEEDS = range(10000, 10050)

MODELS = {
    "insert_USB": {
        "dagger (5k)": "deploy_openvtla_insert_USB_dagger_r1",
        "sense (3k, drop)": "deploy_openvtla-insert_USB-dagger_sense-ftbest",
        "sense_nodrop (3k)": "deploy_openvtla-insert_USB-dagger_sense_nodrop-ftbest",
        "vision-only dagger": "deploy_pi05-vision-insert_USB-dagger-r1",
        "camera-drop (head)": "deploy_openvtla-insert_USB-dagger_vdrop_head-r1",
        "sense_nodrop (5k)": "deploy_openvtla-insert_USB-dagger_sense_nodrop-ftbest-5k",
    },
    "gear_assembly": {
        "dagger (5k)": "deploy_openvtla-gear_assembly-dagger_sel-r1",
        "sense (3k, drop)": "deploy_openvtla-gear_assembly-dagger_sel_sense-ftbest",
        "sense_nodrop (3k)": "deploy_openvtla-gear_assembly-dagger_sel_sense_nodrop-ftbest",
        "vision-only dagger": "deploy_pi05-vision-gear_assembly-dagger_sel-r1",
        "camera-drop (head)": "deploy_openvtla-gear_assembly-dagger_sel_vdrop_head-r1",
        "sense_nodrop (5k)": "deploy_openvtla-gear_assembly-dagger_sel_sense_nodrop-ftbest-5k",
        "sense (5k, drop)": "deploy_openvtla-gear_assembly-dagger_sel_sense-ftbest-5k",
    },
}

# Panda forward kinematics (modified DH), flange + hand offset; only relative motion is used
_DH = [(0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2),
       (-0.0825, 0.384, -np.pi / 2), (0, 0, np.pi / 2), (0.088, 0, np.pi / 2)]


def fk(q):
    T = np.eye(4)
    for (a, d, al), th in zip(_DH + [(0, 0.107 + 0.1034, 0)], list(q) + [0.0]):
        ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
        T = T @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])
    return T[:3, 3]


def episodes(dirname):
    eps = {}
    for d in sorted(glob.glob(str(R / "*" / dirname / "*/"))):
        d = pathlib.Path(d)
        meta = json.loads((d / "metadata.json").read_text()) if (d / "metadata.json").exists() else {}
        for f in glob.glob(str(d / "trajectories/*.npz")):
            seed, res = pathlib.Path(f).stem.split("_")
            if int(seed) in SEEDS and str(seed) in meta:
                eps[int(seed)] = (res == "success", np.load(f), meta[str(seed)], d / "video" / f"{seed}_{res}.mp4")
    return eps


def features(task, ok, z, m):
    s = z["state"]
    g = s[:, 7]
    ee = np.array([fk(q) for q in s[:, :7]])
    f = {"ok": ok, "steps": len(s), "timeout": len(s) >= 300}
    closed = g < (0.003 if task == "insert_USB" else 0.012)
    f["grasp_step"] = int(np.argmax(closed)) if closed.any() else None
    # close -> open -> close transitions after the first grasp = regrasps
    f["regrasps"] = int(np.sum(np.diff(closed.astype(int)) == 1)) - 1 if closed.any() else 0
    if task == "gear_assembly":
        f["empty_grasp"] = bool(closed.any() and np.median(g[closed]) < 0.009)  # closed on air (gear holds at 0.0106)
    tail = ee[-60:]
    f["tail_path_mm"] = float(np.sum(np.linalg.norm(np.diff(tail, axis=0), axis=1)) * 1000)  # motion in the last 60 steps
    f["tail_net_mm"] = float(np.linalg.norm(tail[-1] - tail[0]) * 1000)
    if f["grasp_step"] is not None:
        post = ee[f["grasp_step"]:]
        f["descent_mm"] = float((post[:, 2].max() - post[-1, 2]) * 1000)  # how far it lowered from the transport height
    sd = m.get("success_diagnostics") or {}
    if task == "insert_USB":
        for k in ("xy_error", "z_error", "tilt_angle_deg"):
            if k in sd:
                f[k] = float(sd[k]) * (1000 if k != "tilt_angle_deg" else 1)
        for k in ("xy_ok", "z_ok", "angle_ok", "ee_z_ok"):
            f[k] = sd.get(k)
    else:
        for k in ("red_center_xy_delta", "red_vertical_delta", "red_yaw_delta_deg", "blue_yaw_delta_deg"):
            if k in m:
                f[k] = float(m[k]) * (1000 if "delta" in k and "deg" not in k else 1)
        f["physical"] = m.get("gear_physical_success")
    f["mode"] = mode(task, f)
    return f


def mode(task, f):
    if f["ok"]:
        return "success"
    if f["grasp_step"] is None:
        return "never grasped"
    if task == "insert_USB":
        if f.get("xy_ok") is False and f.get("xy_error", 0) > 10:
            return "plug lost / far from slot"
        if f.get("xy_ok") is False:
            return "xy misaligned at slot"
        if f.get("angle_ok") is False:
            return "tilted"
        if f.get("z_ok") is False:
            return "aligned but not pushed in"
        return "other"
    if f.get("empty_grasp"):
        return "empty grasp"
    if f.get("red_center_xy_delta", 0) > 3:
        return "gear not on shaft"
    if f.get("red_yaw_delta_deg", 0) < 10:
        return "on shaft, not rotated"
    return "other"


def main():
    OUT.mkdir(exist_ok=True)
    allres = {}
    for task, models in MODELS.items():
        res = {}
        for name, dirname in models.items():
            eps = episodes(dirname)
            if eps:
                res[name] = {s: {**features(task, ok, z, m), "video": str(v)} for s, (ok, z, m, v) in eps.items()}
        allres[task] = res
    (OUT / "episodes.json").write_text(json.dumps(allres, indent=1, default=str))
    for task, res in allres.items():
        print(f"\n## {task}")
        for name, eps in res.items():
            n = len(eps)
            k = sum(e["ok"] for e in eps.values())
            modes = collections.Counter(e["mode"] for e in eps.values() if not e["ok"])
            def avg(key, sel):
                v = [e[key] for e in eps.values() if sel(e) and e.get(key) is not None]
                return f"{np.mean(v):.1f}" if v else "-"
            print(f"{name:22s} {k}/{n} | fail modes {dict(modes)}")
            print(f"{'':22s} steps ok {avg('steps', lambda e: e['ok'])} | regrasps ok {avg('regrasps', lambda e: e['ok'])} "
                  f"fail {avg('regrasps', lambda e: not e['ok'])} | tail path ok {avg('tail_path_mm', lambda e: e['ok'])} "
                  f"fail {avg('tail_path_mm', lambda e: not e['ok'])} mm | grasp step ok {avg('grasp_step', lambda e: e['ok'])} "
                  f"fail {avg('grasp_step', lambda e: not e['ok'])}")
        names = list(res)
        common = sorted(set.intersection(*[set(e) for e in res.values()]))
        print(f"paired seeds ({len(common)}):", " ".join(f"{nm}={sum(res[nm][s]['ok'] for s in common)}" for nm in names))
        a, b = "sense (3k, drop)", "sense_nodrop (3k)"
        if a in res and b in res:
            cm = sorted(set(res[a]) & set(res[b]))
            only_a = [s for s in cm if res[a][s]["ok"] and not res[b][s]["ok"]]
            only_b = [s for s in cm if res[b][s]["ok"] and not res[a][s]["ok"]]
            print(f"{a} only: {only_a}\n{b} only: {only_b}")


if __name__ == "__main__":
    main()
