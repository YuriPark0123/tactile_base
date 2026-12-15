"""Right-can rate of empty_can_selection eval runs: which can was carried last (base joint angle at the last grasp:
first can ~0.04 rad, second ~0.3 rad) vs which one was empty. Usage: python can_selection.py <run dir> [<run dir> ...]"""
import glob, json, sys
import numpy as np
c = {"right": 0, "wrong": 0, "no_grasp": 0, "right_success": 0}
seen = set()
for d in sys.argv[1:]:
    d = d.rstrip("/") + "/"
    m = json.load(open(d + "metadata.json"))
    for k, v in m.items():
        if v.get("result") not in ("success", "failed") or k in seen:
            continue
        seen.add(k)
        f = glob.glob(f"{d}trajectories/{k}_*.npz")
        if not f:
            continue
        s = np.load(f[0])["state"]; g = s[:, 7]; cl = g < 0.032; segs = []; t = 0
        while t < len(g):
            if cl[t]:
                a = t
                while t < len(g) and cl[t]:
                    t += 1
                if t - a >= 10 and abs(s[a, 0]) > 0.01:
                    segs.append(float(s[a, 0]))
            t += 1
        if not segs:
            c["no_grasp"] += 1; continue
        right = (segs[-1] < 0.15) == (v["work_poses"][v["empty_can"]][1] < 0.1)
        c["right" if right else "wrong"] += 1
        c["right_success"] += int(right and v["result"] == "success")
n = c["right"] + c["wrong"] + c["no_grasp"]
print(f"right_can {c['right']}/{n} success_given_right {c['right_success']}/{c['right']}")
