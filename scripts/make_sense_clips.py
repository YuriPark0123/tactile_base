"""Success / failure clips of the sense-MoE evaluations, one per outcome type and task, labelled with the measured
failure mode (from analyze_sense.py's episodes.json: final pose error of the plug / gear).

Usage: python scripts/make_sense_clips.py <episodes.json> <out_dir>
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MODELS = ["sense_nodrop (3k)", "sense (3k, drop)"]  # preferred source models, in order
# per task: outcome types to show (mode name from analyze_sense.py), plus a vision-only contrast where it explains a gap
WANT = {
    "insert_USB": [("sense_nodrop (3k)", "success"), ("sense_nodrop (3k)", "xy misaligned at slot"),
                   ("sense_nodrop (3k)", "aligned but not pushed in"), ("sense (3k, drop)", "xy misaligned at slot")],
    "gear_assembly": [("sense_nodrop (3k)", "success"), ("sense_nodrop (3k)", "gear not on shaft"),
                      ("sense (3k, drop)", "on shaft, not rotated"), ("vision-only dagger", "gear not on shaft")],
    "grasp_chip": [("sense (3k, drop)", "success"), ("sense (3k, drop)", "fail")],
}


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "’").replace("%", "\\%")


def detail(task, e):
    if task == "insert_USB" and "xy_error" in e:
        return f"plug vs slot: xy {e['xy_error']:.1f} mm, z {e['z_error']:.1f} mm (success: |x|,|y| < 2, z < 3 mm)"
    if task == "gear_assembly" and "red_center_xy_delta" in e:
        return (f"gear vs shaft: xy {e['red_center_xy_delta']:.1f} mm, height {e['red_vertical_delta']:.1f} mm, "
                f"red gear turned {e['red_yaw_delta_deg']:.0f} deg")
    return ""


def clip(dst: pathlib.Path, src: str, top: str, sub: str, ok: bool):
    col = "0x2e7d32" if ok else "0xc62828"
    fc = (f"[0:v]scale=960:320,pad=960:396:0:76:color={col},"
          f"drawtext=fontfile={FONT}:text='{esc(top)}':fontcolor=white:fontsize=18:x=12:y=12:expansion=none,"
          f"drawtext=fontfile={FONT}:text='{esc(sub)}':fontcolor=white:fontsize=16:x=12:y=46:expansion=none,"
          # hold the last frame 2 s so the final state is visible
          f"tpad=stop_mode=clone:stop_duration=2[out]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-filter_complex", fc, "-map", "[out]", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "23", "-r", "10", str(dst)], check=True)


def main():
    E = json.loads(pathlib.Path(sys.argv[1]).read_text())
    out = pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rate = {t: {m: f"{sum(e['ok'] for e in eps.values())}/{len(eps)}" for m, eps in r.items()} for t, r in E.items()}
    made = []
    for task, wants in WANT.items():
        if task not in E:
            continue
        for k, (model, mode) in enumerate(wants):
            eps = E[task].get(model, {})
            pick = next(((s, e) for s, e in sorted(eps.items()) if e["mode"] == mode or (mode == "fail" and not e["ok"])),
                        None)
            if pick is None:
                print(f"{task} {model} {mode}: none")
                continue
            s, e = pick
            label = "SUCCESS" if e["ok"] else f"FAIL - {e['mode']}"
            top = f"{task} | {model} {rate[task][model]} | seed {s} | {label}"
            name = f"{task}_{k}_{'success' if e['ok'] else e['mode'].replace(' ', '_').replace('/', '').replace(',', '')}_{model.split()[0]}_seed{s}.mp4"
            clip(out / name, e["video"], top, detail(task, e), e["ok"])
            made.append({"clip": name, "task": task, "model": model, "seed": int(s), "outcome": label,
                         "detail": detail(task, e), "source": e["video"]})
            print(name)
    (out / "clips.json").write_text(json.dumps(made, indent=1))


if __name__ == "__main__":
    main()
