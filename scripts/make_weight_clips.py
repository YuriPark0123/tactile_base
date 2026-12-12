"""Rollout clips with the per-sense weights of every frame (from the OPENPI_MOE_TRACE test-time trace).

Panel under the video, per policy call that produced the frame's action:
  left : router weight of each sense expert (top-2, sums to 1)
  right: action change when that sense is removed (RMS over the 50-step chunk, normalized units; same noise)
  strip: both over the whole episode, with a cursor at the current frame.

Usage (OpenViTac env python, ffmpeg on PATH):
  python scripts/make_weight_clips.py <trace_dir> <out_dir>
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

R = pathlib.Path("/workspace/OpenViTac/eval_result/openpi")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
NAMES = ["top view", "gripper view", "touch"]
COL = [(37, 125, 224), (244, 114, 48), (0, 184, 148)]
# per task: the model (tag) and its eval dir
MODELS = {
    "insert_USB": "openvtla-insert_USB-dagger_sense_nodrop-ftbest",
    "gear_assembly": "openvtla-gear_assembly-dagger_sel_sense_nodrop-ftbest",
    "grasp_chip": "openvtla-grasp_chip-dagger_sense_nodrop-ftbest",
    "empty_can_selection": "openvtla-empty_can_selection-dagger_sense_nodrop-ftbest",
}


def eval_dir(task, tag):
    return R / task / (tag if task == "grasp_chip" else f"deploy_{tag}")


def episodes(task, tag, recs):
    """seed -> (ok, video, n_steps, calls) for every finished episode with trace records."""
    d = eval_dir(task, tag)
    dur = {}
    for lp in d.rglob("log.log"):
        for s, t in re.findall(r"Seed (\d+) (?:success|failed) after ([\d.]+) s", lp.read_text(errors="ignore")):
            dur[int(s)] = float(t)
    for sp in d.rglob("summary.json"):
        for s, v in json.loads(sp.read_text())["seeds"].items():
            ok = [t for t in v.get("tries", []) if t.get("status") == "ok"]
            if ok:
                dur[int(s)] = ok[-1]["wall_s"]
    out = {}
    for f in d.rglob("trajectories/*.npz"):
        seed, res = f.stem.split("_")[:2]
        seed = int(seed)
        if seed not in dur:
            continue
        end = os.path.getmtime(f)
        calls = [r for r in recs if end - dur[seed] <= r["time"] <= end]
        vids = list(f.parent.parent.glob(f"video/{seed}_{res}.mp4")) or list(f.parent.parent.glob(f"video/{seed}_fail.mp4"))
        if len(calls) >= 5 and vids:
            out[seed] = (res == "success", vids[0], len(np.load(f)["state"]), calls)
    return out


def bar_block(draw, x, y, w, title, vals, vmax, fmt, font, small):
    draw.text((x, y), title, font=small, fill=(60, 60, 60))
    for i, (name, v) in enumerate(zip(NAMES, vals)):
        yy = y + 22 + i * 26
        draw.text((x, yy), name, font=small, fill=(30, 30, 30))
        bx, bw = x + 110, w - 180
        draw.rectangle([bx, yy + 3, bx + bw, yy + 17], fill=(235, 235, 235))
        draw.rectangle([bx, yy + 3, bx + int(bw * min(1.0, v / vmax)), yy + 17], fill=COL[i])
        draw.text((bx + bw + 8, yy), fmt.format(v), font=small, fill=(30, 30, 30))


def render(task, tag, seed, ok, video, calls, dst):
    W, H = 960, 320
    w = np.array([c["w"] for c in calls])
    infl = np.array([c["influence"] for c in calls])
    imax = max(float(np.percentile(infl, 99)), 1e-3)
    n_frames = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                                   "stream=nb_read_frames", "-of", "csv=p=0", str(video)],
                                  capture_output=True, text=True).stdout.strip() or 0)
    head, panel = 44, 190
    big, small = ImageFont.truetype(FONT, 18), ImageFont.truetype(FONT_R, 14)
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"scale={W}:{H}", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H + head + panel}",
                            "-r", "10", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(dst)],
                           stdin=subprocess.PIPE)
    # episode strip: router weight per sense (stacked) and influence lines
    strip_w, strip_h = W - 40, 36
    f = 0
    last = None
    while True:
        raw = dec.stdout.read(W * H * 3)
        if len(raw) < W * H * 3:
            break
        k = min(len(calls) - 1, int(f / max(n_frames, 1) * len(calls)))
        img = Image.new("RGB", (W, H + head + panel), "white")
        img.paste(Image.frombytes("RGB", (W, H), raw), (0, head))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W, head], fill=(46, 125, 50) if ok else (198, 40, 40))
        d.text((12, 12), f"{task} | MoE _sense_nodrop | seed {seed} | {'SUCCESS' if ok else 'FAIL'} | policy call {k + 1}/{len(calls)}",
               font=big, fill="white")
        y0 = H + head + 8
        bar_block(d, 16, y0, 460, "router weight (top-2 experts, sum 1)", w[k], 1.0, "{:.2f}", big, small)
        bar_block(d, 490, y0, 460, "action change if this sense is removed", infl[k], imax, "{:.3f}", big, small)
        # strip
        sy = y0 + 112
        d.text((16, sy - 2), "episode:", font=small, fill=(60, 60, 60))
        sx = 90
        sw = W - sx - 16
        n = len(calls)
        for j in range(n):
            x0 = sx + int(j / n * sw)
            x1 = sx + int((j + 1) / n * sw)
            y = sy
            for i in range(3):
                hgt = int(w[j, i] * 30)
                d.rectangle([x0, y, max(x0, x1 - 1), y + hgt], fill=COL[i])
                y += hgt
        cx = sx + int(k / n * sw)
        d.line([cx, sy - 4, cx, sy + 36], fill=(0, 0, 0), width=2)
        d.text((sx, sy + 38), "stacked router weight over the episode (cursor = now)", font=small, fill=(110, 110, 110))
        enc.stdin.write(img.tobytes())
        last = img
        f += 1
    for _ in range(20):  # hold the final state 2 s
        if last is not None:
            enc.stdin.write(last.tobytes())
    enc.stdin.close()
    enc.wait()
    dec.wait()


def main():
    tdir, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for task, tag in MODELS.items():
        recs = [json.loads(x) for x in (tdir / f"trace_{tag}.jsonl").read_text().splitlines() if x.strip()]
        eps = episodes(task, tag, recs)
        for want in (True, False):
            pick = next(((s, e) for s, e in sorted(eps.items()) if e[0] == want), None)
            if pick is None:
                print(task, "no", "success" if want else "fail")
                continue
            seed, (ok, video, n, calls) = pick
            dst = out / f"{task}_{'success' if ok else 'fail'}_seed{seed}.mp4"
            render(task, tag, seed, ok, video, calls, dst)
            w = np.array([c["w"] for c in calls]).mean(0).round(3).tolist()
            made.append({"clip": dst.name, "task": task, "tag": tag, "seed": seed, "ok": ok, "calls": len(calls),
                         "mean_router_weight": dict(zip(NAMES, w)), "source": str(video)})
            print(dst.name, len(calls), "calls", w)
    (out / "clips.json").write_text(json.dumps(made, indent=1))


if __name__ == "__main__":
    main()
