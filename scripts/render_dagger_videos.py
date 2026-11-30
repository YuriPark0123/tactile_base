"""Render a converted DAgger dataset (the training data of the `*_dagger` and `*_dagger_event*` configs) as one MP4 per
episode, for review in a browser (e.g. the Hugging Face file viewer).

Layout per frame (448 x 520): a header bar, then head camera | wrist camera over left tactile | right tactile, exactly
the 224 x 224 images the policy is trained on. Header: task, episode, rollout seed and frame, the segment kind
(policy_success = the policy succeeded without help; expert = the scripted expert's recovery after a takeover), the
frame source (POLICY green / EXPERT orange), and the tactile event labels of the dataset (the label used by
`*_dagger_event`, plus the v2 contact-state labels if present; red when the event holds, grey when unknown/-1).
Also writes index.md (one row per episode).

    uv run scripts/render_dagger_videos.py --dataset <.../lerobot/openvitac/<task>_dagger_gelsight> --out <dir> [--fps 20]
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import pathlib
import subprocess

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

W, HDR = 448, 72
GREEN, ORANGE, RED, GREY, WHITE = (40, 160, 70), (230, 130, 20), (210, 40, 40), (110, 110, 110), (255, 255, 255)


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if pathlib.Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def load_labels(tac: pathlib.Path):
    labels = {}
    classes = {}
    cj = tac / "event_v2_classes.json"
    if cj.exists():
        classes = json.loads(cj.read_text())
    for p in sorted(glob.glob(str(tac / "event_*.npy"))):
        name = pathlib.Path(p).stem[len("event_"):]
        labels[name] = np.load(p)
    return labels, classes


def label_text(name, v, classes):
    if v < 0:
        return f"{name}=?", GREY
    key = name[3:] if name.startswith("v2_") else name
    if key in classes:
        c = classes[key][int(round(v))]
        hot = c not in ("free", "not_held", "held_in_air")
        return f"{name}={c}", RED if hot else WHITE
    return f"{name}={int(round(v))}", RED if v > 0.5 else WHITE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--labels", nargs="*", default=None, help="label names to show (default: all event_*.npy)")
    a = ap.parse_args()
    ds = pathlib.Path(a.dataset)
    task_name = ds.name.replace("_gelsight", "")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tac = ds / "tactile"
    fi = np.load(tac / "frame_info.npz")
    labels, classes = load_labels(tac)
    if a.labels is not None:
        labels = {k: v for k, v in labels.items() if k in a.labels}
    segs = json.loads((tac / "anytouch2_meta.json").read_text()).get("segments", [])
    f_big, f_small = font(15), font(13)
    rows = []
    for ep, p in enumerate(sorted(glob.glob(str(ds / "data/chunk-*/episode_*.parquet")))):
        t = pq.read_table(p)
        idx = np.asarray(t.column("index"))
        ep_i = int(np.asarray(t.column("episode_index"))[0])
        seg = segs[ep_i] if ep_i < len(segs) else {}
        seed = int(fi["seed"][idx[0]])
        kind = seg.get("kind", "?")
        name = f"ep{ep_i:03d}_seed{seed}_{kind}.mp4"
        cols = {k: t.column(k).to_pylist() for k in ("image", "wrist_image", "left_tactile_image", "right_tactile_image")}
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{HDR + 448}",
             "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart",
             str(out / name)], stdin=subprocess.PIPE)
        n_exp = n_hot = 0
        for i, g in enumerate(idx):
            canvas = Image.new("RGB", (W, HDR + 448), (20, 20, 20))
            ims = [Image.open(io.BytesIO(cols[k][i]["bytes"])).convert("RGB").resize((224, 224)) for k in cols]
            for j, im in enumerate(ims):
                canvas.paste(im, ((j % 2) * 224, HDR + (j // 2) * 224))
            d = ImageDraw.Draw(canvas)
            src = int(fi["source"][g])
            n_exp += src
            d.rectangle([0, 0, W, 22], fill=ORANGE if src else GREEN)
            d.text((6, 3), f"ep {ep_i}  seed {seed}  frame {int(fi['frame'][g])}  {'EXPERT' if src else 'POLICY'}",
                   fill=WHITE, font=f_big)
            d.text((6, 25), f"{task_name}  segment: {kind}", fill=WHITE, font=f_small)
            x, y = 6, 43
            for ln, arr in labels.items():
                txt, col = label_text(ln, float(arr[g]), classes)
                if ln == next(iter(labels)) and col == RED:
                    n_hot += 1
                w = d.textlength(txt, font=f_small)
                if x + w > W - 4:
                    x, y = 6, y + 15
                d.text((x, y), txt, fill=col, font=f_small)
                x += w + 14
            for j, lab in enumerate(("head", "wrist", "left tactile", "right tactile")):
                d.text(((j % 2) * 224 + 4, HDR + (j // 2) * 224 + 2), lab, fill=WHITE, font=f_small)
            proc.stdin.write(np.asarray(canvas).tobytes())
        proc.stdin.close()
        proc.wait()
        rows.append((ep_i, seed, kind, len(idx), n_exp, n_hot, name))
        print(f"{name}: {len(idx)} frames", flush=True)
    first = next(iter(labels), "-")
    lines = [f"# {task_name}: DAgger training data, one video per episode ({a.fps} fps)", "",
             f"Labels shown: {', '.join(labels) or '-'}. Event-positive count uses `{first}`.", "",
             "| episode | seed | segment | frames | expert frames | event frames | video |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {e} | {s} | {k} | {n} | {ne} | {nh} | [{v}]({v}) |" for e, s, k, n, ne, nh, v in rows]
    (out / "index.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
