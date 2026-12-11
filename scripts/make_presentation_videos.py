"""Same-seed comparison clips from the 3090 evaluation videos, for presenting the results.

Each clip stacks two rollouts of the SAME seed (same initial scene) from two models, with a header naming the model and
the outcome. Seeds are picked automatically: the first seed (from 10000) where model A has outcome A and model B
outcome B. Usage (OpenViTac env, any python with ffmpeg on PATH):

    python scripts/make_presentation_videos.py --out /workspace/openpi_data/presentation_videos
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess

EV = pathlib.Path("/workspace/OpenViTac/eval_result/openpi")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# name, task, [(label, eval dir, wanted outcome)] x2, one-line caption
CLIPS = [
    ("01_usb_demo_vs_dagger", "insert_USB",
     [("OpenVTLA, demo only (24%)", "deploy_openvtla_insert_USB", "fail"),
      ("OpenVTLA, demo + DAgger (73%)", "deploy_openvtla_insert_USB_dagger_r1", "success")]),
    ("02_can_demo_vs_dagger", "empty_can_selection",
     [("OpenVTLA, demo only (56%)", "deploy_openvtla_empty_can_selection", "fail"),
      ("OpenVTLA, demo + DAgger (79%)", "deploy_openvtla_empty_can_selection_dagger_r2", "success")]),
    ("03_gear_touch_ablation", "gear_assembly",
     [("OpenVTLA + DAgger, normal touch (18/20)", "deploy_openvtla-gear_assembly-dagger_sel-r1", "success"),
      ("same model, touch frozen to no-contact (0/20)", "deploy_openvtla-gear_assembly-dagger_sel-r1-notouch", "fail")]),
    ("04_chip_touch_ablation", "grasp_chip",
     [("OpenVTLA + DAgger, normal touch (19/20)", "grasp_chip_dagger_r2", "success"),
      ("same model, touch frozen to no-contact (4/20)", "openvtla-grasp_chip-dagger-r2-notouch", "fail")]),
    ("05_gear_vision_vs_tactile", "gear_assembly",
     [("vision-only, demo + DAgger (68%)", "deploy_pi05-vision-gear_assembly-dagger_sel-r1", "fail"),
      ("OpenVTLA (vision + touch), demo + DAgger (86%)", "deploy_openvtla-gear_assembly-dagger_sel-r1", "success")]),
    ("06_gear_cameras_off_in_contact", "gear_assembly",
     [("OpenVTLA + DAgger (86%)", "deploy_openvtla-gear_assembly-dagger_sel-r1", "success"),
      ("both cameras off during contact, touch only (0/50)", "deploy_openvtla-gear_assembly-dagger_sel_hcut_wcut-r1", "fail")]),
    ("07_chip_n0vtla_vs_openvtla", "grasp_chip",
     [("OpenVTLA, demo + DAgger (88%)", "grasp_chip_dagger_r2", "fail"),
      ("N0-VTLA (SOTA), demo + DAgger (94%)", "n0vtla-grasp_chip-dagger-r1", "success")]),
    # without grasp_chip: the same roles played by the other three tasks
    ("08_can_touch_ablation", "empty_can_selection",
     [("OpenVTLA + DAgger, normal touch (16/20)", "deploy_openvtla_empty_can_selection_dagger_r2", "success"),
      ("same model, touch frozen to no-contact (13/20)", "deploy_openvtla-empty_can_selection-dagger-r2-notouch", "fail")]),
    ("09_gear_demo_touch_ablation", "gear_assembly",
     [("OpenVTLA demo only, normal touch (17/20)", "deploy_openvtla_gear_assembly", "success"),
      ("same model, touch frozen to no-contact (6/20)", "deploy_openvtla-gear_assembly-notouch", "fail")]),
    ("13_usb_n0vtla_vs_openvtla", "insert_USB",
     [("N0-VTLA (SOTA), demo + DAgger (32%)", "deploy_n0vtla-insert_USB-dagger-r1", "fail"),
      ("OpenVTLA, demo + DAgger (73%)", "deploy_openvtla_insert_USB_dagger_r1", "success")]),
    ("14_gear_n0vtla_vs_openvtla", "gear_assembly",
     [("N0-VTLA (SOTA), demo + DAgger (44%)", "deploy_n0vtla-gear_assembly-dagger-r1", "fail"),
      ("OpenVTLA, demo + DAgger (86%)", "deploy_openvtla-gear_assembly-dagger_sel-r1", "success")]),
    ("15_can_n0vtla_vs_openvtla", "empty_can_selection",
     [("N0-VTLA (SOTA), demo + DAgger (46%)", "deploy_n0vtla-empty_can_selection-dagger-r1", "fail"),
      ("OpenVTLA, demo + DAgger (79%)", "deploy_openvtla_empty_can_selection_dagger_r2", "success")]),
    ("16_usb_vision_vs_tactile", "insert_USB",
     [("vision-only, demo + DAgger (66%)", "deploy_pi05-vision-insert_USB-dagger-r1", "fail"),
      ("OpenVTLA (vision + touch), demo + DAgger (73%)", "deploy_openvtla_insert_USB_dagger_r1", "success")]),
    ("17_can_vision_vs_tactile", "empty_can_selection",
     [("vision-only, demo + DAgger (70%)", "deploy_pi05-vision-empty_can_selection-dagger-r2", "fail"),
      ("OpenVTLA (vision + touch), demo + DAgger (79%)", "deploy_openvtla_empty_can_selection_dagger_r2", "success")]),
    ("18_usb_cameras_off_in_contact", "insert_USB",
     [("OpenVTLA + DAgger (73%)", "deploy_openvtla_insert_USB_dagger_r1", "success"),
      ("both cameras off during contact, touch only (1/50)", "deploy_openvtla-insert_USB-dagger_hcut_wcut-r1", "fail")]),
    ("19_usb_head_camera_masked", "insert_USB",
     [("vision-only, head camera masked in contact (50%)", "deploy_pi05-vision-insert_USB-dagger_vdrop_head-r1", "fail"),
      ("OpenVTLA, head camera masked in contact (68%)", "deploy_openvtla-insert_USB-dagger_vdrop_head-r1", "success")]),
]


def outcomes(task: str, d: str) -> dict[int, tuple[str, pathlib.Path]]:
    """seed -> (success|fail, video) for one eval dir; the newest video wins when a seed was run twice.
    grasp_chip runs keep a sibling *_ext dir with the later seeds."""
    out: dict[int, tuple[str, pathlib.Path]] = {}
    roots = [EV / task / d] + ([EV / task / (d + "_ext")] if (EV / task / (d + "_ext")).exists() else [])
    # a seed run in several runs: the run with the most videos (the reported evaluation) wins, not a one-off retry
    runs = sorted({v.parent for r in roots for v in r.rglob("video/*.mp4")}, key=lambda d: len(list(d.glob("*.mp4"))))
    for v in (v for d in runs for v in sorted(d.glob("*.mp4"))):
        m = re.match(r"(\d+)_(success|fail|failed)\.mp4$", v.name)
        if m and v.stat().st_size > 10_000:
            out[int(m.group(1))] = ("success" if m.group(2) == "success" else "fail", v)
    return out


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "’").replace("%", "\\%")


def make(name, task, rows, out_dir: pathlib.Path) -> dict | None:
    maps = [outcomes(task, d) for _, d, _ in rows]
    seeds = sorted(set.intersection(*(set(m) for m in maps)))
    seed = next((s for s in seeds if all(m[s][0] == want for m, (_, _, want) in zip(maps, rows))), None)
    if seed is None:
        print(f"{name}: no seed with the wanted outcomes ({len(seeds)} common seeds)")
        return None
    files = [m[seed][1] for m in maps]
    durs = [float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)],
                                 capture_output=True, text=True).stdout) for f in files]
    T = max(durs)
    parts = []
    for i, ((label, _, want), dur) in enumerate(zip(rows, durs)):
        col = "0x2e7d32" if want == "success" else "0xc62828"
        txt = esc(f"{label}  |  {'SUCCESS' if want == 'success' else 'FAIL'}")
        parts.append(f"[{i}:v]scale=960:320,tpad=stop_mode=clone:stop_duration={T - dur + 0.05:.2f},"
                     f"pad=960:364:0:44:color={col},"
                     f"drawtext=fontfile={FONT}:text='{txt}':fontcolor=white:fontsize=22:x=12:y=11:expansion=none[v{i}]")
    head = esc(f"{task}  -  seed {seed} (same initial scene in both rows)")
    fc = ";".join(parts) + f";[v0][v1]vstack=inputs=2,pad=960:768:0:40:color=0x202020," \
                           f"drawtext=fontfile={FONT}:text='{head}':fontcolor=white:fontsize=20:x=12:y=10:expansion=none[out]"
    dst = out_dir / f"{name}_seed{seed}.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y"] + sum((["-i", str(f)] for f in files), []) + \
          ["-filter_complex", fc, "-map", "[out]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-r", "10", str(dst)]
    subprocess.run(cmd, check=True)
    print(f"{dst.name}: {', '.join(str(f) for f in files)}")
    return {"clip": dst.name, "task": task, "seed": seed,
            "rows": [{"label": l, "eval_dir": d, "outcome": w, "source": str(f)} for (l, d, w), f in zip(rows, files)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/openpi_data/presentation_videos")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prev = {m["clip"].split("_seed")[0]: m for m in json.loads((out / "clips.json").read_text())} if (out / "clips.json").exists() else {}
    meta = [prev[c[0]] if c[0] in prev and (out / prev[c[0]]["clip"]).exists() else make(*c, out) for c in CLIPS]
    (out / "clips.json").write_text(json.dumps([m for m in meta if m], indent=1))




# --- DAgger collection rollouts (raw hdf5 from yrpark/openvitac-openvtla-data raw/<task>_dagger_r*/<seed>_*.hdf5) ---
DAGGER = [
    ("10_dagger_collection_usb", "raw/insert_USB_dagger_r1/20001_success.hdf5",
     "insert_USB: plug jams at the slot entrance -> scripted expert re-aligns and inserts"),
    ("11_dagger_collection_gear", "raw/gear_assembly_dagger_r2/20034_success.hdf5",
     "gear_assembly: red gear rests on the teeth (blocked) -> expert lifts, re-meshes, rotates"),
    ("12_dagger_collection_can", "raw/empty_can_selection_dagger_r1/20010_success.hdf5",
     "empty_can_selection: policy misjudges the can's weight -> expert takes the correct action"),
]


def render_dagger(name: str, h5: pathlib.Path, caption: str, out_dir: pathlib.Path, fps: int = 20) -> dict:
    import h5py
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    f = h5py.File(h5)
    src = f["source"][:]
    n = len(src)
    font = ImageFont.truetype(FONT, 18)
    small = ImageFont.truetype(FONT.replace("-Bold", ""), 15)
    W, H, top = 896, 224, 70
    dst = out_dir / f"{name}_seed{int(f.attrs['seed'])}.mp4"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H + top}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(dst)],
                         stdin=subprocess.PIPE)
    for i in range(n):
        row = np.concatenate([f[k][i] for k in ("head", "wrist", "left_tactile", "right_tactile")], axis=1)
        img = Image.new("RGB", (W, H + top), (32, 32, 32))
        img.paste(Image.fromarray(row), (0, top))
        d = ImageDraw.Draw(img)
        expert = bool(src[i])
        d.rectangle([0, 0, W, 34], fill=(230, 120, 0) if expert else (46, 125, 50))
        d.text((10, 7), "EXPERT TAKEOVER (recovery recorded for training)" if expert else "POLICY acting (OpenVTLA, demo-trained)",
               font=font, fill="white")
        d.text((W - 150, 9), f"frame {i + 1}/{n}", font=small, fill="white")
        d.text((10, 44), caption, font=small, fill="white")
        p.stdin.write(img.tobytes())
    p.stdin.close()
    p.wait()
    ch = [int(x) for x in np.where(np.diff(src.astype(int)) != 0)[0] + 1]
    print(f"{dst.name}: {n} frames, takeover at {ch}")
    return {"clip": dst.name, "source": str(h5), "frames": n, "takeover_frames": ch, "caption": caption}


def main_dagger():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="local dir holding raw/<task>_dagger_r*/... (hf_hub_download local_dir)")
    ap.add_argument("--out", default="/workspace/openpi_data/presentation_videos")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = [render_dagger(n, pathlib.Path(a.raw) / r, c, out) for n, r, c in DAGGER]
    (out / "dagger_clips.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    import sys
    main_dagger() if "--raw" in sys.argv else main()
