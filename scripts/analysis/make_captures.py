"""Key-frame captures from the per-frame sense-weight clips, for slides.

For one (task, tag, seed) it renders the weight clip if missing, picks key policy calls from the trace and the
trajectory phases, and writes
  <out>/<task>_<S|F>_seed<seed>_k<i>_<label>.png   single frames (video + weight panel)
  <out>/<task>_<S|F>_seed<seed>_sheet.png          2x2 sheet of the four, each with its clip time
and prints a JSON line {clip, captures, moments: [{label, clip_time_s, call, weight, influence}]}.

Key calls: grasp start, contact start, max touch weight after the grasp, max total influence in contact.
Clip time = frame / 10 fps (the clips are written at 10 fps, one frame per source frame).

Usage: python make_captures.py <trace_dir> <out_dir> <task> <tag> <seed> [<seed> ...]
"""
import json
import pathlib
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import make_weight_clips as M  # noqa: E402
from phase_senses import phases  # noqa: E402

CLIPS = pathlib.Path("/workspace/openpi_data/analysis/auto")


def nframes(v):
    return int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                               "stream=nb_read_frames", "-of", "csv=p=0", str(v)], capture_output=True, text=True).stdout.strip() or 0)


def frame(clip, f, dst):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-vf", f"select=eq(n\\,{f})", "-vframes", "1", str(dst)], check=True)


def main():
    tdir, out, task, tag = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    out.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(x) for x in (tdir / f"trace_{tag}.jsonl").read_text().splitlines() if x.strip()]
    eps = M.episodes(task, tag, recs)
    for seed in map(int, sys.argv[5:]):
        ok, video, n, calls = eps[seed]
        cdir = CLIPS / tag / "clips"
        cdir.mkdir(parents=True, exist_ok=True)
        clip = cdir / f"{'success' if ok else 'fail'}_seed{seed}.mp4"
        if not clip.exists():
            M.render(task, tag, seed, ok, video, calls, clip)
        nsrc = nframes(video)
        npz = next(M.eval_dir(task, tag).rglob(f"trajectories/{seed}_*.npz"))
        lab = phases(task, np.load(npz)["state"])
        cl = [lab[min(n - 1, int(i / len(calls) * n))] for i in range(len(calls))]
        w = np.array([c["w"] for c in calls])
        inf = np.array([c["influence"] for c in calls])
        first = lambda ph: next((i for i, x in enumerate(cl) if x == ph), None)  # noqa: E731
        g = first("grasp") or 0
        c0 = first("contact")
        post = list(range(g, len(calls)))
        cont = [i for i, x in enumerate(cl) if x == "contact"] or post
        picks = [("grasp", g), ("contact_start", c0 if c0 is not None else (g + len(calls)) // 2),
                 ("max_touch_weight", post[int(np.argmax(w[post, 2]))]),
                 ("max_influence_in_contact", cont[int(np.argmax(inf[cont].sum(1)))])]
        tagS = f"{task}_{'S' if ok else 'F'}_seed{seed}"
        moments, ims = [], []
        for i, (name, k) in enumerate(picks):
            f = min(nsrc - 1, int(round((k + 0.5) / len(calls) * nsrc)))
            dst = out / f"{tagS}_k{i + 1}_{name}.png"
            frame(clip, f, dst)
            moments.append({"label": name, "clip_time_s": round(f / 10, 1), "call": k, "phase": cl[k],
                            "weight": np.round(w[k], 2).tolist(), "influence": np.round(inf[k], 3).tolist(), "png": dst.name})
            ims.append((Image.open(dst).convert("RGB"), f"{i + 1}. {name}  t={f / 10:.1f}s ({cl[k]})"))
        W, H = ims[0][0].size
        sheet = Image.new("RGB", (2 * W, 2 * (H + 34)), "white")
        font = ImageFont.truetype(M.FONT, 22)
        for j, (im, cap) in enumerate(ims):
            x, y = (j % 2) * W, (j // 2) * (H + 34)
            ImageDraw.Draw(sheet).text((x + 10, y + 5), cap, font=font, fill="black")
            sheet.paste(im, (x, y + 34))
        sheet = sheet.resize((sheet.width // 2, sheet.height // 2))
        sp = out / f"{tagS}_sheet.png"
        sheet.save(sp)
        print(json.dumps({"tag": tag, "seed": seed, "ok": ok, "clip": f"sense_weights/{tag}/{clip.name}",
                          "clip_len_s": round(nsrc / 10, 1), "sheet": sp.name, "moments": moments}))


if __name__ == "__main__":
    main()
