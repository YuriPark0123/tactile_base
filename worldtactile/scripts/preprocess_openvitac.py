"""Preprocess OpenViTac simulation demos (LeRobot v2.1: parquet + mp4) for WorldTactile training.

  python scripts/preprocess_openvitac.py --tasks insert_USB,grasp_chip,gear_assembly,empty_can_selection [--device cuda]

Writes to <WT_OPENVITAC_PROCESSED>:
  gel_background.png        no-contact tactile image (per-pixel median of the first tactile frame of sampled episodes)
  no_contact_cls.npy        AnyTouch2 CLS of the resting sensor
  <task>/<episode>.h5       joint (T, 8): 7 arm joints + left finger position (m), as the simulator reports them;
                            head, wrist (T,) JPEG bytes (RGB, quality 95); cls (T, 2, 512) float16: AnyTouch2 CLS of the
                            4-frame tactile clip ending at each frame (stride --stride), left / right finger
  <task>/index.json         episodes (T, start = 0, end = T - 1: whole episodes are training samples) and instruction
The tactile videos are the marker images (rgb_marker). The dataset has no action field: action[t] = joint[t + 1].
"""
import argparse
import io
import json
import sys
from pathlib import Path

import av
import h5py
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worldtactile import paths  # noqa: E402
from worldtactile import univtac as uv  # noqa: E402
from worldtactile.anytouch2 import AnyTouch2Encoder  # noqa: E402


def read_video(path, first_only=False):
    """mp4 -> (T, H, W, 3) uint8 RGB."""
    frames = []
    with av.open(str(path)) as c:
        for f in c.decode(video=0):
            frames.append(f.to_ndarray(format="rgb24"))
            if first_only:
                break
    return np.stack(frames)


def jpeg(img, quality=95):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return np.frombuffer(buf.getvalue(), np.uint8)


def video(task_dir, key, ep):
    return task_dir / "videos" / "chunk-000" / f"observation.images.{key}" / f"episode_{ep:06d}.mp4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--stride", type=int, default=8, help="frame stride of the 4-frame tactile clip (60 Hz)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--raw", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    raw = Path(args.raw) if args.raw else paths.OPENVITAC_RAW
    out = Path(args.out) if args.out else paths.OPENVITAC_PROCESSED
    out.mkdir(parents=True, exist_ok=True)
    tasks = args.tasks.split(",")

    bg_path = out / "gel_background.png"
    if not bg_path.exists():
        firsts = [read_video(video(raw / t, f"tactile_{s}", ep), first_only=True)[0]
                  for t in tasks for ep in range(0, 100, 10) for s in uv.FINGERS]
        Image.fromarray(np.median(np.stack(firsts), 0).astype(np.uint8)).save(bg_path)
    enc = AnyTouch2Encoder(uv.load_background(bg_path), device=args.device)
    if not (out / "no_contact_cls.npy").exists():
        np.save(out / "no_contact_cls.npy", enc.no_contact_cls().astype(np.float32))

    for task in tasks:
        tdir, odir = raw / task, out / task
        odir.mkdir(exist_ok=True)
        instruction = json.loads((tdir / "meta" / "tasks.jsonl").read_text().splitlines()[0])["task"]
        index = []
        for line in (tdir / "meta" / "episodes.jsonl").read_text().splitlines():
            ep = json.loads(line)["episode_index"]
            dst = odir / f"{ep}.h5"
            tab = pq.read_table(tdir / "data" / "chunk-000" / f"episode_{ep:06d}.parquet",
                                columns=["observation.joint_position", "observation.finger_position"]).to_pydict()
            joint = np.concatenate([np.asarray(tab["observation.joint_position"], np.float32),
                                    np.asarray(tab["observation.finger_position"], np.float32)[:, :1]], 1)
            T = len(joint)
            if not dst.exists():
                cls = np.zeros((T, 2, 512), np.float32)
                for j, side in enumerate(uv.FINGERS):
                    frames = read_video(video(tdir, f"tactile_{side}", ep))
                    assert len(frames) == T, (task, ep, len(frames), T)
                    clips = np.stack([frames[uv.clip_indices(t, 4, args.stride, T)] for t in range(T)])
                    cls[:, j] = np.concatenate([enc.cls(clips[i:i + args.batch]) for i in range(0, T, args.batch)])
                tmp = dst.with_suffix(".tmp")
                with h5py.File(tmp, "w") as f:
                    f["joint"] = joint
                    f["cls"] = cls.astype(np.float16)
                    for cam in ("head", "wrist"):
                        frames = read_video(video(tdir, cam, ep))
                        assert len(frames) == T, (task, ep, cam, len(frames), T)
                        ds = f.create_dataset(cam, (T,), dtype=h5py.vlen_dtype(np.uint8))
                        for t in range(T):
                            ds[t] = jpeg(frames[t])
                tmp.rename(dst)
            index.append(dict(episode=str(ep), raw=str(dst), T=T, start=0, end=T - 1))
            print(f"{task} {ep}: T={T}", flush=True)
        meta = dict(task=task, instruction=instruction, stride=args.stride, episodes=index,
                    train_samples=int(sum(e["T"] for e in index)))
        (odir / "index.json").write_text(json.dumps(meta, indent=1))
        print(f"{task}: episodes={len(index)} train_samples={meta['train_samples']}", flush=True)
    print("PREPROCESS_DONE", flush=True)


if __name__ == "__main__":
    main()
