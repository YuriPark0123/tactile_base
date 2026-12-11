"""Contact-phase training index for OpenViTac (the UniVTAC setting: the policy only performs the target-contact phase).

  python scripts/trim_openvitac_contact.py --tasks insert_USB,grasp_chip,gear_assembly,empty_can_selection

Reuses the episodes of scripts/preprocess_openvitac.py (<WT_OPENVITAC_PROCESSED>) and writes <out>/<task>/index.json with
start = hand-over frame - margin, end = last frame. The hand-over frame is where the evaluation adapter
(policy/worldtactile, `handover: true`) stops the scripted expert and gives control to the policy:
  insert_USB, gear_assembly, grasp_chip  the object has been grasped and carried above its target: last frame after
                                         the gripper closes whose end-effector height is within 3 mm of the carry
                                         height (the descent to the target starts after it)
  empty_can_selection                    the gripper is around the first can: the frame where the fingers start to
                                         close after first opening fully (the weight check is left to the policy)
Frames before `start` remain in the episode files, so the tactile input clips keep their real history.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worldtactile import paths  # noqa: E402


def close_onset(finger):
    first_open = int(np.argmax(finger >= finger.max() - 0.0005))
    closing = np.where(finger[first_open:] < finger[first_open] - 0.001)[0]
    if not len(closing):
        raise ValueError("the gripper never closes")
    return first_open + int(closing[0])


def handover_frame(task, eef_z, finger, mode="target"):
    close = close_onset(finger)
    if mode == "grasp" or task == "empty_can_selection":
        return close
    z = eef_z[close:]
    return close + int(np.where(z >= z.max() - 0.003)[0][-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--margin", type=int, default=10, help="frames kept before the hand-over frame")
    ap.add_argument("--mode", default="target", choices=["target", "grasp"],
                    help="target: hand over just before the target contact; grasp: just before the gripper closes "
                         "on the object (adapter option `handover: grasp`)")
    ap.add_argument("--raw", default=None)
    ap.add_argument("--src", default=None, help="preprocessed episodes (default WT_OPENVITAC_PROCESSED)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw = Path(args.raw) if args.raw else paths.OPENVITAC_RAW
    src = Path(args.src) if args.src else paths.OPENVITAC_PROCESSED
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("gel_background.png", "no_contact_cls.npy"):
        if not (out / name).exists():
            (out / name).symlink_to(src / name)
    for task in args.tasks.split(","):
        meta = json.loads((src / task / "index.json").read_text())
        episodes = []
        for e in meta["episodes"]:
            ep = int(e["episode"])
            tab = pq.read_table(raw / task / "data" / "chunk-000" / f"episode_{ep:06d}.parquet",
                                columns=["observation.eef_pose_quaternion", "observation.finger_position"]).to_pydict()
            eef_z = np.asarray(tab["observation.eef_pose_quaternion"])[:, 2]
            finger = np.asarray(tab["observation.finger_position"])[:, 0]
            h = handover_frame(task, eef_z, finger, args.mode)
            episodes.append(dict(e, handover=h, start=max(0, h - args.margin), end=e["T"] - 1))
        (out / task).mkdir(exist_ok=True)
        meta = dict(meta, episodes=episodes, trimmed=f"from hand-over ({args.mode}) - margin", margin=args.margin,
                    train_samples=int(sum(e["end"] - e["start"] + 1 for e in episodes)))
        (out / task / "index.json").write_text(json.dumps(meta, indent=1))
        print(f"{task}: episodes={len(episodes)} train_samples={meta['train_samples']} "
              f"(full episodes {sum(e['T'] for e in episodes)})", flush=True)


if __name__ == "__main__":
    main()
