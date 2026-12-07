"""Convert OpenViTac LeRobot datasets (demo [+ DAgger]) into one LeRobot v2.1 dataset in the N0-VTLA
`sim_single_arm_tactile` schema (third_party/N0-VTLA, config `sim_single_arm_tactile`).

Column mapping (images stay PNG-in-parquet, 224x224):
    image               -> observation.images.top        (head camera)
    wrist_image         -> observation.images.wrist_l    (wrist camera)
    left_tactile_image  -> observation.images.tactile_a  (left GelSight, marker image)
    right_tactile_image -> observation.images.tactile_b  (right GelSight)
    state  (8)          -> observation.state             (7 joints + gripper, absolute)
    actions (8)         -> action                        (absolute; N0-VTLA makes joints delta internally)

N0-VTLA's latent tactile path uses tac_t - tac_0 with tac_0 = the FIRST frame of the episode
(delta_timestamps [-BIG, 0]). Demo episodes start without contact, so frame 0 is a valid baseline.
DAgger recovery segments start mid-rollout (often in contact), so a copy of their first frame is
prepended whose tactile images are replaced by a real no-contact frame of the task (frame 0 of the
first demo; in simulation the no-contact GelSight image is the same in every episode). At inference
the server uses the client's tactile background (= first tactile frame of the rollout), which is the
same no-contact image.

Mixing: demo episodes once, DAgger episodes repeated `--dagger-repeat` times (default: round(demo
frames / DAgger frames)) so that demo : DAgger frames ~ 1 : 1 as in the tactile_base DAgger configs.

    uv run sota/n0vtla/convert_openvitac.py --task gear_assembly \
        --demo $HF_LEROBOT_HOME/openvitac/gear_assembly_gelsight \
        --dagger $HF_LEROBOT_HOME/openvitac/gear_assembly_dagger_sel_gelsight \
        --out /data/n0vtla/openvitac_gear_assembly_dagger_sel
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

RENAME = {
    "image": "observation.images.top",
    "wrist_image": "observation.images.wrist_l",
    "left_tactile_image": "observation.images.tactile_a",
    "right_tactile_image": "observation.images.tactile_b",
    "state": "observation.state",
    "actions": "action",
}
KEEP = ["timestamp", "frame_index", "episode_index", "index", "task_index"]


def episodes(root: pathlib.Path):
    return sorted(glob.glob(str(root / "data/chunk-*/episode_*.parquet")))


def n_frames(root: pathlib.Path) -> int:
    return int(json.loads((root / "meta/info.json").read_text())["total_frames"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--demo", required=True, type=pathlib.Path)
    ap.add_argument("--dagger", default=None, type=pathlib.Path)
    ap.add_argument("--dagger-repeat", type=int, default=None)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args()

    info_src = json.loads((a.demo / "meta/info.json").read_text())
    fps = int(info_src["fps"])
    tasks = [json.loads(l) for l in (a.demo / "meta/tasks.jsonl").read_text().splitlines() if l.strip()]
    if len(tasks) != 1:
        raise SystemExit(f"expected one task in {a.demo}, got {len(tasks)}")
    task_text = tasks[0]["task"]

    first = pq.read_table(episodes(a.demo)[0])
    ref = {c: first.column(c)[0].as_py() for c in ("left_tactile_image", "right_tactile_image")}  # no-contact frame

    sources = [(p, False) for p in episodes(a.demo)]
    if a.dagger is not None:
        rep = a.dagger_repeat or max(1, round(n_frames(a.demo) / max(n_frames(a.dagger), 1)))
        sources += [(p, True) for p in episodes(a.dagger)] * rep
        print(f"demo {n_frames(a.demo)} frames, DAgger {n_frames(a.dagger)} frames x{rep}")

    if a.out.exists():
        shutil.rmtree(a.out)
    (a.out / "meta").mkdir(parents=True)
    ep_lines, total = [], 0
    for ep, (path, prepend) in enumerate(sources):
        t = pq.read_table(path)
        cols = {RENAME.get(c, c): t.column(c).to_pylist() for c in list(RENAME) + KEEP}
        if prepend:  # no-contact baseline frame (copy of frame 0 with no-contact touch)
            for c in cols:
                cols[c] = [cols[c][0]] + cols[c]
            cols["observation.images.tactile_a"][0] = ref["left_tactile_image"]
            cols["observation.images.tactile_b"][0] = ref["right_tactile_image"]
        n = len(cols["index"])
        cols["frame_index"] = list(range(n))
        cols["timestamp"] = [i / fps for i in range(n)]
        cols["episode_index"] = [ep] * n
        cols["index"] = list(range(total, total + n))
        cols["task_index"] = [0] * n
        out = a.out / f"data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        hf_meta = json.loads(t.schema.metadata[b"huggingface"])  # keeps the HF Image feature types (decoding)
        hf_meta["info"]["features"] = {RENAME.get(k, k): v for k, v in hf_meta["info"]["features"].items()
                                       if k in RENAME or k in KEEP}
        schema = pa.schema([(RENAME.get(f.name, f.name), f.type) for f in t.schema if f.name in RENAME or f.name in KEEP],
                           metadata={b"huggingface": json.dumps(hf_meta).encode()})
        pq.write_table(pa.table({f.name: cols[f.name] for f in schema}, schema=schema), out)
        ep_lines.append({"episode_index": ep, "tasks": [task_text], "length": n})
        total += n

    feats = {RENAME.get(k, k): v for k, v in info_src["features"].items() if k in RENAME or k in KEEP}
    for k in ("observation.state", "action"):
        feats[k]["names"] = [f"joint{i}" for i in range(7)] + ["gripper"]
    info = dict(info_src, total_episodes=len(ep_lines), total_frames=total, total_tasks=1,
                total_chunks=(len(ep_lines) - 1) // 1000 + 1, splits={"train": f"0:{len(ep_lines)}"}, features=feats)
    (a.out / "meta/info.json").write_text(json.dumps(info, indent=2))
    (a.out / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": task_text}) + "\n")
    (a.out / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_lines))
    # v2.1 needs per-episode stats; N0-VTLA computes its own norm stats, so a light placeholder is enough.
    stats = []
    for e in ep_lines:
        st = {}
        for k in ("observation.state", "action"):
            st[k] = {"min": [0.0] * 8, "max": [1.0] * 8, "mean": [0.0] * 8, "std": [1.0] * 8, "count": [e["length"]]}
        for k in ("observation.images.top", "observation.images.wrist_l", "observation.images.tactile_a",
                  "observation.images.tactile_b"):
            st[k] = {"min": [[[0.0]]] * 3, "max": [[[1.0]]] * 3, "mean": [[[0.5]]] * 3, "std": [[[0.25]]] * 3,
                     "count": [e["length"]]}
        for k in KEEP:
            st[k] = {"min": [0], "max": [e["length"]], "mean": [0.0], "std": [1.0], "count": [e["length"]]}
        stats.append({"episode_index": e["episode_index"], "stats": st})
    (a.out / "meta/episodes_stats.jsonl").write_text("".join(json.dumps(s) + "\n" for s in stats))
    np.save(a.out / "meta/noncontact_tactile_ab.npy", np.array([ref["left_tactile_image"]["bytes"],
                                                                 ref["right_tactile_image"]["bytes"]], dtype=object),
            allow_pickle=True)
    print(f"wrote {a.out}: {len(ep_lines)} episodes, {total} frames, task: {task_text[:60]}...")


if __name__ == "__main__":
    main()
