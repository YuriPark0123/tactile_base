"""Candidate tactile event labels for a DAgger dataset, scored by how well touch alone predicts them.

Labels are recomputed per training frame from the privileged diagnostics recorded in the raw DAgger rollouts
(`raw/<task>_dagger_r*/<seed>_*.hdf5`), matched to the converted dataset through tactile/frame_info.npz (seed, frame).
Each candidate (binary, or one-vs-rest for each class of a multi-class label) is scored with the held-out linear probe
of scripts/diag_event_head.py (frozen AnyTouch2 cls_pool2 tokens, rollout-grouped 5-fold CV). No evaluation seed is
used: this only chooses which label to train with.

    JAX_PLATFORMS=cpu uv run scripts/label_probe.py --task insert_USB --dataset <.../lerobot/openvitac/insert_USB_dagger_gelsight> \
        --raw <.../raw/insert_USB_dagger_r1> [--save <name>]   # --save writes tactile/event_<name>.npy (+ classes json)
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import sys

import h5py
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from diag_event_head import auroc, avg_precision, probe  # noqa: E402

from openpi.tactile import anytouch2 as at2  # noqa: E402

PLUG_LEN = 0.0124


def usb_labels(d: dict) -> dict[str, np.ndarray]:
    """insert_USB contact phases from the plug pose in the inserted-target frame (z = 0 inserted, 12.4 mm at the
    opening). Thresholds as in the DAgger plugin (zone 8 mm, contact 1.2 mm / 8 deg, opening 13.9 mm, inserted 3 mm)."""
    z, xy, tilt = d["rel_xyz"][:, 2], d["xy_err"], d["tilt_deg"]
    near = xy < 0.008
    below_opening = z < PLUG_LEN + 0.0015
    misaligned = (xy > 0.0012) | (tilt > 8.0)
    inserted = (z <= 0.003) & (xy < 0.002)
    rim = near & below_opening & (z > 0.003) & misaligned  # = the plugin's event rule, on every frame
    sliding = near & below_opening & (z > 0.003) & ~misaligned
    free = ~(rim | sliding | inserted)
    phase = np.select([free, rim, sliding, inserted], [0, 1, 2, 3], default=0)
    return {"phase": phase, "jam_dense": rim.astype(int), "in_slot": (rim | sliding | inserted).astype(int)}


def chip_labels(d: dict) -> dict[str, np.ndarray]:
    """grasp_chip contact states from the plugin diagnostics (held = bilateral pad contact, gap = chip above the plate
    floor, strain_ratio = chip strain / fracture strain, grip_open = fingers above the narrowest grip)."""
    held = d["held"] > 0.5
    touch = (d["gap"] < 0.001) & (d["over_plate"] > 0.5)
    phase = np.select([~held & ~touch, held & ~touch, held & touch, ~held & touch], [0, 1, 2, 3], default=0)
    squeeze = held & np.isfinite(d["strain_ratio"]) & (np.nan_to_num(d["strain_ratio"]) > 0.5)
    phase5 = np.where(squeeze, 4, phase)  # r1 rollouts have no strain record: their held frames keep classes 1/2
    return {"phase": phase, "phase5": phase5, "plate_touch_held": (held & touch).astype(int),
            "squeeze_high": np.where(np.isfinite(d["strain_ratio"]), (held & (d["strain_ratio"] > 0.5)).astype(int), -1),
            "slip_open": (held & (d["grip_open"] > 0.0002)).astype(int)}


def gear_labels(d: dict) -> dict[str, np.ndarray]:
    """gear_assembly contact states. Held = left finger (state[:, 7]) closed on the gear (~0.0106 m; 0 = closed on
    nothing, 0.039 = open, 0.02 = reset). Near the shaft = red gear within 6 mm of the shaft axis. The held gear's height
    above the assembly pose is bimodal (r5, before the turn): seated -1.5..3 mm (peak 2-2.5, these gears turn the pair),
    blocked on the teeth 3.5..7 mm (peak 5-5.5). Seated = < 3 mm, blocked = 3.5-10 mm, 3-3.5 mm unknown."""
    g = d["state"][:, 7]
    held = (g > 0.005) & (g < 0.016)
    dz, xy = d["red_rel"][:, 2], d["red_xy"]
    near = xy < 0.006
    blocked = held & near & (dz > 0.0035) & (dz < 0.010)
    seated = held & near & (dz < 0.003)
    between = held & near & (dz >= 0.003) & (dz <= 0.0035)
    contact = np.select([~held, blocked, seated, between], [0, 2, 3, -1], default=1)
    bvs = np.where(blocked, 1, np.where(seated, 0, -1))
    return {"contact": contact, "blocked_vs_seated": bvs}


LABELERS = {
    "gear_assembly": (gear_labels, ("state", "red_rel", "red_xy"),
                      {"contact": ["not_held", "held_in_air", "held_blocked", "held_seated"]}),
    "insert_USB": (usb_labels, ("rel_xyz", "xy_err", "tilt_deg"), {"phase": ["free", "rim_misaligned", "sliding_in", "inserted"]}),
    "grasp_chip": (chip_labels, ("held", "gap", "over_plate", "strain_ratio", "grip_open"),
                   {"phase": ["not_held", "held_in_air", "held_on_plate", "released_on_plate"],
                    "phase5": ["not_held", "held_in_air", "held_on_plate", "released_on_plate", "held_squeezed"]}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--raw", nargs="+", required=True)
    ap.add_argument("--save", default=None, help="label name to write as tactile/event_<save>.npy")
    a = ap.parse_args()
    fn, keys, class_names = LABELERS[a.task]
    tac = pathlib.Path(a.dataset) / "tactile"
    fi = np.load(tac / "frame_info.npz")
    files = {}
    for r in a.raw:
        for p in glob.glob(f"{r}/*.hdf5"):
            files[int(pathlib.Path(p).name.split("_")[0])] = p
    labels: dict[str, np.ndarray] = {}
    for seed in np.unique(fi["seed"]):
        rows = np.where(fi["seed"] == seed)[0]
        with h5py.File(files[int(seed)], "r") as f:
            n_f = len(f["state"])
            lab = fn({k: (f[k][()] if k in f else np.full(n_f, np.nan, np.float32)) for k in keys})
        for k, v in lab.items():
            labels.setdefault(k, np.full(len(fi["seed"]), -1, np.int64))[rows] = v[fi["frame"][rows]]
    mm = np.load(tac / "anytouch2_checkpoint-4frames.npy", mmap_mode="r")
    n = len(fi["seed"])
    tok = np.concatenate([at2.select_tokens(mm[i:i + 1024], "cls_pool2") for i in range(0, n, 1024)])
    tok = tok.reshape(n, -1, tok.shape[-1]).astype(np.float32)
    feat = np.concatenate([tok[:, :9].mean(1), tok[:, 9:].mean(1)], -1)
    groups = fi["seed"]
    old = sorted(glob.glob(str(tac / "event_*.npy")))
    report = {}
    if old:
        y0 = np.load(old[0]); k = y0 >= 0; y = (y0[k] > 0.5).astype(np.float32)
        s = probe(feat[k], y, groups[k])
        report[f"current {pathlib.Path(old[0]).stem}"] = {"pos_rate": float(y.mean()), "auroc": auroc(s, y), "ap": avg_precision(s, y)}
    for name, lab in labels.items():
        k = lab >= 0
        classes = np.unique(lab[k])
        for c in (classes if len(classes) > 2 else [1]):
            y = (lab[k] == c).astype(np.float32)
            s = probe(feat[k], y, groups[k])
            cname = class_names.get(name, [str(i) for i in range(10)])[c] if len(classes) > 2 else "1"
            report[f"{name}={cname}"] = {"pos_rate": float(y.mean()), "auroc": auroc(s, y), "ap": avg_precision(s, y)}
    for k, v in report.items():
        print(f"{k:32s} pos {v['pos_rate']:.3f}  AUROC {v['auroc']:.3f}  AP {v['ap']:.3f}", flush=True)
    if a.save:
        for name, lab in labels.items():
            np.save(tac / f"event_{a.save}_{name}.npy", lab.astype(np.float32))
        (tac / f"event_{a.save}_classes.json").write_text(json.dumps(class_names))


if __name__ == "__main__":
    main()
