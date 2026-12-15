from huggingface_hub import HfApi, hf_hub_download
api = HfApi(); rid = "yrpark/openvitac-openvtla-data"
api.upload_folder(repo_id=rid, repo_type="dataset",
    folder_path="/workspace/openpi_data/lerobot/openvitac/empty_can_selection_dagger_gelsight",
    path_in_repo="lerobot/openvitac/empty_can_selection_dagger_gelsight", delete_patterns=["*"],
    commit_message="empty_can_selection DAgger training data: r1 + r2")
print("CONVERTED DONE", flush=True)
api.upload_folder(repo_id=rid, repo_type="dataset",
    folder_path="/workspace/OpenViTac/eval_result/openpi_dagger/empty_can_selection/deploy_empty_can_selection/2026-11-25_00:06:25/dagger",
    path_in_repo="raw/empty_can_selection_dagger_r2", allow_patterns=["*.hdf5"],
    commit_message="Add empty_can_selection DAgger r2 raw rollouts")
print("RAW DONE", flush=True)
p = hf_hub_download(rid, "README.md", repo_type="dataset", force_download=True)
s = open(p).read()
a = s.index("## empty_can_selection DAgger (round 1)")
b = s.find("\n## ", a + 5)
new = """## empty_can_selection DAgger (rounds 1 + 2)

Expert-correction data for `openvtla_empty_can_selection_dagger(_event)` (tactile_base `docs/dagger.md`).

- `raw/empty_can_selection_dagger_r1/<seed>_<success|failed>.hdf5`: 50 rollouts (seeds 20000-20049) of the base policy
  `yrpark/openvtla-empty_can_selection`; a scripted expert takes over on a wrong weight judgement: carrying the heavy can
  away (-> return it, grasp the empty can, drop it in the basket) or putting the empty can back (r1 rule
  `returning_empty` fired only after the can had dropped: 9/9 failed, dropped from the training data).
  31 base successes, 10 `carrying_heavy` corrections (all succeeded).
- `raw/empty_can_selection_dagger_r2/`: 50 rollouts (seeds 20050-20099) with the fixed rule `releasing_empty` (fires when
  the fingers start to open on the lifted empty can near its work pose -> re-grip, lift, basket). 27 base successes,
  7 `carrying_heavy` + 13 `releasing_empty` corrections (all succeeded), 3 base failures without a weight error
  (empty can carried to the basket but not released before the step limit).
  Per frame: images, state, action, source, `event_rule` / `event_valid` (lifted can is the empty one), `goal`, `held`,
  `held_empty`, `held_dz`, `held_dxy`, `empty_in_basket`, `can_dz`, `gripper_q` (r2), sim step.
- `lerobot/openvitac/empty_can_selection_dagger_gelsight/`: training data from r1 + r2 (30 expert corrections + 58 base
  successes, 20,984 frames) + AnyTouch2 cache (GPU fp16) + `tactile/event_empty.npy` (dense: 1 = the lifted can is the
  empty one (11,270), 0 = the heavy one (1,638), -1 = no can lifted (8,076)) + `tactile/frame_info.npz`.
"""
s = s[:a] + new + (s[b:] if b != -1 else "")
api.upload_file(path_or_fileobj=s.encode(), path_in_repo="README.md", repo_id=rid, repo_type="dataset",
                commit_message="README: empty_can_selection DAgger r1 + r2")
print("UPLOAD DONE", flush=True)
