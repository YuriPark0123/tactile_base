#!/bin/bash
# After grasp_chip r1 DAgger collection: convert and upload to HF.
source /workspace/openpi_data/env.sh
R=/workspace/OpenViTac/eval_result/openpi_dagger/grasp_chip/r1/dagger
while pgrep -f "run_force_seeds.py --out eval_result/openpi_dagger/grasp_chip/r1" >/dev/null; do sleep 30; done
echo "[after] chip collection finished $(date): $(ls $R | wc -l) rollouts"
cd /workspace/tactile_base
uv run examples/openvitac/convert_dagger.py --src $R --repo-id openvitac/grasp_chip_dagger_gelsight \
  --event-name impact --overwrite > /workspace/openpi_data/logs/convert_dagger_chip_r1.log 2>&1
echo "[after] convert exit $? $(date)"
grep -a "rollouts ->\|wrote" /workspace/openpi_data/logs/convert_dagger_chip_r1.log
.venv/bin/python - <<'EOF'
from huggingface_hub import HfApi
api = HfApi(); rid = "yrpark/openvitac-openvtla-data"
api.upload_folder(repo_id=rid, repo_type="dataset",
    folder_path="/workspace/openpi_data/lerobot/openvitac/grasp_chip_dagger_gelsight",
    path_in_repo="lerobot/openvitac/grasp_chip_dagger_gelsight", delete_patterns=["*"],
    commit_message="Add grasp_chip DAgger r1 training data")
print("[after] CONVERTED UPLOADED", flush=True)
api.upload_folder(repo_id=rid, repo_type="dataset",
    folder_path="/workspace/OpenViTac/eval_result/openpi_dagger/grasp_chip/r1/dagger",
    path_in_repo="raw/grasp_chip_dagger_r1", allow_patterns=["*.hdf5"],
    commit_message="Add grasp_chip DAgger r1 raw rollouts")
print("[after] RAW UPLOADED", flush=True)
EOF
echo "[after] done $(date)"
