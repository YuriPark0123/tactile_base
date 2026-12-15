#!/bin/bash
# After grasp_chip r2 DAgger collection (slip perturbations): convert r1 + r2 and upload.
# r2 seeds 20033/20036/20037 had the abandoned squeeze perturbation (mislabelled takeovers) -> excluded.
source /workspace/openpi_data/env.sh
R1=/workspace/OpenViTac/eval_result/openpi_dagger/grasp_chip/r1/dagger
R2=/workspace/OpenViTac/eval_result/openpi_dagger/grasp_chip/r2/dagger
RAW2=/workspace/openpi_data/raw/grasp_chip_dagger_r2
while pgrep -f "run_force_seeds.py --out eval_result/openpi_dagger/grasp_chip/r2" >/dev/null; do sleep 30; done
echo "[after] chip r2 collection finished $(date): $(ls $R2 | wc -l) rollouts"
mkdir -p $RAW2
for f in $R2/*.hdf5; do
  case $(basename $f) in 20033_*|20036_*|20037_*) ;; *) cp -l $f $RAW2/ ;; esac
done
echo "[after] r2 kept: $(ls $RAW2 | wc -l)"
cd /workspace/tactile_base
uv run examples/openvitac/convert_dagger.py --src $R1 $RAW2 --repo-id openvitac/grasp_chip_dagger_gelsight \
  --event-name impact --overwrite > /workspace/openpi_data/logs/convert_dagger_chip_r2.log 2>&1
echo "[after] convert exit $? $(date)"
grep -a "rollouts ->\|wrote" /workspace/openpi_data/logs/convert_dagger_chip_r2.log
.venv/bin/python - <<'EOF'
from huggingface_hub import HfApi
api = HfApi(); rid = "yrpark/openvitac-openvtla-data"
api.upload_folder(repo_id=rid, repo_type="dataset",
    folder_path="/workspace/openpi_data/lerobot/openvitac/grasp_chip_dagger_gelsight",
    path_in_repo="lerobot/openvitac/grasp_chip_dagger_gelsight", delete_patterns=["*"],
    commit_message="grasp_chip DAgger training data: r1 + r2")
print("[after] CONVERTED UPLOADED", flush=True)
api.upload_folder(repo_id=rid, repo_type="dataset", folder_path="/workspace/openpi_data/raw/grasp_chip_dagger_r2",
    path_in_repo="raw/grasp_chip_dagger_r2", allow_patterns=["*.hdf5"],
    commit_message="Add grasp_chip DAgger r2 raw rollouts (slip perturbations)")
print("[after] RAW UPLOADED", flush=True)
EOF
echo "[after] done $(date)"
