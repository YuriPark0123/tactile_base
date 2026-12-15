#!/bin/bash
# After gear r2 DAgger collection: gather r2 rollouts, convert gear r1+r2, upload data to HF, then start the
# grasp_chip base evaluation (20 seeds) with the solver-speed watchdog runner.
source /workspace/openpi_data/env.sh
G=/workspace/OpenViTac/eval_result/openpi_dagger/gear_assembly/deploy_gear_assembly
R1=$G/2026-11-23_13:48:16/dagger
RAW2=/workspace/openpi_data/raw/gear_assembly_dagger_r2
while pgrep -f "gear_watchdog.sh" >/dev/null || pgrep -f "scripts/eval_policy.py gear_assembly" >/dev/null; do sleep 30; done
echo "[after] gear collection finished $(date)"

# r2 rollouts are spread over several launches (plugin fixes, watchdog relaunches); collect them in one folder
mkdir -p $RAW2
for d in $G/2026-11-25_*/dagger; do
  for f in $d/*.hdf5; do [ -f "$f" ] && cp -l "$f" $RAW2/; done
done
echo "[after] r2 rollouts: $(ls $RAW2 | wc -l)"

cd /workspace/tactile_base
uv run examples/openvitac/convert_dagger.py --src $R1 $RAW2 --repo-id openvitac/gear_assembly_dagger_gelsight \
  --event-name blocked --overwrite > /workspace/openpi_data/logs/convert_dagger_gear_r2.log 2>&1
echo "[after] convert exit $? $(date)"
grep -a "rollouts ->\|wrote" /workspace/openpi_data/logs/convert_dagger_gear_r2.log
# switch the GPU to grasp_chip: policy server + base eval (runs while gear is being converted)
pkill -f "policy.config openvtla_gear_assembly"; sleep 20
cd /workspace/tactile_base
XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 nohup uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config openvtla_grasp_chip --policy.dir checkpoints/openvtla_grasp_chip/baseline/19999 \
  > /workspace/openpi_data/logs/serve_chip_eval.log 2>&1 &
until grep -q "server listening" /workspace/openpi_data/logs/serve_chip_eval.log; do sleep 5; done
cd /workspace/OpenViTac
nohup /root/miniconda3/envs/OpenViTac/bin/python scripts/run_force_seeds.py --out eval_result/openpi/grasp_chip/base20_watchdog \
  --seeds 10000-10019 -- grasp_chip task_config/grasp_chip.yml policy/openpi/abs_joint/deploy_openvtla_grasp_chip.yml \
  --eval_step_timeout_seconds 0 --headless > /workspace/openpi_data/logs/eval_chip_base20_watchdog.log 2>&1 &
echo "[after] chip base eval started $(date)"

cd /workspace/tactile_base
.venv/bin/python - <<'EOF'
from huggingface_hub import HfApi
api = HfApi(); rid = "yrpark/openvitac-openvtla-data"
api.upload_folder(repo_id=rid, repo_type="dataset",
    folder_path="/workspace/openpi_data/lerobot/openvitac/gear_assembly_dagger_gelsight",
    path_in_repo="lerobot/openvitac/gear_assembly_dagger_gelsight", delete_patterns=["*"],
    commit_message="gear_assembly DAgger training data: r1 + r2")
print("[after] CONVERTED UPLOADED", flush=True)
api.upload_folder(repo_id=rid, repo_type="dataset", folder_path="/workspace/openpi_data/raw/gear_assembly_dagger_r2",
    path_in_repo="raw/gear_assembly_dagger_r2", allow_patterns=["*.hdf5"],
    commit_message="Add gear_assembly DAgger r2 raw rollouts")
print("[after] RAW UPLOADED", flush=True)
EOF
echo "[after] done $(date)"
