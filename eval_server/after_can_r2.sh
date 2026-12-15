#!/bin/bash
# After empty_can r2 collection: switch the GPU to gear r2 collection, convert empty_can r1+r2 meanwhile.
source /workspace/openpi_data/env.sh
CAN1=/workspace/OpenViTac/eval_result/openpi_dagger/empty_can_selection/deploy_empty_can_selection/2026-11-23_19:30:10/dagger
CAN2=/workspace/OpenViTac/eval_result/openpi_dagger/empty_can_selection/deploy_empty_can_selection/2026-11-25_00:06:25/dagger
while pgrep -f "scripts/eval_policy.py empty_can" >/dev/null; do sleep 20; done
echo "[after] can collection finished $(date)"
pkill -f "policy.config openvtla_empty_can_selection"; sleep 20
cd /workspace/tactile_base
XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 nohup uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config openvtla_gear_assembly --policy.dir checkpoints/openvtla_gear_assembly/baseline/19999 \
  > /workspace/openpi_data/logs/serve_gear_r2.log 2>&1 &
until grep -q "server listening" /workspace/openpi_data/logs/serve_gear_r2.log; do sleep 5; done
echo "[after] gear server up $(date)"
cd /workspace/OpenViTac
OPENVITAC_LIVESTREAM=0 OMNI_KIT_ACCEPT_EULA=yes nohup /root/miniconda3/envs/OpenViTac/bin/python scripts/eval_policy.py \
  gear_assembly task_config/gelsight_slowreset.yml policy/openpi_dagger/deploy_gear_assembly.yml \
  --start_seed 20032 --max_seed -1 --total_num 30 --eval_step_timeout_seconds 0 --headless \
  > /workspace/openpi_data/logs/dagger_collect_gear_r2.log 2>&1 &
echo "[after] gear r2 collection started $(date)"
cd /workspace/tactile_base
uv run examples/openvitac/convert_dagger.py --src $CAN1 $CAN2 --repo-id openvitac/empty_can_selection_dagger_gelsight \
  --event-name empty --event-mode dense --goal-from-episode-success --overwrite \
  > /workspace/openpi_data/logs/convert_dagger_can_r2.log 2>&1
echo "[after] convert exit $? $(date)"
grep -a "rollouts ->\|wrote" /workspace/openpi_data/logs/convert_dagger_can_r2.log
