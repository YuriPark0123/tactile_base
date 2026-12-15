#!/bin/bash
# Keep gear r2 DAgger collection going: when a launch falls into the slow solver state (reset > 600 s -> exception),
# kill it and relaunch from the next seed in a fresh process. Stops at seed LAST.
LAST=20061
START=${1:-}
cd /workspace/OpenViTac
logdir=eval_result/openpi_dagger/gear_assembly/deploy_gear_assembly
n=0
while true; do
  d=$(ls -dt $logdir/*/ | head -1)
  if ! pgrep -f "scripts/eval_policy.py gear_assembly" >/dev/null; then
    echo "[watchdog] collection process ended $(date)"; break
  fi
  if grep -aq "occurred exception" $d/log.log 2>/dev/null; then
    bad=$(grep -a "occurred exception" $d/log.log | head -1 | grep -o "Seed [0-9]*" | grep -o "[0-9]*")
    echo "[watchdog] exception at seed $bad in $d $(date)"
    pkill -9 -f "scripts/eval_policy.py gear_assembly"
    sleep 30
    next=$((bad + 1)); [ $next -gt $LAST ] && break
    n=$((n + 1))
    OPENVITAC_LIVESTREAM=0 OMNI_KIT_ACCEPT_EULA=yes nohup /root/miniconda3/envs/OpenViTac/bin/python scripts/eval_policy.py \
      gear_assembly task_config/gelsight_slowreset.yml policy/openpi_dagger/deploy_gear_assembly.yml \
      --start_seed $next --max_seed -1 --total_num $((LAST - next + 1)) --eval_step_timeout_seconds 0 --headless \
      > /workspace/openpi_data/logs/dagger_collect_gear_r2_w$n.log 2>&1 &
    echo "[watchdog] relaunched from $next $(date)"
    sleep 60
  fi
  sleep 30
done
