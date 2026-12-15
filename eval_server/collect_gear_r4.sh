#!/bin/bash
# gear_assembly DAgger r4: on-policy collection with the DAgger+event r3 model (yrpark/openvtla-gear_assembly-dagger_event_still-r3),
# r1/r2 triggers + r4 triggers (policy/openpi_dagger/deploy_gear_assembly_r4.yml). Seeds 20062-20121 (r1: 20000-20031, r2: 20032-20061).
# Starts when the grasp_chip event-head 100-ep eval (eval100_dagger_ext_event2.sh) has finished. A launch that hits the slow
# solver state (reset > 600 s -> "occurred exception") is killed and relaunched from the next seed.
L=/workspace/openpi_data/logs; TB=/workspace/tactile_base; PY=/root/miniconda3/envs/OpenViTac/bin/python
FIRST=20062; LAST=20121
while pgrep -f "eval100_dagger_ext_event2[.]sh" >/dev/null; do sleep 60; done
CFG=openvtla_gear_assembly_dagger_event_still; CK=$TB/checkpoints/$CFG/r3
for p in $(pgrep -f "scripts/serve_policy.py"); do kill $p; done; sleep 20
(cd $TB && HF_XET_CHUNK_CACHE_SIZE_BYTES=0 .venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('yrpark/openvtla-gear_assembly-dagger_event_still-r3', local_dir='$CK', allow_patterns=['4999/*'])") > $L/dl_gear_r4_policy.log 2>&1
rm -f $L/serve_gear_r4.log
(cd $TB && XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 nohup uv run scripts/serve_policy.py --port 8000 \
   policy:checkpoint --policy.config $CFG --policy.dir $CK/4999 > $L/serve_gear_r4.log 2>&1 &)
until grep -q "server listening" $L/serve_gear_r4.log 2>/dev/null; do sleep 10; done
echo "[r4] server ready $(date)"
cd /workspace/OpenViTac
ROOT=eval_result/openpi_dagger/gear_assembly/deploy_gear_assembly_r4
next=$FIRST; n=0
while [ $next -le $LAST ]; do
  before=$(ls -d $ROOT/*/ 2>/dev/null | sort); n=$((n+1))
  echo "[r4] launch from $next $(date)"
  OPENVITAC_LIVESTREAM=0 OMNI_KIT_ACCEPT_EULA=yes nohup $PY scripts/eval_policy.py gear_assembly task_config/gelsight_slowreset.yml \
    policy/openpi_dagger/deploy_gear_assembly_r4.yml --start_seed $next --max_seed -1 --total_num $((LAST - next + 1)) \
    --eval_step_timeout_seconds 0 --headless > $L/collect_gear_r4_$n.log 2>&1 &
  pid=$!
  d=""; while [ -z "$d" ] && kill -0 $pid 2>/dev/null; do sleep 15; d=$(comm -13 <(echo "$before") <(ls -d $ROOT/*/ 2>/dev/null | sort) | head -1); done
  bad=""
  while kill -0 $pid 2>/dev/null; do
    if [ -n "$d" ] && grep -aq "occurred exception" $d/log.log 2>/dev/null; then
      bad=$(grep -a "occurred exception" $d/log.log | head -1 | grep -o "Seed [0-9]*" | grep -o "[0-9]*")
      echo "[r4] exception at seed $bad -> relaunch from $((bad+1))"; kill -9 $pid; sleep 30; break
    fi
    sleep 30
  done
  [ -z "$bad" ] && break
  next=$((bad + 1))
done
for p in $(pgrep -f "scripts/serve_policy.py"); do kill $p; done
echo "[r4] rollouts: $(ls $ROOT/*/dagger/*.hdf5 2>/dev/null | wc -l) $(date)"
grep -ah "\[dagger\] intervention [0-9]* at\|intervention done" $ROOT/*/log.log $L/collect_gear_r4_*.log 2>/dev/null | grep -o "[a-z_]*_[a-z_]*$\|success=[A-Za-z]*" | sort | uniq -c
echo "[r4] DONE $(date)"
