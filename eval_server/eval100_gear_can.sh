#!/bin/bash
# 100-episode base evals (seeds 10000-10099) for gear_assembly, then empty_can_selection.
# Per task: swap the policy server (mem fraction 0.4), run eval_policy.py; when a launch falls into the slow
# solver state (reset > 600 s -> "occurred exception"), kill it and relaunch from that same seed (max 3 tries/seed).
cd /workspace/OpenViTac
PY=/root/miniconda3/envs/OpenViTac/bin/python
L=/workspace/openpi_data/logs
FIRST=10000; LAST=10099

start_server() {  # $1 = config name
  CK=/workspace/tactile_base/checkpoints/$1/baseline
  if [ ! -d $CK/19999/params ]; then
    (cd /workspace/tactile_base && HF_XET_CHUNK_CACHE_SIZE_BYTES=0 .venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('yrpark/$1'.replace('openvtla_','openvtla-'), local_dir='$CK',
    allow_patterns=['19999/params/*','19999/assets/*','19999/_CHECKPOINT_METADATA'])") > $L/dl_$1.log 2>&1
    echo "[eval100] downloaded $1: $(du -sh $CK | cut -f1) $(date)"
  fi
  for p in $(pgrep -f "scripts/serve_policy.py"); do kill $p; done
  sleep 20; rm -f $L/serve_$1_eval100.log
  (cd /workspace/tactile_base && XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 nohup uv run scripts/serve_policy.py --port 8000 \
     policy:checkpoint --policy.config $1 --policy.dir checkpoints/$1/baseline/19999 > $L/serve_$1_eval100.log 2>&1 &)
  until grep -q "server listening" $L/serve_$1_eval100.log 2>/dev/null; do sleep 10; done
  echo "[eval100] server $1 ready $(date)"
}

done_seeds() {  # seeds with success/failed in this run's dirs
  cat $RUNLIST 2>/dev/null | while read d; do grep -a -o "Seed [0-9]* \(success\|failed\)" $d/log.log 2>/dev/null; done \
    | awk '{print $2}' | sort -u
}

run_task() {  # $1 task, $2 task_config
  T=$1; CFG=$2; NAME=openvtla_$T
  ROOT=eval_result/openpi/$T/deploy_openvtla_$T
  RUNLIST=$L/eval100_${T}_dirs.txt; : > $RUNLIST
  start_server $NAME
  declare -A tries
  while true; do
    ds=$(done_seeds)
    next=""; for s in $(seq $FIRST $LAST); do echo "$ds" | grep -qx $s || { [ "${tries[$s]:-0}" -lt 3 ] && { next=$s; break; }; }; done
    [ -z "$next" ] && break
    tries[$next]=$(( ${tries[$next]:-0} + 1 ))
    before=$(ls -d $ROOT/*/ 2>/dev/null | sort)
    echo "[eval100] $T launch from $next (try ${tries[$next]}) $(date)"
    OPENVITAC_LIVESTREAM=0 OMNI_KIT_ACCEPT_EULA=yes nohup $PY scripts/eval_policy.py $T $CFG \
      policy/openpi/abs_joint/deploy_openvtla_$T.yml --start_seed $next --max_seed $LAST --total_num $((LAST - next + 1)) \
      --eval_step_timeout_seconds 0 --headless > $L/eval100_${T}_$next.log 2>&1 &
    pid=$!
    d=""; while [ -z "$d" ] && kill -0 $pid 2>/dev/null; do sleep 15; d=$(comm -13 <(echo "$before") <(ls -d $ROOT/*/ 2>/dev/null | sort) | head -1); done
    [ -n "$d" ] && echo $d >> $RUNLIST
    while kill -0 $pid 2>/dev/null; do
      if [ -n "$d" ] && grep -aq "occurred exception" $d/log.log 2>/dev/null; then
        echo "[eval100] $T exception: $(grep -a 'occurred exception' $d/log.log | head -1) -> relaunch"
        kill -9 $pid; pkill -9 -f "scripts/eval_policy.py $T"; sleep 30; break
      fi
      sleep 30
    done
  done
  ds=$(done_seeds)
  n=$(echo "$ds" | grep -c .)
  s=$(cat $RUNLIST | while read d; do grep -a -o "Seed [0-9]* success" $d/log.log; done | awk '{print $2}' | sort -u | wc -l)
  echo "[eval100] $T RESULT: $s/$n success (dirs: $(tr '\n' ' ' < $RUNLIST)) $(date)"
}

run_task gear_assembly task_config/gelsight.yml
run_task empty_can_selection task_config/gelsight_slowreset.yml
echo "[eval100] ALL DONE $(date)"
