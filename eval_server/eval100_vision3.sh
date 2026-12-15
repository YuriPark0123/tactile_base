#!/bin/bash
# pi0.5 vision-only 100-episode evals (seeds 10000-10099) for gear_assembly, empty_can_selection, insert_USB.
# Runs after the gear DAgger+event 100-ep extension finishes: stops eval100_dagger_ext_event.sh at that point, runs these
# three, then resumes the remaining event-head models with eval100_dagger_ext_event2.sh.
L=/workspace/openpi_data/logs; TB=/workspace/tactile_base; PY=/root/miniconda3/envs/OpenViTac/bin/python
FIRST=10000; LAST=10099; RES=$L/eval100_vision_results.txt
until grep -q "gear_assembly_dagger_event_still_r3 RESULT" $L/eval100_dagger_ext_event.log; do sleep 60; done
for p in $(pgrep -f "bash eval100_dagger_ext_event[.]sh"); do kill $p; done
sleep 5; for p in $(pgrep -f "scripts/serve_policy.py") $(pgrep -f "scripts/eval_policy.py"); do kill -9 $p; done
echo "[vis] stopped event driver after gear $(date)"
cd /workspace/OpenViTac
task_cfg() { case $1 in empty_can_selection) echo task_config/gelsight_slowreset.yml ;; *) echo task_config/gelsight.yml ;; esac; }
for T in gear_assembly empty_can_selection insert_USB; do
  CFGNAME=pi05_vision_$T; CK=$TB/checkpoints/$CFGNAME/baseline; TAG=$CFGNAME
  echo "[vis] === $T $(date)"
  for p in $(pgrep -f "scripts/serve_policy.py"); do kill $p; done
  rm -rf $TB/checkpoints/openvtla_*_dagger*/r*/4999 $TB/checkpoints/pi05_vision_*/baseline/19999; sleep 20
  (cd $TB && HF_XET_CHUNK_CACHE_SIZE_BYTES=0 .venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('yrpark/pi05-vision-$T', local_dir='$CK', allow_patterns=['19999/*'])") > $L/dl_$TAG.log 2>&1 || { echo "[vis] $T download FAILED"; continue; }
  rm -f $L/serve_${TAG}_100.log
  (cd $TB && XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 nohup uv run scripts/serve_policy.py --port 8000 \
     policy:checkpoint --policy.config $CFGNAME --policy.dir $CK/19999 > $L/serve_${TAG}_100.log 2>&1 &)
  w=0; until grep -q "server listening" $L/serve_${TAG}_100.log 2>/dev/null; do sleep 10; w=$((w+10)); [ $w -gt 900 ] && break; done
  grep -q "server listening" $L/serve_${TAG}_100.log || { echo "[vis] $T server FAILED"; continue; }
  echo "[vis] $T server ready $(date)"
  DEPLOY=policy/openpi/abs_joint/deploy_pi05_vision_$T.yml; ROOT=eval_result/openpi/$T/deploy_pi05_vision_$T
  RUNLIST=$L/eval100_${TAG}_dirs.txt; : > $RUNLIST
  unset tries; declare -A tries
  while true; do
    ds=$(cat $RUNLIST | while read d; do grep -a -o "Seed [0-9]* \(success\|failed\)" $d/log.log 2>/dev/null; done | awk '{print $2}' | sort -u)
    next=""; for s in $(seq $FIRST $LAST); do echo "$ds" | grep -qx $s || { [ "${tries[$s]:-0}" -lt 3 ] && { next=$s; break; }; }; done
    [ -z "$next" ] && break
    tries[$next]=$(( ${tries[$next]:-0} + 1 ))
    before=$(ls -d $ROOT/*/ 2>/dev/null | sort)
    echo "[vis] $T launch from $next (try ${tries[$next]}) $(date)"
    OPENVITAC_LIVESTREAM=0 OMNI_KIT_ACCEPT_EULA=yes nohup $PY scripts/eval_policy.py $T $(task_cfg $T) $DEPLOY \
      --start_seed $next --max_seed $LAST --total_num $((LAST - next + 1)) \
      --eval_step_timeout_seconds 0 --headless > $L/eval100_${TAG}_$next.log 2>&1 &
    pid=$!
    d=""; while [ -z "$d" ] && kill -0 $pid 2>/dev/null; do sleep 15; d=$(comm -13 <(echo "$before") <(ls -d $ROOT/*/ 2>/dev/null | sort) | head -1); done
    [ -n "$d" ] && echo $d >> $RUNLIST
    while kill -0 $pid 2>/dev/null; do
      if [ -n "$d" ] && grep -aq "occurred exception" $d/log.log 2>/dev/null; then
        echo "[vis] $T exception -> relaunch"; kill -9 $pid; sleep 30; break
      fi
      sleep 30
    done
  done
  all=$(cat $RUNLIST | while read d; do grep -a -o "Seed [0-9]* \(success\|failed\)" $d/log.log; done | sort -u)
  n=$(echo "$all" | grep -c .); s=$(echo "$all" | grep -c success)
  echo "[vis] $T RESULT(100) $s/$n $(date)"; echo "$TAG $s/$n $(tr '\n' ' ' < $RUNLIST)" >> $RES
done
for p in $(pgrep -f "scripts/serve_policy.py"); do kill $p; done
echo "[vis] ALL DONE $(date) -> resuming event-head models"
cd $L && nohup bash eval100_dagger_ext_event2.sh > eval100_dagger_ext_event2.log 2>&1 &
