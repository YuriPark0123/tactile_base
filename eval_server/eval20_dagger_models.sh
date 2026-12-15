#!/bin/bash
# 20-episode sim evals (seeds 10000-10019) of the 10 DAgger fine-tunes on HF (yrpark/openvtla-<task>-<variant>-<r>).
# Per model: download -> checkpoints/openvtla_<task>_<variant>/<r>/4999, serve (mem fraction 0.4), eval with a copy of the
# base deploy yml named deploy_openvtla_<task>_<variant>_<r>.yml (so results land in their own dir), then delete the local
# checkpoint (disk is nearly full; the model stays on HF). Slow-solver launches (reset > 600 s exception) are killed and
# relaunched from the same seed (max 3 tries per seed). Same task configs as the base evals.
cd /workspace/OpenViTac
PY=/root/miniconda3/envs/OpenViTac/bin/python
L=/workspace/openpi_data/logs
TB=/workspace/tactile_base
FIRST=10000; LAST=10019
RES=$L/eval20_dagger_results.txt

MODELS="insert_USB:dagger:r1 insert_USB:dagger_event:r1
gear_assembly:dagger:r1 gear_assembly:dagger_event:r1 gear_assembly:dagger:r2 gear_assembly:dagger_event:r2
empty_can_selection:dagger:r1 empty_can_selection:dagger_event:r1 empty_can_selection:dagger:r2 empty_can_selection:dagger_event:r2"

task_cfg() { case $1 in empty_can_selection) echo task_config/gelsight_slowreset.yml ;; *) echo task_config/gelsight.yml ;; esac; }

for m in $MODELS; do
  IFS=: read T V R <<< "$m"
  CFGNAME=openvtla_${T}_${V}; CK=$TB/checkpoints/$CFGNAME/$R
  TAG=${T}_${V}_${R}; DEPLOY=policy/openpi/abs_joint/deploy_openvtla_$TAG.yml
  ROOT=eval_result/openpi/$T/deploy_openvtla_$TAG
  echo "[eval20] === $TAG $(date)"
  for p in $(pgrep -f "scripts/serve_policy.py"); do kill $p; done
  rm -rf $TB/checkpoints/openvtla_*_dagger*/r*/4999 2>/dev/null
  sleep 10
  (cd $TB && HF_XET_CHUNK_CACHE_SIZE_BYTES=0 .venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('yrpark/openvtla-$T-$V-$R', local_dir='$CK', allow_patterns=['4999/*'])") > $L/dl_$TAG.log 2>&1 \
    || { echo "[eval20] $TAG download FAILED"; echo "$TAG download_failed" >> $RES; continue; }
  echo "[eval20] $TAG downloaded $(du -sh $CK | cut -f1) $(date)"
  (cd $TB && XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 nohup uv run scripts/serve_policy.py --port 8000 \
     policy:checkpoint --policy.config $CFGNAME --policy.dir $CK/4999 > $L/serve_$TAG.log 2>&1 &)
  w=0; until grep -q "server listening" $L/serve_$TAG.log 2>/dev/null; do sleep 10; w=$((w+10)); [ $w -gt 900 ] && break; done
  grep -q "server listening" $L/serve_$TAG.log || { echo "[eval20] $TAG server FAILED"; echo "$TAG server_failed" >> $RES; continue; }
  echo "[eval20] $TAG server ready $(date)"
  sed "s#debug/openpi_obs_openvtla_$T#debug/openpi_obs_openvtla_$TAG#" policy/openpi/abs_joint/deploy_openvtla_$T.yml > $DEPLOY
  RUNLIST=$L/eval20_${TAG}_dirs.txt; : > $RUNLIST
  unset tries; declare -A tries
  while true; do
    ds=$(cat $RUNLIST | while read d; do grep -a -o "Seed [0-9]* \(success\|failed\)" $d/log.log 2>/dev/null; done | awk '{print $2}' | sort -u)
    next=""; for s in $(seq $FIRST $LAST); do echo "$ds" | grep -qx $s || { [ "${tries[$s]:-0}" -lt 3 ] && { next=$s; break; }; }; done
    [ -z "$next" ] && break
    tries[$next]=$(( ${tries[$next]:-0} + 1 ))
    before=$(ls -d $ROOT/*/ 2>/dev/null | sort)
    echo "[eval20] $TAG launch from $next (try ${tries[$next]}) $(date)"
    OPENVITAC_LIVESTREAM=0 OMNI_KIT_ACCEPT_EULA=yes nohup $PY scripts/eval_policy.py $T $(task_cfg $T) $DEPLOY \
      --start_seed $next --max_seed $LAST --total_num $((LAST - next + 1)) \
      --eval_step_timeout_seconds 0 --headless > $L/eval20_${TAG}_$next.log 2>&1 &
    pid=$!
    d=""; while [ -z "$d" ] && kill -0 $pid 2>/dev/null; do sleep 15; d=$(comm -13 <(echo "$before") <(ls -d $ROOT/*/ 2>/dev/null | sort) | head -1); done
    [ -n "$d" ] && echo $d >> $RUNLIST
    while kill -0 $pid 2>/dev/null; do
      if [ -n "$d" ] && grep -aq "occurred exception" $d/log.log 2>/dev/null; then
        echo "[eval20] $TAG exception: $(grep -a 'occurred exception' $d/log.log | head -1) -> relaunch"
        kill -9 $pid; sleep 30; break
      fi
      sleep 30
    done
  done
  all=$(cat $RUNLIST | while read d; do grep -a -o "Seed [0-9]* \(success\|failed\)" $d/log.log; done | sort -u)
  n=$(echo "$all" | grep -c .); s=$(echo "$all" | grep -c success)
  echo "[eval20] $TAG RESULT $s/$n $(date)"
  echo "$TAG $s/$n $(tr '\n' ' ' < $RUNLIST)" >> $RES
done
for p in $(pgrep -f "scripts/serve_policy.py"); do kill $p; done
rm -rf $TB/checkpoints/openvtla_*_dagger*/r*/4999
echo "[eval20] ALL DONE $(date)"
