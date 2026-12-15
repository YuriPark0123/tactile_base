#!/bin/bash
# Extend the 20-episode DAgger evals to 100 episodes: run seeds 10020-10099 (80 more) for the best plain-DAgger model per task (so
# far only has seeds 10000-10019, then report the combined 100-episode count (old 20 + new 80, unique seeds).
# Waits for eval20_gear_r3.sh (gear r3 20-ep + vision grasp_chip 100-ep) to finish first. Same server / task configs /
# slow-solver relaunch logic as eval20_dagger_models.sh. Order: most promising / newest first, the clearly regressed gear
# r1/r2 last.
L=/workspace/openpi_data/logs
TB=/workspace/tactile_base
PY=/root/miniconda3/envs/OpenViTac/bin/python
FIRST=10020; LAST=10099
RES=$L/eval100_dagger_results.txt
while pgrep -f "eval20_gear_r3[.]sh" >/dev/null; do sleep 60; done
cd /workspace/OpenViTac

# Only the best plain-DAgger model per task (by 20-ep result). gear: r3 dagger_still if its 20-ep result beats r1 (8/20).
g=$(awk '$1=="gear_assembly_dagger_still_r3"{split($2,a,"/"); print a[1]}' $L/eval20_gear_r3_results.txt)
if [ "${g:-0}" -gt 8 ]; then GEAR=gear_assembly:dagger_still:r3; else GEAR=gear_assembly:dagger:r1; fi
echo "[ext] gear r3 dagger_still 20-ep = ${g:-?}/20 -> $GEAR"
MODELS="insert_USB:dagger:r1 empty_can_selection:dagger:r2 grasp_chip:dagger:r2 $GEAR"

task_cfg() { case $1 in empty_can_selection) echo task_config/gelsight_slowreset.yml ;; *) echo task_config/gelsight.yml ;; esac; }

serve() {  # $1 repo, $2 cfgname, $3 ckdir, $4 tag
  for p in $(pgrep -f "scripts/serve_policy.py"); do kill $p; done
  rm -rf $TB/checkpoints/openvtla_*_dagger*/r*/4999 $TB/checkpoints/pi05_vision_*/baseline/19999 2>/dev/null
  sleep 20; rm -f $L/serve_$4_ext.log
  (cd $TB && HF_XET_CHUNK_CACHE_SIZE_BYTES=0 .venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', local_dir='$3', allow_patterns=['4999/*'])") > $L/dl_$4.log 2>&1 || return 1
  (cd $TB && XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 nohup uv run scripts/serve_policy.py --port 8000 \
     policy:checkpoint --policy.config $2 --policy.dir $3/4999 > $L/serve_$4_ext.log 2>&1 &)
  w=0; until grep -q "server listening" $L/serve_$4_ext.log 2>/dev/null; do sleep 10; w=$((w+10)); [ $w -gt 900 ] && break; done
  grep -q "server listening" $L/serve_$4_ext.log
}

for m in $MODELS; do
  IFS=: read T V R <<< "$m"
  CFGNAME=openvtla_${T}_${V}; CK=$TB/checkpoints/$CFGNAME/$R; TAG=${T}_${V}_${R}
  echo "[ext] === $TAG $(date)"
  serve yrpark/openvtla-$T-$V-$R $CFGNAME $CK $TAG || { echo "[ext] $TAG server/download FAILED"; echo "$TAG failed_to_serve" >> $RES; continue; }
  echo "[ext] $TAG server ready $(date)"
  if [ $T = grasp_chip ]; then
    OUT=eval_result/openpi/grasp_chip/${TAG}_ext
    OPENVITAC_LIVESTREAM=0 OMNI_KIT_ACCEPT_EULA=yes $PY scripts/run_force_seeds.py --out $OUT --seeds $FIRST-$LAST -- grasp_chip task_config/grasp_chip.yml \
      policy/openpi/abs_joint/deploy_openvtla_grasp_chip.yml --eval_step_timeout_seconds 0 --headless >> $L/eval100ext_$TAG.log 2>&1
    r=$(python3 -c "
import json
v={}
for o in ['eval_result/openpi/grasp_chip/$TAG','$OUT']:
    for k,x in json.load(open(o+'/summary.json'))['seeds'].items(): v[k]=x['result']
r=list(v.values()); print('%d/%d'%(r.count('success'),r.count('success')+r.count('fail')))")
    echo "[ext] $TAG RESULT(100) $r $(date)"; echo "$TAG $r $OUT" >> $RES; continue
  fi
  DEPLOY=policy/openpi/abs_joint/deploy_openvtla_$TAG.yml
  [ -f $DEPLOY ] || sed "s#debug/openpi_obs_openvtla_$T#debug/openpi_obs_openvtla_$TAG#" policy/openpi/abs_joint/deploy_openvtla_$T.yml > $DEPLOY
  ROOT=eval_result/openpi/$T/deploy_openvtla_$TAG
  RUNLIST=$L/eval100ext_${TAG}_dirs.txt; : > $RUNLIST
  unset tries; declare -A tries
  while true; do
    ds=$(cat $RUNLIST | while read d; do grep -a -o "Seed [0-9]* \(success\|failed\)" $d/log.log 2>/dev/null; done | awk '{print $2}' | sort -u)
    next=""; for s in $(seq $FIRST $LAST); do echo "$ds" | grep -qx $s || { [ "${tries[$s]:-0}" -lt 3 ] && { next=$s; break; }; }; done
    [ -z "$next" ] && break
    tries[$next]=$(( ${tries[$next]:-0} + 1 ))
    before=$(ls -d $ROOT/*/ 2>/dev/null | sort)
    echo "[ext] $TAG launch from $next (try ${tries[$next]}) $(date)"
    OPENVITAC_LIVESTREAM=0 OMNI_KIT_ACCEPT_EULA=yes nohup $PY scripts/eval_policy.py $T $(task_cfg $T) $DEPLOY \
      --start_seed $next --max_seed $LAST --total_num $((LAST - next + 1)) \
      --eval_step_timeout_seconds 0 --headless > $L/eval100ext_${TAG}_$next.log 2>&1 &
    pid=$!
    d=""; while [ -z "$d" ] && kill -0 $pid 2>/dev/null; do sleep 15; d=$(comm -13 <(echo "$before") <(ls -d $ROOT/*/ 2>/dev/null | sort) | head -1); done
    [ -n "$d" ] && echo $d >> $RUNLIST
    while kill -0 $pid 2>/dev/null; do
      if [ -n "$d" ] && grep -aq "occurred exception" $d/log.log 2>/dev/null; then
        echo "[ext] $TAG exception: $(grep -a 'occurred exception' $d/log.log | head -1) -> relaunch"
        kill -9 $pid; sleep 30; break
      fi
      sleep 30
    done
  done
  all=$(cat $L/eval20_${TAG}_dirs.txt $RUNLIST | while read d; do grep -a -o "Seed [0-9]* \(success\|failed\)" $d/log.log; done | sort -u)
  n=$(echo "$all" | grep -c .); s=$(echo "$all" | grep -c success)
  echo "[ext] $TAG RESULT(100) $s/$n $(date)"
  echo "$TAG $s/$n $(cat $L/eval20_${TAG}_dirs.txt $RUNLIST | tr '\n' ' ')" >> $RES
done
for p in $(pgrep -f "scripts/serve_policy.py"); do kill $p; done
rm -rf $TB/checkpoints/openvtla_*_dagger*/r*/4999
echo "[ext] ALL DONE $(date)"
