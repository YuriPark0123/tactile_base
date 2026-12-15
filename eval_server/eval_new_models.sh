#!/bin/bash
# Evaluation queue for the B200 models (vision-only DAgger, *_dagger_event_v2*, *_dagger_state_v2): every 5 min list
# yrpark's HF models, evaluate the new ones in upload order, from seed 10000 (same seeds as all earlier 100-ep runs).
# Order: task priority (empty_can, grasp_chip, insert_USB, gear), then upload time.
# Episodes per model, sized to keep up with one upload per ~3 h: empty_can 100, insert_USB 100, gear 50, grasp_chip 30.
# Results: eval_new_results.txt (tag, successes/episodes, run dirs; empty_can also the right-can rate).
cd /workspace/OpenViTac
PY=/root/miniconda3/envs/OpenViTac/bin/python
L=/workspace/openpi_data/logs; TB=/workspace/tactile_base
RES=$L/eval_new_results.txt; DONE=$L/eval_new_done.txt; touch $RES $DONE
task_cfg() { case $1 in empty_can_selection) echo task_config/gelsight_slowreset.yml ;; *) echo task_config/gelsight.yml ;; esac; }
n_eps() { case $1 in empty_can_selection|insert_USB) echo 100 ;; gear_assembly) echo 50 ;; grasp_chip) echo 30 ;; esac; }

next_model() {  # prints "repo config task kind r step" for the oldest not-yet-evaluated matching model
  (cd $TB && .venv/bin/python - "$DONE" <<'PYEOF'
import sys
from huggingface_hub import HfApi
from openpi.training import config as c
names = {x.name for x in c._CONFIGS}
done = set(open(sys.argv[1]).read().split())
api = HfApi()
PRIO = {"empty_can_selection": 0, "grasp_chip": 1, "insert_USB": 2, "gear_assembly": 3}
def _task(mid):
    n = mid.split("/")[1]
    return next((t for t in PRIO if f"-{t}-" in n), "zz")
for m in sorted(api.list_models(author="yrpark", full=True), key=lambda m: (PRIO.get(_task(m.id), 9), m.created_at)):
    rid = m.id
    if rid in done:
        continue
    n = rid.split("/")[1]
    if not ("state_v2" in n or "event_v2" in n or ("vision" in n and "dagger" in n)):
        continue
    p = n.split("-")
    if p[0] == "openvtla" and len(p) == 4:
        task, cfg, r = p[1], f"openvtla_{p[1]}_{p[2]}", p[3]
        kind = "tactile"
    elif p[0] == "pi05" and p[1] == "vision" and len(p) >= 4:
        task, r = p[2], p[-1]
        cfg, kind = f"pi05_vision_{task}_dagger", "vision"
    else:
        print(f"SKIP {rid} unknown-name", file=sys.stderr); continue
    if cfg not in names:
        print(f"SKIP {rid} no-config {cfg}", file=sys.stderr); continue
    files = api.list_repo_files(rid)
    steps = sorted({f.split("/")[0] for f in files if f.split("/")[0].isdigit() and "/params/" in f}, key=int)
    if not steps:
        continue  # upload not finished
    print(rid, cfg, task, kind, r, steps[-1]); break
PYEOF
  ) 2>>$L/eval_new_skips.log
}

while true; do
  read RID CFG T KIND R STEP <<< "$(next_model)"
  if [ -z "$RID" ]; then sleep 300; continue; fi
  TAG=${RID#yrpark/}; CK=$TB/checkpoints/$CFG/$R
  echo "[new] === $TAG ($CFG, step $STEP) $(date)"
  for p in $(pgrep -f "scripts/serve_policy.py"); do kill $p; done
  rm -rf $TB/checkpoints/openvtla_*_dagger*/r*/[0-9]* $TB/checkpoints/pi05_vision_*_dagger/r*/[0-9]*; sleep 20
  (cd $TB && HF_XET_CHUNK_CACHE_SIZE_BYTES=0 .venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('$RID', local_dir='$CK', allow_patterns=['$STEP/params/*','$STEP/assets/*','$STEP/_CHECKPOINT_METADATA'])") > $L/dl_$TAG.log 2>&1 \
    || { echo "[new] $TAG download FAILED"; echo $RID >> $DONE; echo "$TAG download_failed" >> $RES; continue; }
  rm -f $L/serve_$TAG.log
  (cd $TB && XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 nohup uv run scripts/serve_policy.py --port 8000 \
     policy:checkpoint --policy.config $CFG --policy.dir $CK/$STEP > $L/serve_$TAG.log 2>&1 &)
  w=0; until grep -q "server listening" $L/serve_$TAG.log 2>/dev/null; do sleep 10; w=$((w+10)); [ $w -gt 900 ] && break; done
  grep -q "server listening" $L/serve_$TAG.log || { echo "[new] $TAG server FAILED"; tail -3 $L/serve_$TAG.log; echo $RID >> $DONE; echo "$TAG server_failed" >> $RES; continue; }
  echo "[new] $TAG server ready $(date)"
  if [ $KIND = vision ]; then SRC=policy/openpi/abs_joint/deploy_pi05_vision_$T.yml; DBG=openpi_obs_pi05_vision_$T; else SRC=policy/openpi/abs_joint/deploy_openvtla_$T.yml; DBG=openpi_obs_openvtla_$T; fi
  DEPLOY=policy/openpi/abs_joint/deploy_$TAG.yml
  sed "s#debug/$DBG#debug/openpi_obs_$TAG#" $SRC > $DEPLOY
  N=$(n_eps $T); FIRST=10000; LAST=$((FIRST + N - 1))
  if [ $T = grasp_chip ]; then
    OUT=eval_result/openpi/grasp_chip/$TAG
    OPENVITAC_LIVESTREAM=0 OMNI_KIT_ACCEPT_EULA=yes $PY scripts/run_force_seeds.py --out $OUT --seeds $FIRST-$LAST -- grasp_chip task_config/grasp_chip.yml \
      $DEPLOY --eval_step_timeout_seconds 0 --headless >> $L/evalnew_$TAG.log 2>&1
    r=$(python3 -c "
import json;s=json.load(open('$OUT/summary.json'))['seeds'];v=[x['result'] for x in s.values()]
print('%d/%d'%(v.count('success'),v.count('success')+v.count('fail')))")
    echo "[new] $TAG RESULT $r $(date)"; echo "$TAG $r $OUT" >> $RES; echo $RID >> $DONE; continue
  fi
  ROOT=eval_result/openpi/$T/deploy_$TAG
  RUNLIST=$L/evalnew_${TAG}_dirs.txt; : > $RUNLIST
  unset tries; declare -A tries
  while true; do
    ds=$(cat $RUNLIST | while read d; do grep -a -o "Seed [0-9]* \(success\|failed\)" $d/log.log 2>/dev/null; done | awk '{print $2}' | sort -u)
    next=""; for s in $(seq $FIRST $LAST); do echo "$ds" | grep -qx $s || { [ "${tries[$s]:-0}" -lt 3 ] && { next=$s; break; }; }; done
    [ -z "$next" ] && break
    tries[$next]=$(( ${tries[$next]:-0} + 1 ))
    before=$(ls -d $ROOT/*/ 2>/dev/null | sort)
    OPENVITAC_LIVESTREAM=0 OMNI_KIT_ACCEPT_EULA=yes nohup $PY scripts/eval_policy.py $T $(task_cfg $T) $DEPLOY \
      --start_seed $next --max_seed $LAST --total_num $((LAST - next + 1)) \
      --eval_step_timeout_seconds 0 --headless > $L/evalnew_${TAG}_$next.log 2>&1 &
    pid=$!
    d=""; while [ -z "$d" ] && kill -0 $pid 2>/dev/null; do sleep 15; d=$(comm -13 <(echo "$before") <(ls -d $ROOT/*/ 2>/dev/null | sort) | head -1); done
    [ -n "$d" ] && echo $d >> $RUNLIST
    while kill -0 $pid 2>/dev/null; do
      if [ -n "$d" ] && grep -aq "occurred exception" $d/log.log 2>/dev/null; then
        echo "[new] $TAG exception at $(grep -a 'occurred exception' $d/log.log | head -1 | grep -o 'Seed [0-9]*') -> relaunch"; kill -9 $pid; sleep 30; break
      fi
      sleep 30
    done
  done
  all=$(cat $RUNLIST | while read d; do grep -a -o "Seed [0-9]* \(success\|failed\)" $d/log.log; done | sort -u)
  n=$(echo "$all" | grep -c .); s=$(echo "$all" | grep -c success)
  extra=""; [ $T = empty_can_selection ] && extra=$($PY $L/can_selection.py $(cat $RUNLIST))
  echo "[new] $TAG RESULT $s/$n $extra $(date)"
  echo "$TAG $s/$n $extra $(tr '\n' ' ' < $RUNLIST)" >> $RES; echo $RID >> $DONE
done
