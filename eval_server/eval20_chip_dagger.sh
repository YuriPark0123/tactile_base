#!/bin/bash
# After eval20_dagger_models.sh finishes: 20-episode evals (seeds 10000-10019) of the two grasp_chip DAgger r2 models,
# with the force-task runner (same command as the base 100-ep eval). Base on these seeds: 19/20.
L=/workspace/openpi_data/logs
TB=/workspace/tactile_base
RES=$L/eval20_dagger_results.txt
while pgrep -f "eval20_dagger_""models.sh" >/dev/null; do sleep 60; done
cd /workspace/OpenViTac
for V in dagger dagger_event; do
  TAG=grasp_chip_${V}_r2; CFGNAME=openvtla_grasp_chip_${V}; CK=$TB/checkpoints/$CFGNAME/r2
  echo "[chip20] === $TAG $(date)"
  for p in $(pgrep -f "scripts/serve_policy.py"); do kill $p; done
  rm -rf $TB/checkpoints/openvtla_*_dagger*/r*/4999; sleep 10
  (cd $TB && HF_XET_CHUNK_CACHE_SIZE_BYTES=0 .venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('yrpark/openvtla-grasp_chip-$V-r2', local_dir='$CK', allow_patterns=['4999/*'])") > $L/dl_$TAG.log 2>&1 \
    || { echo "$TAG download_failed" >> $RES; continue; }
  (cd $TB && XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 nohup uv run scripts/serve_policy.py --port 8000 \
     policy:checkpoint --policy.config $CFGNAME --policy.dir $CK/4999 > $L/serve_$TAG.log 2>&1 &)
  w=0; until grep -q "server listening" $L/serve_$TAG.log 2>/dev/null; do sleep 10; w=$((w+10)); [ $w -gt 900 ] && break; done
  grep -q "server listening" $L/serve_$TAG.log || { echo "$TAG server_failed" >> $RES; continue; }
  echo "[chip20] $TAG server ready $(date)"
  OUT=eval_result/openpi/grasp_chip/$TAG
  OPENVITAC_LIVESTREAM=0 OMNI_KIT_ACCEPT_EULA=yes /root/miniconda3/envs/OpenViTac/bin/python scripts/run_force_seeds.py --out $OUT --seeds 10000-10019 -- grasp_chip task_config/grasp_chip.yml \
    policy/openpi/abs_joint/deploy_openvtla_grasp_chip.yml --eval_step_timeout_seconds 0 --headless >> $L/eval20_$TAG.log 2>&1
  r=$(python3 -c "
import json;s=json.load(open('$OUT/summary.json'))['seeds'];v=[x['result'] for x in s.values()]
print('%d/%d'%(v.count('success'),v.count('success')+v.count('fail')))")
  echo "[chip20] $TAG RESULT $r $(date)"
  echo "$TAG $r $OUT" >> $RES
done
for p in $(pgrep -f "scripts/serve_policy.py"); do kill $p; done
rm -rf $TB/checkpoints/openvtla_*_dagger*/r*/4999
echo "[chip20] ALL DONE $(date)"
