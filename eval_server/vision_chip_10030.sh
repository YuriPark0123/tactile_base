#!/bin/bash
# After eval100_dagger_ext.sh: rerun grasp_chip seed 10030 for pi05_vision (all 8 tries hit the slow solver state),
# resuming into the same output dir so summary.json becomes 100 episodes.
L=/workspace/openpi_data/logs; TB=/workspace/tactile_base
while pgrep -f "eval100_dagger_ext[.]sh" >/dev/null; do sleep 60; done
cd /workspace/OpenViTac
CFGNAME=pi05_vision_grasp_chip; CK=$TB/checkpoints/$CFGNAME/baseline
for p in $(pgrep -f "scripts/serve_policy.py"); do kill $p; done; sleep 20
(cd $TB && HF_XET_CHUNK_CACHE_SIZE_BYTES=0 .venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('yrpark/pi05-vision-grasp_chip', local_dir='$CK', allow_patterns=['19999/*'])") > $L/dl_${CFGNAME}_10030.log 2>&1
rm -f $L/serve_${CFGNAME}_10030.log
(cd $TB && XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 nohup uv run scripts/serve_policy.py --port 8000 \
   policy:checkpoint --policy.config $CFGNAME --policy.dir $CK/19999 > $L/serve_${CFGNAME}_10030.log 2>&1 &)
until grep -q "server listening" $L/serve_${CFGNAME}_10030.log 2>/dev/null; do sleep 10; done
OUT=eval_result/openpi/grasp_chip/pi05_vision_grasp_chip_100
OPENVITAC_LIVESTREAM=0 OMNI_KIT_ACCEPT_EULA=yes /root/miniconda3/envs/OpenViTac/bin/python scripts/run_force_seeds.py --out $OUT --seeds 10030-10030 --max_tries 16 -- grasp_chip task_config/grasp_chip.yml \
  policy/openpi/abs_joint/deploy_pi05_vision_grasp_chip.yml --eval_step_timeout_seconds 0 --headless >> $L/eval100_vision_grasp_chip_10030.log 2>&1
python3 -c "
import json;s=json.load(open('$OUT/summary.json'))['seeds'];v=[x['result'] for x in s.values()]
print('[vision10030] seed 10030:', s['10030']['result'], ' total %d/%d'%(v.count('success'),v.count('success')+v.count('fail')))"
for p in $(pgrep -f "scripts/serve_policy.py"); do kill $p; done
echo "[vision10030] DONE $(date)"
