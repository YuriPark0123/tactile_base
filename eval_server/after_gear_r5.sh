#!/bin/bash
# After the gear r5 collection: convert r1+r2 (+ r5) into one dataset with the stationary-frame cut, add the 4-class
# contact-state labels, upload dataset + raw rollouts to HF, then start the evaluation queue (eval_new_models.sh).
source /workspace/openpi_data/env.sh
L=/workspace/openpi_data/logs
D=/tmp/claude-0/-workspace/970d500f-7ff7-4032-8697-d18be55602d2/scratchpad/evdiag
RAW5=/workspace/openpi_data/raw/gear_assembly_dagger_r5
while pgrep -f "bash collect_gear_r5[.]sh" >/dev/null; do sleep 60; done
echo "[r5] collection finished $(date)"
mkdir -p $RAW5
for f in /workspace/OpenViTac/eval_result/openpi_dagger/gear_assembly/deploy_gear_assembly_r5/*/dagger/*.hdf5 \
         /workspace/OpenViTac/eval_result/openpi_dagger/gear_assembly/deploy_gear_assembly_r5_smoke/2026-11-30_15:15:49/dagger/20190_success.hdf5; do
  [ -f "$f" ] && cp -l "$f" $RAW5/
done
echo "[r5] r5 rollouts: $(ls $RAW5 | wc -l)"
cd /workspace/tactile_base
uv run examples/openvitac/convert_dagger.py --src $D/raw/gear_assembly_dagger_r1 $D/raw/gear_assembly_dagger_r2 $RAW5 \
  --repo-id openvitac/gear_assembly_dagger_r5_gelsight --event-name blocked --still-keep 3 --still-joint-eps 5e-5 \
  --goal-from-episode-success --overwrite \
  > $L/convert_dagger_gear_r5.log 2>&1
echo "[r5] convert exit $? $(date)"; grep -a "rollouts ->" $L/convert_dagger_gear_r5.log
OUT=$HF_LEROBOT_HOME/openvitac/gear_assembly_dagger_r5_gelsight
JAX_PLATFORMS=cpu .venv/bin/python scripts/label_probe.py --task gear_assembly --dataset $OUT \
  --raw $D/raw/gear_assembly_dagger_r1 $D/raw/gear_assembly_dagger_r2 $RAW5 --save v2 2>&1 | grep -v "WARN\|absl" | tail -8
.venv/bin/python -c "
import numpy as np
y=np.load('$OUT/tactile/event_v2_contact.npy'); k=y>=0
fr=np.array([(y[k]==c).mean() for c in range(4)]); w=1/np.sqrt(fr); print('[r5] class freq', fr.round(3), 'weights', (w/w.mean()).round(2))"
HF_XET_CHUNK_CACHE_SIZE_BYTES=0 .venv/bin/python - <<PYEOF
from huggingface_hub import HfApi
api = HfApi(); rid = "yrpark/openvitac-openvtla-data"
api.upload_folder(repo_id=rid, repo_type="dataset", folder_path="$OUT", path_in_repo="lerobot/openvitac/gear_assembly_dagger_r5_gelsight",
                  commit_message="gear_assembly DAgger r5 (contact-state contrast) + r1/r2, stationary frames cut, v2 contact labels")
api.upload_folder(repo_id=rid, repo_type="dataset", folder_path="$RAW5", path_in_repo="raw/gear_assembly_dagger_r5",
                  commit_message="gear_assembly DAgger r5 raw rollouts")
print("[r5] uploaded")
PYEOF
echo "[r5] DONE $(date)"
cd $L && nohup bash eval_new_models.sh > eval_new_models.log 2>&1 &
