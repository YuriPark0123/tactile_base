#!/bin/bash
# Render the four DAgger training datasets as per-episode MP4s and upload them to the public HF dataset
# yrpark/openvitac-dagger-videos (<task>/ep*_seed*_*.mp4 + <task>/index.md). One task at a time (download -> render ->
# upload -> delete the local parquet copy) to keep the disk free.
D=/tmp/claude-0/-workspace/970d500f-7ff7-4032-8697-d18be55602d2/scratchpad/evdiag
cd /workspace/tactile_base
PY=.venv/bin/python
$PY - <<'PYEOF'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("yrpark/openvitac-dagger-videos", repo_type="dataset", private=False, exist_ok=True)
PYEOF
for T in gear_assembly_dagger_still_gelsight insert_USB_dagger_gelsight empty_can_selection_dagger_gelsight grasp_chip_dagger_gelsight; do
  echo "[vid] === $T $(date)"
  HF_XET_CHUNK_CACHE_SIZE_BYTES=0 $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('yrpark/openvitac-openvtla-data',repo_type='dataset',local_dir='$D',allow_patterns=['lerobot/openvitac/$T/data/*','lerobot/openvitac/$T/meta/*','lerobot/openvitac/$T/tactile/event_*','lerobot/openvitac/$T/tactile/frame_info.npz','lerobot/openvitac/$T/tactile/anytouch2_meta.json'])" > /dev/null 2>&1
  OUT=$D/videos/${T%_gelsight}
  rm -rf $OUT
  $PY scripts/render_dagger_videos.py --dataset $D/lerobot/openvitac/$T --out $OUT > $D/render_$T.log 2>&1 || { echo "[vid] $T render FAILED"; tail -3 $D/render_$T.log; continue; }
  echo "[vid] $T rendered $(ls $OUT/*.mp4 | wc -l) videos, $(du -sh $OUT | cut -f1)"
  $PY -c "
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id='yrpark/openvitac-dagger-videos', repo_type='dataset', folder_path='$OUT', path_in_repo='${T%_gelsight}',
    commit_message='DAgger training data videos: ${T%_gelsight}')
print('uploaded')" 2>&1 | tail -1
  rm -rf $D/lerobot/openvitac/$T/data $OUT
done
echo "[vid] ALL DONE $(date)"
