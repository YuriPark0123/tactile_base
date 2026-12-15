#!/bin/bash
# After the stationary-cut gear conversion: move it to its own dataset id and upload to the new HF path.
source /workspace/openpi_data/env.sh
LOG=/workspace/openpi_data/logs/convert_dagger_gear_r3still.log
until grep -aq "wrote [0-9]* frames\|Traceback" $LOG; do sleep 15; done
grep -aq Traceback $LOG && { echo "[still] convert FAILED"; exit 1; }
B=/workspace/openpi_data/lerobot/openvitac
rm -rf $B/gear_assembly_dagger_still_gelsight
mv $B/gear_assembly_dagger_gelsight $B/gear_assembly_dagger_still_gelsight
echo "[still] converted: $(grep -a 'rollouts ->\|wrote [0-9]* frames' $LOG | tr '\n' ' ')"
cd /workspace/tactile_base
.venv/bin/python - <<'EOF'
from huggingface_hub import HfApi
api = HfApi(); rid = "yrpark/openvitac-openvtla-data"
info = api.dataset_info(rid); print("[still] repo private:", info.private, flush=True)
c = api.upload_folder(repo_id=rid, repo_type="dataset",
    folder_path="/workspace/openpi_data/lerobot/openvitac/gear_assembly_dagger_still_gelsight",
    path_in_repo="lerobot/openvitac/gear_assembly_dagger_still_gelsight",
    commit_message="gear_assembly DAgger r1+r2 with recovery settle-delay (stationary) frames cut (--still-keep 3)")
print("[still] UPLOADED", c.oid, flush=True)
EOF
echo "[still] done $(date)"
