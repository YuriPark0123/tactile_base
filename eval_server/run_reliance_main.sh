#!/bin/bash
# Tactile-reliance diagnostic for the main comparison (DAgger vs DAgger + single-camera dropout, same data), on CPU
# cores 32-63 while the simulator evaluation keeps the GPU: download params+assets -> run -> delete.
source /workspace/openpi_data/env.sh
export HF_HUB_DISABLE_PROGRESS_BARS=1 JAX_PLATFORMS=cpu
TB=/workspace/tactile_base; OUT=/workspace/openpi_data/reliance; CK=/workspace/openpi_data/reliance_ckpt
cd $TB
if [ ! -d $HF_LEROBOT_HOME/openvitac/insert_USB_dagger_gelsight/data ]; then
  uv run huggingface-cli download yrpark/openvitac-openvtla-data --repo-type dataset \
    --include "lerobot/openvitac/insert_USB_dagger_gelsight/*" --local-dir /workspace/openpi_data/dl_usb >/dev/null
  mkdir -p $HF_LEROBOT_HOME/openvitac && rm -rf $HF_LEROBOT_HOME/openvitac/insert_USB_dagger_gelsight
  mv /workspace/openpi_data/dl_usb/lerobot/openvitac/insert_USB_dagger_gelsight $HF_LEROBOT_HOME/openvitac/ && rm -rf /workspace/openpi_data/dl_usb
fi
mkdir -p $HF_LEROBOT_HOME/openvitac/insert_USB_dagger_gelsight/tactile && cp -rn /workspace/openpi_data/hf_tac/lerobot/openvitac/insert_USB_dagger_gelsight/tactile/. $HF_LEROBOT_HOME/openvitac/insert_USB_dagger_gelsight/tactile/
# repo|step|model config|data config|label
while IFS='|' read REPO STEP CFG DCFG LAB; do
  TAG=$(basename $REPO)
  [ -f $OUT/$TAG.json ] && continue
  echo "=== $TAG $(date)"
  rm -rf $CK; uv run huggingface-cli download $REPO --include "$STEP/params/*" "$STEP/assets/*" "$STEP/_CHECKPOINT_METADATA" --local-dir $CK >/dev/null
  taskset -c 32-63 uv run scripts/tactile_reliance.py --config $CFG --data-config $DCFG --label $LAB \
    --ckpt $CK/$STEP --per-class 24 --batch 8 --out $OUT/$TAG.json 2>&1 | grep -v "Generating\|Downloading\|Warn" | tail -5
  rm -rf $CK
done <<'L'
yrpark/openvtla-gear_assembly-dagger_sel_vdrop_head-r1|4999|openvtla_gear_assembly_dagger_sel_vdrop_head|openvtla_gear_assembly_dagger_sel|v2_contact
yrpark/openvtla-gear_assembly-dagger_sel-r1|4999|openvtla_gear_assembly_dagger_sel|openvtla_gear_assembly_dagger_sel|v2_contact
yrpark/openvtla-insert_USB-dagger_vdrop_head-r1|4999|openvtla_insert_USB_dagger_vdrop_head|openvtla_insert_USB_dagger|v2_phase
yrpark/openvtla-insert_USB-dagger-r1|4999|openvtla_insert_USB_dagger|openvtla_insert_USB_dagger|v2_phase
yrpark/openvtla-empty_can_selection-dagger_vdrop_wrist-r1_s43|4999|openvtla_empty_can_selection_dagger_vdrop_wrist|openvtla_empty_can_selection_dagger_state_v2|v2_state
L
echo "ALL DONE $(date)"
