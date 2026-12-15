#!/bin/bash
# Camera-vs-touch redundancy probe (scripts/view_redundancy_probe.py) for each task's plain DAgger model, CPU 0-23.
source /workspace/openpi_data/env.sh
export HF_HUB_DISABLE_PROGRESS_BARS=1 JAX_PLATFORMS=cpu
TB=/workspace/tactile_base; OUT=/workspace/openpi_data/viewprobe; CK=/workspace/openpi_data/viewprobe_ckpt
mkdir -p $OUT; cd $TB
while IFS='|' read T REPO CFG DCFG LAB; do
  [ -f $OUT/$T.json ] && continue
  if [ $T = USB ]; then until [ -f $HF_LEROBOT_HOME/openvitac/insert_USB_dagger_gelsight/tactile/event_v2_phase.npy ] && [ -d $HF_LEROBOT_HOME/openvitac/insert_USB_dagger_gelsight/data ]; do sleep 60; done; fi
  echo "=== $T $(date)"
  rm -rf $CK/$T; uv run huggingface-cli download $REPO --include "4999/params/*" "4999/assets/*" "4999/_CHECKPOINT_METADATA" --local-dir $CK/$T >/dev/null 2>&1
  taskset -c 0-23 uv run scripts/view_redundancy_probe.py --config $CFG --data-config $DCFG --label $LAB \
    --ckpt $CK/$T/4999 --per-class 300 --out $OUT/$T.json 2>&1 | grep -E "^all_classes|^in_contact|Error|Traceback"
  rm -rf $CK/$T
done <<'L'
can|yrpark/openvtla-empty_can_selection-dagger-r2|openvtla_empty_can_selection_dagger|openvtla_empty_can_selection_dagger_state_v2|v2_state
gear|yrpark/openvtla-gear_assembly-dagger_sel-r1|openvtla_gear_assembly_dagger_sel|openvtla_gear_assembly_dagger_sel|v2_contact
chip|yrpark/openvtla-grasp_chip-dagger-r2|openvtla_grasp_chip_dagger|openvtla_grasp_chip_dagger|v2_phase5
USB|yrpark/openvtla-insert_USB-dagger-r1|openvtla_insert_USB_dagger|openvtla_insert_USB_dagger|v2_phase
L
echo "ALL DONE $(date)"
