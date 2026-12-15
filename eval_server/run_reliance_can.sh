#!/bin/bash
# Tactile-reliance diagnostic (scripts/tactile_reliance.py) for the empty_can_selection models, one at a time on CPU
# cores 32-63 (the simulator evaluation keeps the GPU): download params+assets -> run -> delete.
source /workspace/openpi_data/env.sh
export HF_HUB_DISABLE_PROGRESS_BARS=1 JAX_PLATFORMS=cpu
TB=/workspace/tactile_base; OUT=/workspace/openpi_data/reliance; CK=/workspace/openpi_data/reliance_ckpt
cd $TB
[ -d $HF_LEROBOT_HOME/openvitac/empty_can_selection_dagger_gelsight/tactile ] || exit 1
# repo|step|config
while IFS='|' read REPO STEP CFG; do
  TAG=$(basename $REPO)
  [ -f $OUT/$TAG.json ] && continue
  echo "=== $TAG $(date)"
  rm -rf $CK; uv run huggingface-cli download $REPO --include "$STEP/params/*" "$STEP/assets/*" "$STEP/_CHECKPOINT_METADATA" --local-dir $CK >/dev/null
  taskset -c 32-63 uv run scripts/tactile_reliance.py --config $CFG --data-config openvtla_empty_can_selection_dagger_state_v2 \
    --ckpt $CK/$STEP --per-class 24 --batch 8 --out $OUT/$TAG.json 2>&1 | grep -v "Generating\|Downloading\|Warn"
  rm -rf $CK
done <<'L'
yrpark/openvtla-empty_can_selection-dagger-r2|4999|openvtla_empty_can_selection_dagger
yrpark/pi05-vision-empty_can_selection-dagger-r2|4999|pi05_vision_empty_can_selection_dagger
yrpark/openvtla-empty_can_selection|19999|openvtla_empty_can_selection
yrpark/openvtla-empty_can_selection-dagger_event-r2|4999|openvtla_empty_can_selection_dagger_event
yrpark/openvtla-empty_can_selection-dagger_state_v2-r2|4999|openvtla_empty_can_selection_dagger_state_v2
yrpark/openvtla-empty_can_selection-dagger_event_v2-r2|4999|openvtla_empty_can_selection_dagger_event_v2
yrpark/openvtla-empty_can_selection-dagger_vdrop-r1|4999|openvtla_empty_can_selection_dagger_vdrop
yrpark/openvtla-empty_can_selection-dagger_vdrop_wrist-r1|4999|openvtla_empty_can_selection_dagger_vdrop_wrist
L
echo "ALL DONE $(date)"
