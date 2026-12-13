#!/usr/bin/env bash
# Train the per-sense MoE models (docs/moe.md) one after another. Run from the repo root on the B200.
#   bash scripts/train_moe.sh                 # stage 1: per-sense MoE (_sense) and its _nodrop control, 4 tasks
#   STAGE=2 bash scripts/train_moe.sh         # stage 2: vision-only per-sense MoE (no dropout), 4 tasks
#   STAGE=dense bash scripts/train_moe.sh     # dense routing (all 3 experts, top_k=3), no dropout, 4 tasks
#   STAGE=touchmoe bash scripts/train_moe.sh  # vision-only backbone, touch ONLY through the MoE (dense), 4 tasks
#   CONFIGS="openvtla_insert_USB_dagger_sense" SEED=43 bash scripts/train_moe.sh
#   DRY=1 ...                                 # only print what would run
# Env: HF_LEROBOT_HOME, OPENPI_DATA_HOME (required); UPLOAD=1 pushes each finished model to HF (yrpark/...);
#      MEM (XLA memory fraction, default 0.45), SEED (42), EXTRA (extra train.py flags).
# Finished runs are skipped, an interrupted run resumes, a failed run does not stop the next one.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${HF_LEROBOT_HOME:?}" "${OPENPI_DATA_HOME:?}"
STAGE="${STAGE:-1}"; SEED="${SEED:-42}"; MEM="${MEM:-0.45}"; DRY="${DRY:-0}"; LAST=4999
RUN=r1; [[ $SEED == 42 ]] || RUN="r1_s$SEED"

if [[ -z "${CONFIGS:-}" ]]; then
  CONFIGS=""
  for T in insert_USB gear_assembly empty_can_selection grasp_chip; do
    S=""; [[ $T == gear_assembly ]] && S=_sel
    # only the no-dropout variant from 2026-12-13 (_sense, dropout 0.3, stays available via CONFIGS=...)
    if [[ $STAGE == 1 ]]; then CONFIGS+=" openvtla_${T}_dagger${S}_sense_nodrop"
    elif [[ $STAGE == dense ]]; then CONFIGS+=" openvtla_${T}_dagger${S}_sense_nodrop_dense"
    elif [[ $STAGE == touchmoe ]]; then CONFIGS+=" pi05_vision_${T}_dagger${S}_touchmoe"
    else CONFIGS+=" pi05_vision_${T}_dagger${S}_sense_nodrop"; fi
  done
fi

failed=""
for CFG in $CONFIGS; do
  case $CFG in openvtla_*) KIND=openvtla; HFK=openvtla ;; pi05_vision_*) KIND=pi05_vision; HFK=pi05-vision ;;
    *) echo "unknown config $CFG"; failed+=" $CFG"; continue ;; esac
  REST=${CFG#"${KIND}"_}; TASK=${REST%%_dagger*}; SUFFIX=dagger${REST#*_dagger}
  DATA=${TASK}_dagger_gelsight; [[ $SUFFIX == dagger_sel* ]] && DATA=${TASK}_dagger_sel_gelsight
  BASE=checkpoints/${KIND}_${TASK}/baseline; OUT=checkpoints/$CFG/$RUN; REPO=yrpark/${HFK}-${TASK}-${SUFFIX}-${RUN}
  echo "=== $CFG -> $OUT ($REPO)"
  [[ $DRY == 1 ]] && continue
  if [[ ! -d $OUT/$LAST/params ]]; then
    for D in "${TASK}_gelsight" "$DATA"; do
      [[ -f $HF_LEROBOT_HOME/openvitac/$D/meta/info.json && -d $HF_LEROBOT_HOME/openvitac/$D/tactile ]] && continue
      uv run huggingface-cli download yrpark/openvitac-openvtla-data --repo-type dataset \
        --include "lerobot/openvitac/$D/*" --local-dir "$HF_LEROBOT_HOME/.ovt" \
        && mkdir -p "$HF_LEROBOT_HOME/openvitac" \
        && rsync -a --remove-source-files "$HF_LEROBOT_HOME/.ovt/lerobot/openvitac/" "$HF_LEROBOT_HOME/openvitac/"
    done
    # always verified against HF, so a partially downloaded checkpoint is completed
    uv run huggingface-cli download "yrpark/${HFK}-${TASK}" --include "19999/params/*" "19999/assets/*" \
      "19999/_CHECKPOINT_METADATA" --local-dir "$BASE" >/dev/null || { failed+=" $CFG(base)"; continue; }
    MODE=--overwrite; ls -d "$OUT"/[0-9]*/params >/dev/null 2>&1 && MODE=--resume
    # shellcheck disable=SC2086
    XLA_PYTHON_CLIENT_MEM_FRACTION=$MEM uv run scripts/train.py "$CFG" --exp-name="$RUN" --seed "$SEED" \
      --grad-accum-steps 1 --num-workers 8 --no-wandb-enabled $MODE ${EXTRA:-} 2>&1 | tee -a "train_${CFG}_${RUN}.log"
  fi
  [[ -d $OUT/$LAST/params ]] || { echo "!!! $CFG did not finish"; failed+=" $CFG"; continue; }
  if [[ ${UPLOAD:-0} == 1 ]]; then
    uv run huggingface-cli upload "$REPO" "$OUT/$LAST" "$LAST" --exclude "train_state/*" || failed+=" $CFG(upload)"
  fi
done
[[ -z $failed ]] && echo "all done" || { echo "FAILED:$failed"; exit 1; }
