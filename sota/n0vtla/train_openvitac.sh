#!/usr/bin/env bash
# N0-VTLA (SOTA visuo-tactile VLA, arXiv 2607.23782) on OpenViTac, same protocol as OpenVTLA:
#   stage demo   : n0-vtla-base -> 20k steps on the 100 demos            (cf. openvtla_<task> baseline)
#   stage dagger : demo ckpt     -> 5k steps on demo + DAgger, 1:1       (cf. openvtla_<task>_dagger)
# Run from the tactile_base repo root on the training machine (B200). See docs/sota_n0vtla.md for the setup.
#
#   TASK=grasp_chip STAGE=demo   bash sota/n0vtla/train_openvitac.sh
#   TASK=grasp_chip STAGE=dagger bash sota/n0vtla/train_openvitac.sh
#
# Env: N0VTLA_ENV (conda env name, default vtla), DATA_ROOT (converted datasets), HF_LEROBOT_HOME (OpenViTac
# LeRobot datasets), BASE_CKPT (n0-vtla-base dir with model.safetensors), NPROC_PER_NODE (default 1),
# UPLOAD=1 to push the final checkpoint to HF (yrpark/n0vtla-<task>[-dagger-r1]).
set -euo pipefail

TB="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
N0="$TB/third_party/N0-VTLA"
: "${TASK:?set TASK=empty_can_selection|insert_USB|gear_assembly|grasp_chip}"
STAGE="${STAGE:-demo}"
N0VTLA_ENV="${N0VTLA_ENV:-vtla}"
DATA_ROOT="${DATA_ROOT:-$TB/../n0vtla_data}"
BASE_CKPT="${BASE_CKPT:-$N0/checkpoints/n0-vtla-base}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
: "${HF_LEROBOT_HOME:?set HF_LEROBOT_HOME (OpenViTac LeRobot datasets, as for tactile_base training)}"

DEMO="$HF_LEROBOT_HOME/openvitac/${TASK}_gelsight"
if [[ "$TASK" == gear_assembly ]]; then DAGGER="$HF_LEROBOT_HOME/openvitac/gear_assembly_dagger_sel_gelsight"
else DAGGER="$HF_LEROBOT_HOME/openvitac/${TASK}_dagger_gelsight"; fi
DEMO_ASSET="openvitac_${TASK}"                       # norm stats of the demo data (also used by the dagger stage)
CONFIG=sim_single_arm_tactile
CKPT_ROOT="$N0/checkpoints/$CONFIG"

run_n0() { (cd "$N0" && conda run --no-capture-output -n "$N0VTLA_ENV" env PYTHONPATH="$N0" "$@"); }

if [[ "$STAGE" == demo ]]; then
  DS="$DATA_ROOT/openvitac_${TASK}"
  [[ -f "$DS/meta/info.json" ]] || (cd "$TB" && uv run sota/n0vtla/convert_openvitac.py --task "$TASK" --demo "$DEMO" --out "$DS")
  export VTLA_DATASET_PATH="$DS" VTLA_ASSET_ID="$DEMO_ASSET" VTLA_PRETRAINED_CHECKPOINT="$BASE_CKPT"
  [[ -f "$N0/assets/$CONFIG/$DEMO_ASSET/norm_stats.json" ]] || run_n0 python scripts/compute_norm_stats.py --config-name "$CONFIG"
  EXP="openvitac_${TASK}_demo"; HF_NAME="n0vtla-${TASK}"
  EXTRA=()
elif [[ "$STAGE" == dagger ]]; then
  DS="$DATA_ROOT/openvitac_${TASK}_dagger"
  [[ -f "$DS/meta/info.json" ]] || (cd "$TB" && uv run sota/n0vtla/convert_openvitac.py --task "$TASK" --demo "$DEMO" --dagger "$DAGGER" --out "$DS")
  DEMO_CKPT="$CKPT_ROOT/openvitac_${TASK}_demo/$(ls "$CKPT_ROOT/openvitac_${TASK}_demo" | grep -E '^[0-9]+$' | sort -n | tail -1)"
  [[ -f "$DEMO_CKPT/model.safetensors" ]] || { echo "run STAGE=demo first (missing $DEMO_CKPT)"; exit 1; }
  export VTLA_DATASET_PATH="$DS" VTLA_ASSET_ID="$DEMO_ASSET" VTLA_PRETRAINED_CHECKPOINT="$DEMO_CKPT"
  EXP="openvitac_${TASK}_dagger"; HF_NAME="n0vtla-${TASK}-dagger-r1"
  EXTRA=(--num-train-steps 5000 --save-interval 1000 --lr-schedule.warmup-steps 200 --lr-schedule.peak-lr 2.5e-5
         --lr-schedule.decay-steps 5000 --lr-schedule.decay-lr 2.5e-6)
else
  echo "STAGE must be demo or dagger"; exit 1
fi

export CONFIG_NAME="$CONFIG" EXP_NAME="$EXP" WANDB_MODE="${WANDB_MODE:-offline}"
(cd "$N0" && CHECK_ONLY=1 conda run --no-capture-output -n "$N0VTLA_ENV" bash train.sh)
(cd "$N0" && conda run --no-capture-output -n "$N0VTLA_ENV" bash train.sh --overwrite "${EXTRA[@]}")

FINAL="$CKPT_ROOT/$EXP/$(ls "$CKPT_ROOT/$EXP" | grep -E '^[0-9]+$' | sort -n | tail -1)"
echo "final checkpoint: $FINAL"
if [[ "${UPLOAD:-0}" == 1 ]]; then
  STEP="$(basename "$FINAL")"
  run_n0 huggingface-cli upload "yrpark/$HF_NAME" "$FINAL" "$STEP" --exclude "optimizer.pt" "metadata.pt"
fi
