#!/bin/bash
# every 30 min: pick insightful +5k episodes, make clips/captures, upload to HF insightful_5k/ (low priority, no GPU).
# Stops after the run that follows "all four +5k models >= 50 episodes".
cd /workspace/tactile_base
export HF_HUB_DISABLE_PROGRESS_BARS=1
while true; do
  done_all=$(awk '/@4999/ {split($2,a,"/"); if (a[2]>=50) n++} END{print (n>=4)?1:0}' /workspace/openpi_data/logs/sense_status.txt)
  nice -n 19 /root/miniconda3/envs/OpenViTac/bin/python scripts/analysis/insightful.py /workspace/openpi_data/logs /workspace/openpi_data/analysis/insightful >> /workspace/openpi_data/logs/insightful.log 2>&1
  [ "$done_all" = 1 ] && { echo "ALL_DONE $(date)" >> /workspace/openpi_data/logs/insightful.log; exit 0; }
  sleep 1800
done
