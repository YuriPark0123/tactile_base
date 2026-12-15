#!/bin/bash
# every 30 min: analysis report + sense-weight clips for every no-dropout MoE model (low CPU priority, does not touch the GPU)
cd /workspace/tactile_base
export HF_HUB_DISABLE_PROGRESS_BARS=1
while true; do
  nice -n 19 /root/miniconda3/envs/OpenViTac/bin/python scripts/analysis/auto_report.py /workspace/openpi_data/logs /workspace/openpi_data/analysis/auto > /workspace/openpi_data/logs/auto_report.log 2>&1
  sleep 1800
done
