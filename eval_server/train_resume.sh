#!/bin/bash
source /workspace/openpi_data/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONUNBUFFERED=1
cd /workspace/tactile_base
uv run scripts/train.py openvtla_insert_USB_margin \
    --exp-name=baseline --resume --no-wandb-enabled
echo "EXIT CODE: $?"
