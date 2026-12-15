#!/bin/bash
# N0-VTLA serving env on the 3090 (docs/sota_n0vtla.md, install steps 1-3). Run manually:
#   bash /workspace/openpi_data/logs/install_n0vtla_env.sh > /workspace/openpi_data/logs/install_n0vtla_env.log 2>&1
set -e
source /root/miniconda3/etc/profile.d/conda.sh
N0=/workspace/tactile_base/third_party/N0-VTLA
conda env list | grep -q "^vtla " || conda create -y -n vtla python=3.11
conda activate vtla
cd $N0
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
cp -r n0vtla/models_pytorch/transformers_replace/* "$CONDA_PREFIX/lib/python3.11/site-packages/transformers/"
export N0VTLA_DATA_HOME="$N0/models" HF_HOME="$N0/models/huggingface"
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/dinov2-base')"
python -c "import torch, n0vtla; print('OK torch', torch.__version__, torch.cuda.is_available())"
echo INSTALL DONE
