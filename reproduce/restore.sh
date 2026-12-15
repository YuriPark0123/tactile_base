#!/bin/bash
# Restore the workspace on a new machine (inside reproduce/Dockerfile or directly on a host with the same paths).
#   bash reproduce/restore.sh [backup|scratch] [openvitac_git_url]
# Layout after restore (paths matter: editable installs point to them):
#   /workspace/OpenViTac                  simulator + benchmark code (modified), third_party/{IsaacLab,curobo,TacEx}
#   /root/miniconda3/envs/OpenViTac       conda env (Isaac Sim 4.5, Isaac Lab 2.1.1, cuRobo, TacEx/UIPC)
#   /workspace/tactile_base               this repo (openpi fork: OpenVTLA, MoE), uv venv in .venv
#   /workspace/openpi_data                datasets, base weights cache, eval server scripts/logs
set -euo pipefail
MODE=${1:-backup}; OV_REPO=${2:-}
R=yrpark/openvitac-workspace-backup
[ -f /run/secrets/hf_token ] && export HF_TOKEN=$(cat /run/secrets/hf_token)
HF=/root/miniconda3/bin/hf
dl(){ $HF download "$R" "$1" --repo-type dataset --local-dir /tmp/bk >/dev/null; }

if [ "$MODE" = backup ]; then
  # 1) code snapshot (OpenViTac incl. TacEx with the built libuipc) + third_party pins
  dl code/openvitac_code.tar.gz && tar -C /workspace -xzf /tmp/bk/code/openvitac_code.tar.gz
  dl code/openvitac_third_party_built.tar.gz && tar -C /workspace -xzf /tmp/bk/code/openvitac_third_party_built.tar.gz
  # 2) exact conda env
  dl conda_OpenViTac.tar.gz && mkdir -p /root/miniconda3/envs/OpenViTac \
    && tar -C /root/miniconda3/envs/OpenViTac -xzf /tmp/bk/conda_OpenViTac.tar.gz \
    && /root/miniconda3/envs/OpenViTac/bin/conda-unpack
  # editable packages (IsaacLab, cuRobo, TacEx) are not in conda-pack: reinstall in place
  cd /workspace/OpenViTac/third_party
  P=/root/miniconda3/envs/OpenViTac/bin/pip
  for s in isaaclab isaaclab_assets isaaclab_mimic isaaclab_rl isaaclab_tasks; do $P install --no-deps -e IsaacLab/source/$s; done
  $P install --no-deps --no-build-isolation -e curobo
  $P install --no-deps -e TacEx/source/tacex -e TacEx/source/tacex_assets -e TacEx/source/tacex_tasks
  rm -rf /tmp/bk/conda_OpenViTac.tar.gz
else
  # from scratch: OpenViTac code from git, then the upstream installer (creates the conda env, compiles libuipc)
  git clone -b tactile-vla "$OV_REPO" /workspace/OpenViTac
  cd /workspace/OpenViTac/third_party
  while read -r name url sha; do [ "$name" = AnyTouch2 ] && continue
    git clone -q "$url" "$name" && git -C "$name" checkout -q "$sha"; done < <(grep -v '^AnyTouch2' /workspace/tactile_base/reproduce/third_party_pins.txt)
  cd /workspace/OpenViTac && source /root/miniconda3/etc/profile.d/conda.sh && conda activate base && bash scripts/install.sh
  /root/miniconda3/envs/OpenViTac/bin/pip install -r /workspace/tactile_base/reproduce/pip_freeze_OpenViTac.txt --no-deps || true
fi

# 3) tactile_base python env
cd /workspace/tactile_base && git submodule update --init third_party/AnyTouch2 third_party/N0-VTLA || true
GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
# 3b) conda env "vtla" (N0-VTLA SOTA baseline server, editable install of third_party/N0-VTLA)
if [ "$MODE" = backup ]; then
  dl conda_vtla.tar.gz && mkdir -p /root/miniconda3/envs/vtla && tar -C /root/miniconda3/envs/vtla -xzf /tmp/bk/conda_vtla.tar.gz \
    && /root/miniconda3/envs/vtla/bin/conda-unpack && rm -f /tmp/bk/conda_vtla.tar.gz
  /root/miniconda3/envs/vtla/bin/pip install --no-deps -e /workspace/tactile_base/third_party/N0-VTLA || true
fi
# 4) AnyTouch2 tactile encoder weights
$HF download xxuan01/AnyTouch2-Model checkpoint-4frames.pth >/dev/null
# 5) eval server scripts + small data (datasets: hf download yrpark/openvitac-openvtla-data; models: hf download yrpark/<model>)
mkdir -p /workspace/openpi_data && $HF download $R --repo-type dataset --include "openpi_data/cache/**" "openpi_data/logs/*.py" "openpi_data/logs/*.sh" --local-dir /workspace >/dev/null || true
echo "restore done"
