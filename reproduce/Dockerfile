# Reproduces the OpenViTac + tactile_base (openpi) workspace used for the tactile VLA experiments.
# Base image and apt packages match the original container (see apt_commands.txt, dpkg_list.txt).
#
# Two ways to get the Python environments:
#   RESTORE=backup (default): unpack the exact conda env + code snapshot from the private HF backup
#                             (yrpark/openvitac-workspace-backup). Needs an HF token as a build secret.
#   RESTORE=scratch:          rebuild from source with OpenViTac/scripts/install.sh (long; compiles libuipc).
#
# Build (from the tactile_base repo root):
#   DOCKER_BUILDKIT=1 docker build -f reproduce/Dockerfile --secret id=hf_token,env=HF_TOKEN -t tactile-vla:latest .
# Run:
#   docker run --gpus all -it --shm-size 32g -v /data:/data tactile-vla:latest
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive TZ=Asia/Seoul
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential curl ca-certificates git git-lfs pkg-config unzip zip tar wget autoconf automake libtool tmux ffmpeg \
      vim less htop tzdata libatomic1 libegl1 libgl1 libgles2 libglx0 libglu1-mesa libglvnd0 libgomp1 libsm6 libice6 libxi6 \
      libxrandr2 libxt6 libxext6 libxrender1 libxfixes3 libxcursor1 libxinerama1 libxcomposite1 libxdamage1 libxtst6 libxss1 \
      libxxf86vm1 libxkbcommon0 libxkbcommon-x11-0 libx11-xcb1 xauth libfreetype6 libfontconfig1 libnss3 libasound2 \
      libglib2.0-0 libgtk-3-0 libvulkan1 vulkan-tools libssl3 openssl mesa-utils net-tools cmake sudo pigz \
    && rm -rf /var/lib/apt/lists/*

# Miniconda (conda env "OpenViTac", Python 3.10) and uv (tactile_base / openpi, Python 3.11)
RUN curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/mc.sh \
    && bash /tmp/mc.sh -b -p /root/miniconda3 && rm /tmp/mc.sh \
    && /root/miniconda3/bin/pip install -q "huggingface_hub[hf_xet]"
RUN curl -LsSf https://astral.sh/uv/0.13.7/install.sh | sh
ENV PATH=/root/.local/bin:/root/miniconda3/bin:$PATH

WORKDIR /workspace
ARG RESTORE=backup
ARG OPENVITAC_REPO="https://github.com/YuriPark0123/openvitac-workspace-backup.git"
COPY . /workspace/tactile_base
RUN --mount=type=secret,id=hf_token,required=false \
    bash /workspace/tactile_base/reproduce/restore.sh "${RESTORE}" "${OPENVITAC_REPO}"

ENV OPENPI_DATA_HOME=/workspace/openpi_data/cache HF_LEROBOT_HOME=/workspace/openpi_data/lerobot
WORKDIR /workspace/tactile_base
