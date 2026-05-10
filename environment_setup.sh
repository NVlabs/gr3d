#!/usr/bin/env bash
set -e

CONDA_ENV=${1:-""}
if [ -n "$CONDA_ENV" ]; then
    # This is required to activate conda environment
    eval "$(conda shell.bash hook)"

    conda create -n $CONDA_ENV python=3.10.14 -y
    conda activate $CONDA_ENV
    # This is optional if you prefer to use built-in nvcc
    conda install -c nvidia cuda-toolkit -y
else
    echo "Skipping conda environment creation. Make sure you have the correct environment activated."
fi

# Using uv to speedup installations
pip install uv

# Force copy mode for the uv cache. uv's default reflink/hardlink fast paths fail
# on networked filesystems (Lustre, NFS) with confusing "Permission denied" errors;
# copy mode is slightly slower but works everywhere.
export UV_LINK_MODE=copy

# This is required to enable PEP 660 support, and ensure the pip and uv are from local env
uv pip install -U uv pip jupyter setuptools

echo "[INFO] Using python $(which python)"
echo "[INFO] Using pip $(which pip)"
echo "[INFO] Using uv $(which uv)"

# Install FlashAttention2
uv pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8+cu122torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# Install VILA
uv pip install -e ".[train,eval]"

# Quantization requires the newest triton version, and introduce dependency issue
uv pip install triton==3.1.0

# numpy introduce a lot dependencies issues, separate from pyproject.yaml
# pip install numpy==1.26.4

# Replace transformers and deepspeed files
site_pkg_path=$(python -c 'import site; print(site.getsitepackages()[0])')
cp -rv ./llava/train/deepspeed_replace/* $site_pkg_path/deepspeed/

# Downgrade protobuf to 3.20 for backward compatibility
uv pip install protobuf==3.20.*

# ============================================================
# Omni3D 3D detection eval dependencies
# (used by scripts/v1_5/eval/cotdet3d.sh + 3rd_party/cubercnn).
#
# We build pytorch3d and detectron2 from source against the locally installed
# torch==2.3.0+cu121. This is slower (~10-20 min) than prebuilt wheels but works
# across host GLIBC versions; the prebuilt miropsota wheels require GLIBC 2.32+
# which Ubuntu 20.04 (GLIBC 2.31) does not provide.
# ============================================================
uv pip install fvcore iopath omegaconf tabulate pyyaml
uv pip install --no-build-isolation \
    "git+https://github.com/facebookresearch/detectron2.git"
uv pip install --no-build-isolation \
    "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.8"


# pip install gradio==4.27.0  pydantic==2.10.6 pydantic-core==2.27.2 fastapi==0.112.4 gradio_box_promptable_image deepspeed==0.13.0 triton==2.3.0