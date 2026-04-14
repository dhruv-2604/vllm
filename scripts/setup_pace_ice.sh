#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
#
# One-time environment setup for PACE ICE (run on login node).
#
# Usage:
#   bash scripts/setup_pace_ice.sh
#
# After this completes, all SLURM jobs will use the 'vllm-bidir' conda env.

set -euo pipefail

echo "=== Setting up vLLM bidirectional KV benchmark environment ==="

# ---------------------------------------------------------------
# 1. Create conda environment
# ---------------------------------------------------------------
module purge
module load anaconda3

ENV_NAME="vllm-bidir"

if conda info --envs | grep -q "^${ENV_NAME} "; then
    echo "Conda env '${ENV_NAME}' already exists, skipping create"
else
    echo "Creating conda env '${ENV_NAME}' with Python 3.11..."
    conda create -n "${ENV_NAME}" python=3.11 -y
fi

conda activate "${ENV_NAME}"

# ---------------------------------------------------------------
# 2. Install vLLM (precompiled — no CUDA build needed)
# ---------------------------------------------------------------
cd "$(dirname "$0")/.."
echo "Installing vLLM from $(pwd)..."

# Use precompiled to avoid needing nvcc on the login node
VLLM_USE_PRECOMPILED=1 pip install -e .

# ---------------------------------------------------------------
# 3. Install Nixl (KV connector backend)
# ---------------------------------------------------------------
# TODO: Verify this works on PACE ICE. If pip install fails,
# you may need to build from source or use a pre-built module.
# Check: https://github.com/ai-dynamo/nixl
echo "Installing nixl..."
pip install nixl || echo "WARNING: nixl pip install failed — may need manual install"

# ---------------------------------------------------------------
# 4. Install benchmark dependencies
# ---------------------------------------------------------------
pip install aiohttp uvicorn fastapi matplotlib pandas

# ---------------------------------------------------------------
# 5. Download model to scratch (if not already there)
# ---------------------------------------------------------------
MODEL_DIR="$HOME/scratch/models/Meta-Llama-3-8B-Instruct"
if [ -d "${MODEL_DIR}" ]; then
    echo "Model already exists at ${MODEL_DIR}"
else
    echo "Downloading Llama-3-8B-Instruct to ${MODEL_DIR}..."
    echo "NOTE: You need a Hugging Face token with Llama access."
    echo "Run: huggingface-cli login"
    pip install huggingface_hub
    python -c "
from huggingface_hub import snapshot_download
snapshot_download('meta-llama/Meta-Llama-3-8B-Instruct',
                  local_dir='${MODEL_DIR}')
"
fi

# ---------------------------------------------------------------
# 6. Create required directories
# ---------------------------------------------------------------
mkdir -p results
mkdir -p logs

# ---------------------------------------------------------------
# 7. Smoke tests
# ---------------------------------------------------------------
echo ""
echo "=== Smoke tests ==="
python -c "import vllm; print(f'vLLM version: {vllm.__version__}')"
python -c "import nixl; print('nixl: OK')" 2>/dev/null || echo "WARNING: nixl import failed"
python -c "import aiohttp, fastapi, uvicorn; print('benchmark deps: OK')"
python -c "import matplotlib, pandas; print('analysis deps: OK')"

echo ""
echo "=== Setup complete ==="
echo "Environment: conda activate ${ENV_NAME}"
echo "Model path:  ${MODEL_DIR}"
echo ""
echo "Next steps:"
echo "  1. Verify B200 GPU availability:  sinfo -p ice-gpu"
echo "  2. Check GPU gres string:         sinfo -p ice-gpu -o '%G' | sort -u"
echo "  3. Update SLURM scripts with correct --gres and -C values"
echo "  4. Submit:  sbatch scripts/slurm_blackwell_benchmark.sh"
