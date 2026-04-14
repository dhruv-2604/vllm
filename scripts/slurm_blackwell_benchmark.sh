#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
#
# SLURM job script for Blackwell B200 multi-turn benchmark.
# Runs both baseline and optimized (bidirectional) configurations.
#
# Launches: P instance (GPU 0), D instance (GPU 1), proxy, benchmark client.
#
# Before first run:
#   1. Run: bash scripts/setup_pace_ice.sh
#   2. Verify GPU type string: sinfo -p ice-gpu -o '%G' | sort -u
#   3. Update --gres and -C below if B200 uses a different string
#
#SBATCH -J vllm-multiturn-bench
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:B200:2
#SBATCH -C B200
# ^^^ VERIFY: run `sinfo -p ice-gpu -o '%G' | sort -u` to confirm
#     the B200 gres string. It might be gpu:b200:2 or something else.
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

cd $SLURM_SUBMIT_DIR
mkdir -p logs results

# ============================================================
# Environment
# ============================================================
module purge
module load anaconda3
conda activate vllm-bidir

# ============================================================
# Configuration
# ============================================================
# Use model from scratch (downloaded by setup_pace_ice.sh)
MODEL="$HOME/scratch/models/Meta-Llama-3-8B-Instruct"

# Stage model to node-local SSD for faster loading
if [ -d "$TMPDIR" ]; then
    echo "Staging model to \$TMPDIR..."
    cp -r "${MODEL}" "$TMPDIR/model"
    MODEL="$TMPDIR/model"
    echo "Model staged to ${MODEL}"
fi

PREFILL_PORT=8100
DECODE_PORT=8200
PROXY_PORT=8000
BASELINE_PROXY_PORT=8001

echo "=== Job Info ==="
echo "Node: $(hostname)"
echo "GPUs: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Model: ${MODEL}"
echo ""

# ============================================================
# Helper functions
# ============================================================
cleanup() {
    echo "Cleaning up background processes..."
    kill $(jobs -p) 2>/dev/null || true
    wait 2>/dev/null || true
    # Copy results back from TMPDIR if needed
    echo "Job complete."
}
trap cleanup EXIT

wait_for_server() {
    local url=$1
    local name=$2
    local max_wait=180
    local elapsed=0
    echo "Waiting for ${name} at ${url}..."
    while ! curl -s "${url}/health" > /dev/null 2>&1 && \
          ! curl -s "${url}/v1/models" > /dev/null 2>&1; do
        sleep 3
        elapsed=$((elapsed + 3))
        if [ $elapsed -ge $max_wait ]; then
            echo "ERROR: ${name} did not start within ${max_wait}s"
            echo "--- Last 20 lines of server log ---"
            tail -20 results/*.log 2>/dev/null || true
            exit 1
        fi
    done
    echo "${name} is ready (${elapsed}s)"
}

# ============================================================
# Launch P and D instances with kv_role=kv_both
# ============================================================
echo "=== Starting Prefill instance (GPU 0, port ${PREFILL_PORT}) ==="
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" \
    --port ${PREFILL_PORT} \
    --served-model-name model \
    --kv-transfer-config \
    '{"kv_connector":"NixlConnector","kv_role":"kv_both","kv_rank":0,"kv_parallel_size":2}' \
    --enable-prefix-caching \
    > results/prefill_server.log 2>&1 &
PREFILL_PID=$!

echo "=== Starting Decode instance (GPU 1, port ${DECODE_PORT}) ==="
CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" \
    --port ${DECODE_PORT} \
    --served-model-name model \
    --kv-transfer-config \
    '{"kv_connector":"NixlConnector","kv_role":"kv_both","kv_rank":1,"kv_parallel_size":2}' \
    --enable-prefix-caching \
    > results/decode_server.log 2>&1 &
DECODE_PID=$!

wait_for_server "http://localhost:${PREFILL_PORT}" "Prefill"
wait_for_server "http://localhost:${DECODE_PORT}" "Decode"

# ============================================================
# Run 1: OPTIMIZED (bidirectional — multi-turn proxy)
# ============================================================
echo ""
echo "=========================================="
echo "  OPTIMIZED RUN (bidirectional transfer)  "
echo "=========================================="
echo ""

python examples/online_serving/disaggregated_serving/disagg_multiturn_proxy.py \
    --model model \
    --prefill "localhost:${PREFILL_PORT}" \
    --decode "localhost:${DECODE_PORT}" \
    --port ${PROXY_PORT} \
    > results/multiturn_proxy.log 2>&1 &
PROXY_PID=$!

wait_for_server "http://localhost:${PROXY_PORT}" "Multi-turn proxy"

python benchmarks/blackwell_multiturn_sweep.py \
    --url "http://localhost:${PROXY_PORT}" \
    --model model \
    --mode optimized \
    --num-turns 8 \
    --seq-lens "128,512,2048" \
    --repeats 3 \
    --response-tokens 200 \
    --output results/optimized_raw.csv

kill $PROXY_PID 2>/dev/null || true
wait $PROXY_PID 2>/dev/null || true

# ============================================================
# Run 2: BASELINE (standard disagg proxy — no bidirectional)
# ============================================================
echo ""
echo "=========================================="
echo "  BASELINE RUN (standard P/D, no bidir)   "
echo "=========================================="
echo ""

python examples/online_serving/disaggregated_serving/disagg_proxy_demo.py \
    --model model \
    --prefill "localhost:${PREFILL_PORT}" \
    --decode "localhost:${DECODE_PORT}" \
    --port ${BASELINE_PROXY_PORT} \
    > results/baseline_proxy.log 2>&1 &
BASELINE_PROXY_PID=$!

wait_for_server "http://localhost:${BASELINE_PROXY_PORT}" "Baseline proxy"

python benchmarks/blackwell_multiturn_sweep.py \
    --url "http://localhost:${BASELINE_PROXY_PORT}" \
    --model model \
    --mode baseline \
    --num-turns 8 \
    --seq-lens "128,512,2048" \
    --repeats 3 \
    --response-tokens 200 \
    --output results/baseline_raw.csv

kill $BASELINE_PROXY_PID 2>/dev/null || true

# ============================================================
# Done
# ============================================================
echo ""
echo "=========================================="
echo "  BENCHMARK COMPLETE"
echo "=========================================="
echo "Results: results/optimized_raw.csv, results/baseline_raw.csv"
echo "Logs:    results/*.log"
echo "Next:    python scripts/analyze_results.py"
