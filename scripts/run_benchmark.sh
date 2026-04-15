#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
#
# Shared benchmark logic — called by the GPU-specific SLURM wrappers.
# Not meant to be submitted directly via sbatch.
#
# Usage (called by SLURM wrapper):
#   bash scripts/run_benchmark.sh <gpu_tag>
#
# gpu_tag is used to prefix output files (e.g. "h200" or "blackwell").

set -euo pipefail

GPU_TAG="${1:?Usage: run_benchmark.sh <gpu_tag>}"

cd $SLURM_SUBMIT_DIR
mkdir -p logs results

module purge
module load anaconda3
conda activate vllm-bidir

MODEL="$HOME/scratch/models/Meta-Llama-3-8B-Instruct"

# Stage model to node-local SSD for faster loading
if [ -d "$TMPDIR" ] && [ -n "$TMPDIR" ]; then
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
echo "GPU tag: ${GPU_TAG}"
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
            echo "--- Last 20 lines of server logs ---"
            tail -20 results/${GPU_TAG}_*.log 2>/dev/null || true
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
    > "results/${GPU_TAG}_prefill_server.log" 2>&1 &

echo "=== Starting Decode instance (GPU 1, port ${DECODE_PORT}) ==="
CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" \
    --port ${DECODE_PORT} \
    --served-model-name model \
    --kv-transfer-config \
    '{"kv_connector":"NixlConnector","kv_role":"kv_both","kv_rank":1,"kv_parallel_size":2}' \
    --enable-prefix-caching \
    > "results/${GPU_TAG}_decode_server.log" 2>&1 &

wait_for_server "http://localhost:${PREFILL_PORT}" "Prefill"
wait_for_server "http://localhost:${DECODE_PORT}" "Decode"

# ============================================================
# Run 1: OPTIMIZED (bidirectional — multi-turn proxy)
# ============================================================
echo ""
echo "=========================================="
echo "  OPTIMIZED RUN (bidirectional transfer)  "
echo "=========================================="

python examples/online_serving/disaggregated_serving/disagg_multiturn_proxy.py \
    --model model \
    --prefill "localhost:${PREFILL_PORT}" \
    --decode "localhost:${DECODE_PORT}" \
    --port ${PROXY_PORT} \
    > "results/${GPU_TAG}_multiturn_proxy.log" 2>&1 &

wait_for_server "http://localhost:${PROXY_PORT}" "Multi-turn proxy"

python benchmarks/blackwell_multiturn_sweep.py \
    --url "http://localhost:${PROXY_PORT}" \
    --model model \
    --mode optimized \
    --num-turns 8 \
    --seq-lens "128,512,2048" \
    --repeats 3 \
    --response-tokens 200 \
    --output "results/${GPU_TAG}_optimized_raw.csv"

kill $(lsof -ti:${PROXY_PORT}) 2>/dev/null || true
sleep 2

# ============================================================
# Run 2: BASELINE (standard disagg proxy — no bidirectional)
# ============================================================
echo ""
echo "=========================================="
echo "  BASELINE RUN (standard P/D, no bidir)   "
echo "=========================================="

python examples/online_serving/disaggregated_serving/disagg_proxy_demo.py \
    --model model \
    --prefill "localhost:${PREFILL_PORT}" \
    --decode "localhost:${DECODE_PORT}" \
    --port ${BASELINE_PROXY_PORT} \
    > "results/${GPU_TAG}_baseline_proxy.log" 2>&1 &

wait_for_server "http://localhost:${BASELINE_PROXY_PORT}" "Baseline proxy"

python benchmarks/blackwell_multiturn_sweep.py \
    --url "http://localhost:${BASELINE_PROXY_PORT}" \
    --model model \
    --mode baseline \
    --num-turns 8 \
    --seq-lens "128,512,2048" \
    --repeats 3 \
    --response-tokens 200 \
    --output "results/${GPU_TAG}_baseline_raw.csv"

# ============================================================
# Run 3: CROSSOVER
# ============================================================
echo ""
echo "=========================================="
echo "  CROSSOVER (transfer vs recompute)       "
echo "=========================================="

# Restart multi-turn proxy for crossover
kill $(lsof -ti:${BASELINE_PROXY_PORT}) 2>/dev/null || true
sleep 2

python examples/online_serving/disaggregated_serving/disagg_multiturn_proxy.py \
    --model model \
    --prefill "localhost:${PREFILL_PORT}" \
    --decode "localhost:${DECODE_PORT}" \
    --port ${PROXY_PORT} \
    > "results/${GPU_TAG}_crossover_proxy.log" 2>&1 &

wait_for_server "http://localhost:${PROXY_PORT}" "Proxy (crossover)"

python benchmarks/blackwell_crossover.py \
    --prefill-url "http://localhost:${PREFILL_PORT}" \
    --proxy-url "http://localhost:${PROXY_PORT}" \
    --model model \
    --response-lengths "16,32,64,128,256,512,1024,2048,4096" \
    --repeats 10 \
    --output "results/${GPU_TAG}_crossover.csv"

# ============================================================
# Done
# ============================================================
echo ""
echo "=========================================="
echo "  ALL BENCHMARKS COMPLETE (${GPU_TAG})"
echo "=========================================="
echo "Results:"
echo "  results/${GPU_TAG}_optimized_raw.csv"
echo "  results/${GPU_TAG}_baseline_raw.csv"
echo "  results/${GPU_TAG}_crossover.csv"
echo "Logs:"
echo "  results/${GPU_TAG}_*.log"
