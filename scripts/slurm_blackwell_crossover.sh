#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
#
# SLURM job for Blackwell B200 NVLink-vs-recompute crossover measurement.
# Launches P+D+proxy, runs crossover sweep, outputs CSV.
#
#SBATCH -J vllm-crossover
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:B200:2
#SBATCH -C B200
# ^^^ VERIFY: same gres note as slurm_blackwell_benchmark.sh
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

cd $SLURM_SUBMIT_DIR
mkdir -p logs results

module purge
module load anaconda3
conda activate vllm-bidir

MODEL="$HOME/scratch/models/Meta-Llama-3-8B-Instruct"
if [ -d "$TMPDIR" ]; then
    cp -r "${MODEL}" "$TMPDIR/model"
    MODEL="$TMPDIR/model"
fi

PREFILL_PORT=8100
DECODE_PORT=8200
PROXY_PORT=8000

echo "Node: $(hostname)"
echo "GPUs: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

cleanup() {
    kill $(jobs -p) 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

wait_for_server() {
    local url=$1 name=$2 max_wait=180 elapsed=0
    echo "Waiting for ${name}..."
    while ! curl -s "${url}/health" > /dev/null 2>&1 && \
          ! curl -s "${url}/v1/models" > /dev/null 2>&1; do
        sleep 3; elapsed=$((elapsed + 3))
        if [ $elapsed -ge $max_wait ]; then
            echo "ERROR: ${name} timeout"
            tail -20 results/*.log 2>/dev/null || true
            exit 1
        fi
    done
    echo "${name} ready (${elapsed}s)"
}

# Launch P + D
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" --port ${PREFILL_PORT} --served-model-name model \
    --kv-transfer-config \
    '{"kv_connector":"NixlConnector","kv_role":"kv_both","kv_rank":0,"kv_parallel_size":2}' \
    --enable-prefix-caching \
    > results/crossover_prefill.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" --port ${DECODE_PORT} --served-model-name model \
    --kv-transfer-config \
    '{"kv_connector":"NixlConnector","kv_role":"kv_both","kv_rank":1,"kv_parallel_size":2}' \
    --enable-prefix-caching \
    > results/crossover_decode.log 2>&1 &

wait_for_server "http://localhost:${PREFILL_PORT}" "Prefill"
wait_for_server "http://localhost:${DECODE_PORT}" "Decode"

# Launch multi-turn proxy
python examples/online_serving/disaggregated_serving/disagg_multiturn_proxy.py \
    --model model \
    --prefill "localhost:${PREFILL_PORT}" \
    --decode "localhost:${DECODE_PORT}" \
    --port ${PROXY_PORT} \
    > results/crossover_proxy.log 2>&1 &

wait_for_server "http://localhost:${PROXY_PORT}" "Proxy"

# Run crossover sweep
python benchmarks/blackwell_crossover.py \
    --prefill-url "http://localhost:${PREFILL_PORT}" \
    --proxy-url "http://localhost:${PROXY_PORT}" \
    --model model \
    --response-lengths "16,32,64,128,256,512,1024,2048,4096" \
    --repeats 10 \
    --output results/crossover.csv

echo "Done. Results: results/crossover.csv"
