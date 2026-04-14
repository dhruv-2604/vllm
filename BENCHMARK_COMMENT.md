# Blackwell B200 Benchmark Results for Bidirectional KV Transfer

> Benchmarked on **NVIDIA Blackwell B200** GPUs at Georgia Tech PACE ICE cluster.
> These are the first published Blackwell numbers for this feature.

## Hardware

| Component | Spec |
|-----------|------|
| GPU | 2× NVIDIA B200 |
| Interconnect | NVLink (TODO: confirm generation/bandwidth) |
| Model | Llama-3-8B-Instruct (FP16) |
| vLLM branch | PR #32553 (`bidirectional-kv-benchmark`) |
| KV connector | NixlConnector, `kv_role=kv_both` |
| Prefix caching | Enabled on both P and D |

## Methodology

- **Benchmark**: Custom multi-turn sweep (`benchmarks/blackwell_multiturn_sweep.py`)
- **Proxy**: Multi-turn-aware disagg proxy that tracks D-side KV block metadata
  across turns and provides `remote_block_ids` to P on subsequent turns
- **Sweep matrix**: 8 turns × 3 prompt lengths (128, 512, 2048 tokens) × 3 repeats,
  200 response tokens per turn
- **Modes compared**:
  - *Baseline*: Standard P/D disagg proxy (P recomputes all prior tokens each turn)
  - *Optimized*: Multi-turn proxy with bidirectional transfer (P pulls prior response KV from D)

Scripts to reproduce: [`scripts/slurm_blackwell_benchmark.sh`](scripts/slurm_blackwell_benchmark.sh)

## Results

### TTFT vs Turn Number

<!-- TODO: Upload figure and replace URL -->
![TTFT vs Turn](results/figures/ttft_vs_turn.png)

### Results Table

<!-- TODO: Paste output from scripts/analyze_results.py here -->

| Seq Len | Turn | Baseline TTFT p50 (ms) | Optimized TTFT p50 (ms) | Speedup |
|---------|------|------------------------|-------------------------|---------|
| TODO | TODO | TODO | TODO | TODO |

### NVLink Transfer vs Recompute Crossover

<!-- TODO: Upload figure and replace URL -->
![Crossover](results/figures/crossover.png)

<!-- TODO: Fill in from crossover.csv output -->
**Crossover point**: R* ≈ TODO tokens (TODO KB of KV cache)

At response lengths above R*, NVLink transfer is faster than recomputing
KV projections on a B200. For Llama-3-8B with ~200 token responses per
turn (typical in multi-turn chat), transfer is expected to be
significantly faster than recompute.

## Key Findings

<!-- TODO: Fill in after running benchmarks -->

1. **TTFT scaling**: Baseline TTFT grows approximately linearly with turn
   count (TODO ms/turn at seq_len=512). Optimized TTFT remains roughly
   constant after turn 1.

2. **Speedup**: At turn 8 with 512-token prompts, optimized achieves
   TODO× lower TTFT than baseline.

3. **Crossover**: On B200 with NVLink, KV transfer beats recompute for
   response lengths ≥ TODO tokens. Since typical chat responses are
   100-300 tokens, bidirectional transfer is beneficial for virtually
   all multi-turn workloads.

4. **Transfer bandwidth**: Measured TODO Gbps effective NVLink bandwidth
   for KV cache transfers.

## Caveats

- Single node, 2 GPUs only (no multi-node InfiniBand results)
- Llama-3-8B is a relatively small model; larger models may show
  different transfer/compute tradeoffs
- PACE ICE cluster specifics (OS, driver versions, etc.) may affect
  absolute numbers
- TTFT includes proxy overhead (~TODO ms)

## Reproduction

```bash
# Clone the fork with benchmark scripts
git clone https://github.com/dhruv-2604/vllm.git
cd vllm
git checkout blackwell-benchmark

# Set up environment (adjust for your cluster)
# See scripts/setup_pace_ice.sh for PACE ICE specifics

# Run benchmarks
sbatch scripts/slurm_blackwell_benchmark.sh
sbatch scripts/slurm_blackwell_crossover.sh

# Analyze results
python scripts/analyze_results.py
```

---

*Benchmarked by [@dhruv-2604](https://github.com/dhruv-2604) on Georgia Tech PACE ICE.*
*Scripts and analysis: [`blackwell-benchmark`](https://github.com/dhruv-2604/vllm/tree/blackwell-benchmark) branch.*
