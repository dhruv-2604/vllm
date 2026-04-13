# Bidirectional KV Cache Transfer for Multi-Turn P/D Disaggregated Serving

## Problem Statement

In vLLM's prefill/decode (P/D) disaggregated architecture, each conversation
turn forces the prefill node to recompute KV projections for **all prior
response tokens** from scratch. The decode node already holds these KV caches
from autoregressive generation, but no mechanism exists to transfer them back
to the prefill node. This causes time-to-first-token (TTFT) to grow linearly
with turn count.

**Example**: 4-turn conversation, 200 tokens/response, 128-token prompts:
- Turn 1: P prefills 128 tokens (normal)
- Turn 2: P prefills 128 + 200 + 128 = 456 tokens (200 redundant)
- Turn 3: P prefills 128 + 200 + 128 + 200 + 128 = 784 tokens (400 redundant)
- Turn 4: P prefills 1112 tokens (600 redundant)

Related: vLLM RFC #32733

## Architecture Overview

### Current Unidirectional Flow (P -> D)

```
Turn 1:
  Proxy ──[prompt, max_tokens=1]──> P (prefill)
  P computes KV for prompt, finishes FINISHED_LENGTH_CAPPED
  P.request_finished() returns kv_transfer_params with block_ids
  Proxy ──[full request + P's kv_transfer_params]──> D (decode)
  D.get_num_new_matched_tokens() returns full prompt length
  D pulls KV from P via RDMA (start_load_kv)
  D generates response tokens autoregressively
  D finishes. Blocks freed. No metadata returned to proxy.

Turn 2:
  Proxy ──[prompt1 + response1 + prompt2, max_tokens=1]──> P
  P has NO access to D's response1 KV blocks
  P recomputes KV for ALL tokens including response1  <-- THE PROBLEM
  ...same flow as turn 1...
```

### Proposed Bidirectional Flow (P <-> D)

```
Turn 1:
  Proxy ──[prompt1, max_tokens=1, do_remote_decode=true]──> P
  P computes KV for prompt1, returns kv_transfer_params
  Proxy ──[full req + P's params + report_decode_kv=true]──> D
  D pulls KV from P, generates response1
  D.request_finished() returns kv_transfer_params with D's block_ids  <-- NEW
  Proxy stores D's block info in ConversationState

Turn 2:
  Proxy computes: D has response1 blocks at known positions
  Proxy ──[full conv, do_remote_decode=true, do_remote_prefill=true,
           remote_block_ids=D's response blocks,
           remote_num_tokens=response1_len]──> P
  P checks local prefix cache -> may hit on prompt1 blocks (LRU-retained)
  P.get_num_new_matched_tokens() -> response1 tokens available from D
  P pulls response1 KV from D via RDMA (async)
  P computes KV ONLY for prompt2 tokens                <-- THE FIX
  P.request_finished() returns all block_ids (local + transferred)
  Proxy ──[full req + P's params + report_decode_kv=true]──> D
  D pulls all KV from P, generates response2
  Proxy stores D's updated block info
```

## Data Flow Diagram

```
                    Turn N (N > 1)
                    ==============

   ┌─────────┐                          ┌──────────┐
   │  Proxy   │                          │  Proxy   │
   │  State   │ ◄── stores D's blocks ──│  Router  │
   └────┬─────┘                          └──┬───┬───┘
        │                                   │   │
        │  kv_transfer_params with          │   │  kv_transfer_params with
        │  D's response block_ids           │   │  P's full block_ids +
        │  + remote_num_tokens              │   │  report_decode_kv=true
        │                                   │   │
        ▼                                   │   ▼
   ┌─────────────┐                     ┌────┴────────────┐
   │  P instance │                     │   D instance     │
   │  kv_both    │                     │   kv_both        │
   │             │                     │                  │
   │ 1. Local    │                     │ 1. Pull all KV   │
   │    prefix   │                     │    from P (RDMA) │
   │    cache    │                     │                  │
   │    lookup   │                     │ 2. Generate      │
   │             │  RDMA READ          │    response      │
   │ 2. Pull     │◄════════════════════│    tokens        │
   │    response │  (D's response KV)  │                  │
   │    KV from D│                     │ 3. Report blocks │
   │             │                     │    on finish     │
   │ 3. Compute  │                     │    (delay-free)  │
   │    only new │                     │                  │
   │    prompt   │  RDMA READ          │                  │
   │    tokens   │════════════════════►│                  │
   │             │  (P's all KV)       │                  │
   │ 4. Report   │                     │                  │
   │    all      │                     │                  │
   │    blocks   │                     │                  │
   └─────────────┘                     └──────────────────┘
```

## Interface Changes

### 1. NixlConnectorScheduler.request_finished() — D-Side Block Reporting

**File**: `vllm/distributed/kv_transfer/kv_connector/v1/nixl_connector.py`

**Current**: Only returns block metadata when `do_remote_decode=True` AND
`FINISHED_LENGTH_CAPPED` (P-side path).

**Change**: Add a new path after the existing `do_remote_decode` block
(after line 1006):

```python
def request_finished(self, request, block_ids):
    # ... existing P-side logic (lines 933-1006) ...

    # NEW: D-side block reporting for multi-turn reuse
    if params.get("report_decode_kv"):
        delay_free = any(len(group) > 0 for group in block_ids)
        if delay_free:
            self._reqs_need_send[request.request_id] = (
                time.perf_counter() + envs.VLLM_NIXL_ABORT_REQUEST_TIMEOUT
            )
            block_ids = self.get_sw_clipped_blocks(block_ids)
        return delay_free, dict(
            do_remote_prefill=True,
            do_remote_decode=False,
            remote_block_ids=block_ids,
            remote_engine_id=self.engine_id,
            remote_request_id=request.request_id,
            remote_host=self.side_channel_host,
            remote_port=self.side_channel_port,
            tp_size=self.vllm_config.parallel_config.tensor_parallel_size,
        )
```

**Rationale**: Reuses the exact same delay-free + expiration timer pattern
already used on the P side (lines 978-989). D keeps blocks alive until P
reads them on the next turn (or `VLLM_NIXL_ABORT_REQUEST_TIMEOUT` expires).

### 2. NixlConnectorScheduler.get_num_new_matched_tokens() — Partial Remote

**Current** (line 796): Returns `len(prompt) - num_computed_tokens` as
external, assuming the remote has ALL remaining tokens.

**Change**: Support `remote_num_tokens` field in `kv_transfer_params`:

```python
def get_num_new_matched_tokens(self, request, num_computed_tokens):
    params = request.kv_transfer_params
    if params is not None and params.get("do_remote_prefill"):
        token_ids = request.prompt_token_ids or []
        actual = self._mamba_prefill_token_count(len(token_ids))

        # NEW: remote may only cover a subset of tokens
        remote_num_tokens = params.get("remote_num_tokens")
        if remote_num_tokens is not None:
            count = min(remote_num_tokens, actual - num_computed_tokens)
        else:
            count = actual - num_computed_tokens

        if count > 0:
            return count, True
    # ... rest unchanged ...
```

**Why `remote_num_tokens`?** In the original P->D flow, the remote (P) has
ALL prompt tokens, so `actual - num_computed` is correct. In bidirectional
flow, D only has the response portion. The proxy knows exactly how many
tokens D has and passes this via `remote_num_tokens`.

### 3. No Changes Required

The following components work as-is:

- **Scheduler** (`vllm/v1/core/sched/scheduler.py`): The scheduling loop
  already handles mixed local+external tokens. `num_computed_tokens =
  local + external`, `num_new_tokens = total - computed`. No changes needed.

- **`update_state_after_alloc`**: Already processes both `do_remote_decode`
  (line 820) and `do_remote_prefill` (line 826) in sequence.

- **Worker-side methods**: `start_load_kv`, `wait_for_layer_load`,
  `save_kv_layer` all work regardless of transfer direction.

- **API protocol**: `kv_transfer_params` is already in both request and
  response for chat completions, completions, and disagg serving endpoints.

- **KVTransferConfig**: `kv_both` role already exists.

## Verified Design Decisions

### Issue 1: P's Prefix Cache State on Turn 2

**Verified**: When P's request finishes after turn 1 and `finished_sending`
triggers `_free_blocks`, `block_pool.free_blocks()` decrements `ref_cnt` but
**preserves the block hash** in `cached_block_hash_to_block`. Blocks remain
findable by `get_computed_blocks()` on turn 2.

**Caveat**: This is LRU-based, not guaranteed. Under heavy load, P's block
pool may evict prompt1 blocks between turns. The design handles this:

- If P has local hits: `remote_num_tokens` covers only response tokens
- If P has 0 local hits: `remote_num_tokens` covers response tokens, and
  P recomputes prompt tokens that aren't locally cached

The proxy always sends D's response blocks. P's connector correctly computes
`count = min(remote_num_tokens, actual - num_computed_tokens)` regardless of
how many local hits exist.

### Issue 2: Block Ordering Assumption

**Verified**: `req_to_blocks` is built sequentially — null blocks, then
prefix cache blocks, then external blocks, then new blocks. Block IDs
returned by `get_block_ids()` follow token position order.
`block_ids[num_prompt_blocks:]` correctly extracts response blocks.

### Issue 3: report_decode_kv Scope

The proxy sets `report_decode_kv=true` in D's request ONLY when the
conversation may have future turns. Logic:

```python
# In proxy:
report_decode_kv = not is_final_turn(request)
# Default: True for streaming chat completions (most common case)
# Can be set to False via a custom header or parameter
```

When `report_decode_kv` is not set, D frees blocks immediately (existing
behavior). No unnecessary block retention.

### Issue 4: Timing Instrumentation

We add transfer vs. compute breakdown using vLLM's existing
`KVConnectorStats` mechanism:

```python
# In NixlConnectorWorker:
class NixlKVConnectorStats(KVConnectorStats):
    # Existing fields already track transfer metrics.
    # We add:
    "kv_transfer_time_ms": float    # RDMA transfer duration
    "num_tokens_transferred": int   # tokens loaded from remote
    "num_tokens_recomputed": int    # tokens computed locally
```

These stats are already collected per-step via `get_kv_connector_stats()`
and surfaced in `ModelRunnerOutput.kv_connector_output.kv_connector_stats`.
The benchmark script reads them from the `/metrics` Prometheus endpoint.

For more detailed profiling, use `VLLM_LOGGING_LEVEL=DEBUG` which logs
per-request transfer timing in the NixlConnectorWorker.

## Edge Cases

### D Evicts Blocks Before P Reads (Turn Gap > Timeout)

The expiration timer (`VLLM_NIXL_ABORT_REQUEST_TIMEOUT`, default 60s) handles
this. If P doesn't read within the timeout, D frees the blocks. When P
subsequently tries to read, the RDMA transfer fails. The existing
`kv_load_failure_policy` config controls behavior:

- `"recompute"` (recommended): P falls back to recomputing all tokens
- `"fail"`: Request fails with error

### TP Heterogeneity Between P and D

Handled by NixlConnector's existing `TpKVTopology` and
`HeteroTPTransferConfig`. The same RDMA read/write logic works regardless
of which direction the transfer goes.

### Block Size Differences Between P and D

Handled by existing `block_size_ratio` logic in `_read_blocks()` and the
`kv_postprocess_blksize_on_receive()` function.

### Concurrent Produce + Consume on P

On turn 2+, P simultaneously:
1. Consumes KV from D (response tokens via RDMA)
2. Produces KV for D (all tokens, after compute completes)

This works because:
- `update_state_after_alloc` processes `do_remote_decode` first (line 820),
  then `do_remote_prefill` (line 826)
- The async load (`WAITING_FOR_REMOTE_KVS`) completes before P's forward
  pass runs, so there is no GPU contention
- After compute, `request_finished` reports ALL blocks (loaded + computed)

### Proxy Crash / State Loss

If the proxy loses conversation state, it cannot construct D→P transfer
params. Fallback: the next turn runs as if it were turn 1 (full
recomputation). This is the existing behavior — no regression.

## File Change Summary

| File | Change | Lines |
|------|--------|-------|
| `vllm/distributed/kv_transfer/kv_connector/v1/nixl_connector.py` | Add `report_decode_kv` path in `request_finished()` | ~20 lines |
| `vllm/distributed/kv_transfer/kv_connector/v1/nixl_connector.py` | Add `remote_num_tokens` in `get_num_new_matched_tokens()` | ~5 lines |
| `examples/online_serving/disaggregated_serving/disagg_multiturn_proxy.py` | New: multi-turn proxy | ~400 lines |
| `benchmarks/disagg_multiturn_benchmark.py` | New: benchmark script | ~300 lines |
| `scripts/slurm_disagg_baseline.sh` | New: SLURM job | ~50 lines |
| `scripts/slurm_disagg_bidirectional.sh` | New: SLURM job | ~50 lines |
| `tests/v1/kv_connector/unit/test_nixl_bidirectional.py` | New: unit tests | ~200 lines |

## Testing Strategy

1. **Unit tests**: Mock `NixlConnectorScheduler`, verify:
   - `request_finished` returns correct params when `report_decode_kv=True`
   - `get_num_new_matched_tokens` correctly uses `remote_num_tokens`
   - Both flags work simultaneously in `update_state_after_alloc`

2. **Integration test** (2 GPUs):
   - Launch P (kv_both) + D (kv_both) + multi-turn proxy
   - Run 3-turn conversation, verify output matches non-disaggregated vLLM
   - Verify TTFT on turn 3 is lower with bidirectional transfer

3. **Benchmark** (2 GPUs):
   - 8-turn conversations at sequence lengths 128/512/2048
   - Compare baseline (unidirectional) vs optimized (bidirectional)
   - Metrics: TTFT (p50/p95), prefill compute time, transfer time
