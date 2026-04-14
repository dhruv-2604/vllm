#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Blackwell B200 NVLink-vs-recompute crossover microbenchmark.

Measures the point at which transferring KV cache over NVLink becomes
faster than recomputing KV projections via prefill, as a function of
response length (number of tokens).

This is the novel Blackwell-specific data point that doesn't exist
anywhere else — it quantifies the transfer-vs-recompute tradeoff on
B200 hardware with NVLink interconnect.

Architecture:
  - GPU 0: Prefill instance (P) — measures recompute time
  - GPU 1: Decode instance (D) — holds KV cache, P pulls from it

For each response length R:
  1. D generates R tokens (populating its KV cache)
  2. Measure t_transfer: time for P to pull R tokens of KV from D via RDMA
  3. Measure t_recompute: time for P to prefill R tokens from scratch
  4. Record both, find crossover R* where t_transfer == t_recompute

Usage:
  python blackwell_crossover.py \
      --prefill-url http://localhost:8100 \
      --decode-url http://localhost:8200 \
      --proxy-url http://localhost:8000 \
      --model meta-llama/Meta-Llama-3-8B-Instruct \
      --output results/crossover.csv

Requires: 2 B200 GPUs, vLLM with PR #32553, NixlConnector, kv_role=kv_both.
The multi-turn proxy (disagg_multiturn_proxy.py) must be running.
"""

import argparse
import asyncio
import csv
import json
import logging
import time

import aiohttp

logger = logging.getLogger("blackwell_crossover")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

AIOHTTP_TIMEOUT = aiohttp.ClientTimeout(total=600)

# Llama-3-8B KV cache size per token (fp16):
# 32 layers × 8 KV heads × 128 head_dim × 2 (K+V) × 2 bytes = 131072 bytes
KV_BYTES_PER_TOKEN = 32 * 8 * 128 * 2 * 2


def make_filler_prompt(target_tokens: int, unique_id: str = "") -> str:
    """Generate a prompt that tokenizes to roughly target_tokens."""
    prefix = f"Request {unique_id}. " if unique_id else ""
    n_words = max(1, int(target_tokens / 1.3))
    words = [
        "the", "quick", "brown", "fox", "jumps", "over", "a", "lazy", "dog",
        "and", "then", "runs", "across", "the", "wide", "open", "field",
        "while", "the", "sun", "sets", "behind", "the", "distant", "hills",
        "creating", "a", "beautiful", "golden", "glow", "that", "reflects",
    ]
    body = " ".join(words[i % len(words)] for i in range(n_words))
    return prefix + body


async def measure_recompute(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    num_tokens: int,
    repeats: int,
) -> list[float]:
    """Measure prefill time for num_tokens on a single vLLM instance.

    Sends a prompt of ~num_tokens to the prefill instance with max_tokens=1,
    measuring TTFT as a proxy for prefill compute time.

    Returns list of TTFT values in milliseconds.
    """
    ttfts = []
    for i in range(repeats):
        prompt = make_filler_prompt(num_tokens, unique_id=f"recomp_{num_tokens}_{i}")
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": True,
        }

        start_ns = time.perf_counter_ns()
        ttft_ns = None

        async with session.post(
            f"{url}/v1/chat/completions",
            json=payload,
            headers={"Content-Type": "application/json"},
        ) as resp:
            if resp.status != 200:
                error = await resp.text()
                logger.error("Recompute request failed: %s", error[:200])
                continue

            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    if ttft_ns is None:
                        ttft_ns = time.perf_counter_ns() - start_ns
                    break

        if ttft_ns is not None:
            ttfts.append(ttft_ns / 1e6)

    return ttfts


async def measure_transfer(
    session: aiohttp.ClientSession,
    proxy_url: str,
    model: str,
    response_tokens: int,
    repeats: int,
) -> list[float]:
    """Measure KV transfer time for response_tokens via a 2-turn conversation.

    Turn 1: Generate response_tokens (D populates its KV cache, proxy stores state).
    Turn 2: P pulls response_tokens of KV from D. The TTFT of turn 2 minus
            the small prefill cost for the new prompt approximates transfer time.

    Returns list of turn-2 TTFT values in milliseconds (transfer-dominated).
    """
    ttfts = []
    for i in range(repeats):
        # Unique first message so each repeat is a fresh conversation
        first_prompt = make_filler_prompt(
            64, unique_id=f"xfer_{response_tokens}_{i}"
        )
        messages = [{"role": "user", "content": first_prompt}]

        # Turn 1: generate response_tokens (populates D's KV cache)
        payload_t1 = {
            "model": model,
            "messages": messages,
            "max_tokens": response_tokens,
            "min_tokens": response_tokens,
            "temperature": 0.0,
            "stream": True,
        }

        assistant_chunks = []
        async with session.post(
            f"{proxy_url}/v1/chat/completions",
            json=payload_t1,
            headers={"Content-Type": "application/json"},
        ) as resp:
            if resp.status != 200:
                error = await resp.text()
                logger.error("Turn 1 failed for R=%d: %s", response_tokens, error[:200])
                continue

            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                try:
                    chunk = json.loads(line[6:])
                    delta = (
                        chunk.get("choices", [{}])[0]
                        .get("delta", {})
                        .get("content", "")
                    )
                    if delta:
                        assistant_chunks.append(delta)
                except json.JSONDecodeError:
                    pass

        assistant_text = "".join(assistant_chunks)
        if not assistant_text:
            logger.warning("Turn 1 produced no output for R=%d", response_tokens)
            continue

        messages.append({"role": "assistant", "content": assistant_text})

        # Turn 2: short new prompt — TTFT here is dominated by KV transfer
        # (P pulls response_tokens of KV from D, then prefills ~32 new tokens)
        turn2_prompt = make_filler_prompt(
            32, unique_id=f"xfer_t2_{response_tokens}_{i}"
        )
        messages.append({"role": "user", "content": turn2_prompt})

        payload_t2 = {
            "model": model,
            "messages": messages,
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": True,
        }

        start_ns = time.perf_counter_ns()
        ttft_ns = None

        async with session.post(
            f"{proxy_url}/v1/chat/completions",
            json=payload_t2,
            headers={"Content-Type": "application/json"},
        ) as resp:
            if resp.status != 200:
                error = await resp.text()
                logger.error("Turn 2 failed for R=%d: %s", response_tokens, error[:200])
                continue

            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    if ttft_ns is None:
                        ttft_ns = time.perf_counter_ns() - start_ns
                    break

        if ttft_ns is not None:
            ttfts.append(ttft_ns / 1e6)

    return ttfts


async def run_crossover(args: argparse.Namespace):
    response_lengths = [int(x) for x in args.response_lengths.split(",")]
    results = []

    async with aiohttp.ClientSession(timeout=AIOHTTP_TIMEOUT) as session:
        # Health checks
        for name, url in [
            ("Prefill", args.prefill_url),
            ("Proxy", args.proxy_url),
        ]:
            try:
                async with session.get(f"{url}/health") as resp:
                    pass
            except Exception:
                try:
                    async with session.get(f"{url}/v1/models") as resp:
                        pass
                except Exception as e:
                    logger.error("Cannot reach %s at %s: %s", name, url, e)
                    return

        logger.info(
            "Starting crossover sweep: R=%s, repeats=%d",
            response_lengths, args.repeats,
        )

        for R in response_lengths:
            logger.info("--- R = %d tokens (%.1f KB of KV) ---", R, R * KV_BYTES_PER_TOKEN / 1024)

            # Measure recompute time (direct to prefill instance, no proxy)
            recompute_times = await measure_recompute(
                session, args.prefill_url, args.model, R, args.repeats
            )

            # Measure transfer time (via multi-turn proxy)
            transfer_times = await measure_transfer(
                session, args.proxy_url, args.model, R, args.repeats
            )

            if not recompute_times or not transfer_times:
                logger.warning("Skipping R=%d: insufficient data", R)
                continue

            recompute_times.sort()
            transfer_times.sort()

            r_p50 = recompute_times[len(recompute_times) // 2]
            r_p95 = recompute_times[int(len(recompute_times) * 0.95)]
            t_p50 = transfer_times[len(transfer_times) // 2]
            t_p95 = transfer_times[int(len(transfer_times) * 0.95)]

            kv_bytes = R * KV_BYTES_PER_TOKEN
            # Transfer bandwidth: bytes / time
            transfer_bw_gbps = (
                (kv_bytes * 8) / (t_p50 * 1e-3) / 1e9 if t_p50 > 0 else 0
            )
            # Recompute throughput: tokens / time
            recompute_tps = R / (r_p50 * 1e-3) if r_p50 > 0 else 0

            logger.info(
                "R=%d: recompute_p50=%.1fms transfer_p50=%.1fms bw=%.1fGbps",
                R, r_p50, t_p50, transfer_bw_gbps,
            )

            results.append({
                "R": R,
                "kv_size_kb": round(kv_bytes / 1024, 1),
                "t_recompute_ms_p50": round(r_p50, 2),
                "t_recompute_ms_p95": round(r_p95, 2),
                "t_transfer_ms_p50": round(t_p50, 2),
                "t_transfer_ms_p95": round(t_p95, 2),
                "transfer_bw_gbps": round(transfer_bw_gbps, 2),
                "recompute_throughput_tokps": round(recompute_tps, 0),
                "n_recompute": len(recompute_times),
                "n_transfer": len(transfer_times),
            })

    # Write CSV
    if results:
        fieldnames = list(results[0].keys())
        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        logger.info("Wrote %d rows to %s", len(results), args.output)

        # Find crossover
        crossover_R = None
        for i in range(1, len(results)):
            prev = results[i - 1]
            curr = results[i]
            # Crossover: transfer was slower, now it's faster (or vice versa)
            prev_diff = prev["t_transfer_ms_p50"] - prev["t_recompute_ms_p50"]
            curr_diff = curr["t_transfer_ms_p50"] - curr["t_recompute_ms_p50"]
            if prev_diff * curr_diff < 0:
                # Linear interpolation
                R1, R2 = prev["R"], curr["R"]
                d1, d2 = prev_diff, curr_diff
                crossover_R = R1 + (R2 - R1) * (-d1) / (d2 - d1)
                break

        print("\n" + "=" * 60)
        print("CROSSOVER ANALYSIS COMPLETE")
        print("=" * 60)
        print(f"\n{'R':>8} {'recompute_p50':>14} {'transfer_p50':>14} {'winner':>10}")
        print("-" * 50)
        for r in results:
            winner = (
                "transfer" if r["t_transfer_ms_p50"] < r["t_recompute_ms_p50"]
                else "recompute"
            )
            print(
                f"{r['R']:>8} {r['t_recompute_ms_p50']:>13.1f}ms "
                f"{r['t_transfer_ms_p50']:>13.1f}ms {winner:>10}"
            )

        if crossover_R is not None:
            print(f"\nCrossover at R* ≈ {crossover_R:.0f} tokens "
                  f"({crossover_R * KV_BYTES_PER_TOKEN / 1024:.0f} KB of KV)")
        else:
            # Check if one always wins
            if all(r["t_transfer_ms_p50"] < r["t_recompute_ms_p50"] for r in results):
                print("\nTransfer is ALWAYS faster across all tested R values.")
            elif all(r["t_transfer_ms_p50"] >= r["t_recompute_ms_p50"] for r in results):
                print("\nRecompute is ALWAYS faster across all tested R values.")
            else:
                print("\nNo clean crossover found in tested range.")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Blackwell B200 NVLink-vs-recompute crossover analysis"
    )
    parser.add_argument(
        "--prefill-url", type=str, default="http://localhost:8100",
        help="Direct URL to the prefill vLLM instance (for recompute measurement)",
    )
    parser.add_argument(
        "--decode-url", type=str, default="http://localhost:8200",
        help="Direct URL to the decode vLLM instance (not used directly, "
             "but needed by the proxy)",
    )
    parser.add_argument(
        "--proxy-url", type=str, default="http://localhost:8000",
        help="URL to the multi-turn proxy (for transfer measurement)",
    )
    parser.add_argument(
        "--model", "-m", type=str, required=True,
        help="Model name as registered in vLLM",
    )
    parser.add_argument(
        "--response-lengths", type=str,
        default="16,32,64,128,256,512,1024,2048,4096",
        help="Comma-separated response lengths to sweep (default: 16..4096)",
    )
    parser.add_argument(
        "--repeats", type=int, default=10,
        help="Repeats per R value (default: 10)",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="results/crossover.csv",
        help="Output CSV path (default: results/crossover.csv)",
    )
    args = parser.parse_args()

    asyncio.run(run_crossover(args))


if __name__ == "__main__":
    main()
