#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Blackwell B200 multi-turn benchmark sweep for bidirectional KV transfer.

Runs controlled multi-turn conversations against a vLLM endpoint (either
a direct instance or a disaggregated proxy) and records per-turn TTFT
metrics to CSV.

Two modes:
  baseline  — standard P/D with no bidirectional transfer
  optimized — bidirectional enabled (PR #32553 + multiturn proxy)

Usage:
  # Against the multi-turn proxy (optimized mode):
  python blackwell_multiturn_sweep.py \
      --url http://localhost:8000 \
      --model meta-llama/Meta-Llama-3-8B-Instruct \
      --mode optimized \
      --output results/optimized_raw.csv

  # Against a standard vLLM instance or standard disagg proxy (baseline):
  python blackwell_multiturn_sweep.py \
      --url http://localhost:8000 \
      --model meta-llama/Meta-Llama-3-8B-Instruct \
      --mode baseline \
      --output results/baseline_raw.csv

The sweep matrix (turns, sequence lengths, repeats) is configurable via
CLI flags. Defaults: 8 turns, seq_lens 128/512/2048, 3 repeats.
"""

import argparse
import asyncio
import csv
import json
import logging
import time

import aiohttp

logger = logging.getLogger("blackwell_sweep")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

AIOHTTP_TIMEOUT = aiohttp.ClientTimeout(total=600)


# ---------------------------------------------------------------------------
# Token-calibrated prompt generation
# ---------------------------------------------------------------------------

def make_prompt(target_tokens: int, turn: int) -> str:
    """Generate a user prompt that is roughly target_tokens long.

    Uses a repeating pattern so the tokenizer produces a predictable
    count.  Each word is ~1.3 tokens for Llama tokenizers, so we aim
    for target_tokens / 1.3 words.
    """
    # Unique prefix per turn to avoid exact prefix-cache hits across turns
    prefix = f"Turn {turn}. "
    n_words = max(1, int(target_tokens / 1.3) - len(prefix.split()))
    filler_words = [
        "the", "quick", "brown", "fox", "jumps", "over", "a", "lazy", "dog",
        "and", "then", "runs", "across", "the", "wide", "open", "field",
        "while", "the", "sun", "sets", "behind", "the", "distant", "hills",
    ]
    body = " ".join(filler_words[i % len(filler_words)] for i in range(n_words))
    return prefix + body


# ---------------------------------------------------------------------------
# Single conversation runner
# ---------------------------------------------------------------------------

async def run_conversation(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    num_turns: int,
    prompt_tokens: int,
    response_tokens: int,
    conv_id: str,
) -> list[dict]:
    """Run a multi-turn conversation and collect per-turn metrics.

    Returns a list of dicts, one per turn, with keys:
      conv_id, turn, prompt_tokens, cumulative_tokens,
      ttft_ms, latency_ms, output_tokens
    """
    messages: list[dict] = []
    results = []

    for turn in range(1, num_turns + 1):
        user_msg = make_prompt(prompt_tokens, turn)
        messages.append({"role": "user", "content": user_msg})

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": response_tokens,
            "min_tokens": response_tokens,
            "temperature": 0.0,
            "stream": True,
        }

        ttft_ns = None
        start_ns = time.perf_counter_ns()
        output_chunks: list[str] = []
        num_chunks = 0

        try:
            async with session.post(
                f"{url}/v1/chat/completions",
                json=payload,
                headers={"Content-Type": "application/json"},
            ) as resp:
                if resp.status != 200:
                    error = await resp.text()
                    logger.error(
                        "Turn %d failed (HTTP %d): %s", turn, resp.status, error[:200]
                    )
                    # Record failure and stop this conversation
                    results.append({
                        "conv_id": conv_id,
                        "turn": turn,
                        "prompt_tokens": prompt_tokens,
                        "cumulative_tokens": -1,
                        "ttft_ms": -1,
                        "latency_ms": -1,
                        "output_tokens": 0,
                        "error": error[:200],
                    })
                    break

                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break

                    if ttft_ns is None:
                        ttft_ns = time.perf_counter_ns() - start_ns

                    num_chunks += 1
                    try:
                        chunk = json.loads(data_str)
                        delta = (
                            chunk.get("choices", [{}])[0]
                            .get("delta", {})
                            .get("content", "")
                        )
                        if delta:
                            output_chunks.append(delta)
                    except json.JSONDecodeError:
                        pass

        except Exception as exc:
            logger.error("Turn %d exception: %s", turn, exc)
            results.append({
                "conv_id": conv_id,
                "turn": turn,
                "prompt_tokens": prompt_tokens,
                "cumulative_tokens": -1,
                "ttft_ms": -1,
                "latency_ms": -1,
                "output_tokens": 0,
                "error": str(exc),
            })
            break

        end_ns = time.perf_counter_ns()
        latency_ns = end_ns - start_ns

        if ttft_ns is None:
            ttft_ns = latency_ns

        assistant_text = "".join(output_chunks)
        messages.append({"role": "assistant", "content": assistant_text})

        # Rough cumulative token count (all messages so far)
        # This is approximate — actual count depends on tokenizer
        cumulative_chars = sum(len(m["content"]) for m in messages)
        approx_cumulative_tokens = int(cumulative_chars / 4)  # ~4 chars/token

        results.append({
            "conv_id": conv_id,
            "turn": turn,
            "prompt_tokens": prompt_tokens,
            "cumulative_tokens": approx_cumulative_tokens,
            "ttft_ms": round(ttft_ns / 1e6, 2),
            "latency_ms": round(latency_ns / 1e6, 2),
            "output_tokens": num_chunks,
        })

        logger.info(
            "conv=%s turn=%d ttft=%.1fms latency=%.1fms chunks=%d",
            conv_id, turn, ttft_ns / 1e6, latency_ns / 1e6, num_chunks,
        )

    return results


# ---------------------------------------------------------------------------
# Sweep driver
# ---------------------------------------------------------------------------

async def run_sweep(args: argparse.Namespace):
    seq_lens = [int(x) for x in args.seq_lens.split(",")]
    all_results = []

    async with aiohttp.ClientSession(timeout=AIOHTTP_TIMEOUT) as session:
        # Verify server is up
        try:
            async with session.get(f"{args.url}/health") as resp:
                if resp.status != 200:
                    # Try /v1/models as fallback health check
                    async with session.get(f"{args.url}/v1/models") as resp2:
                        if resp2.status != 200:
                            logger.error("Server not reachable at %s", args.url)
                            return
        except aiohttp.ClientError as e:
            logger.error("Cannot connect to %s: %s", args.url, e)
            return

        logger.info(
            "Starting sweep: mode=%s, turns=%d, seq_lens=%s, repeats=%d",
            args.mode, args.num_turns, seq_lens, args.repeats,
        )

        for seq_len in seq_lens:
            for repeat in range(1, args.repeats + 1):
                conv_id = f"{args.mode}_s{seq_len}_r{repeat}"
                logger.info(
                    "--- Running: seq_len=%d, repeat=%d/%d ---",
                    seq_len, repeat, args.repeats,
                )

                turn_results = await run_conversation(
                    session=session,
                    url=args.url,
                    model=args.model,
                    num_turns=args.num_turns,
                    prompt_tokens=seq_len,
                    response_tokens=args.response_tokens,
                    conv_id=conv_id,
                )

                for r in turn_results:
                    r["mode"] = args.mode
                    r["seq_len"] = seq_len
                    r["repeat"] = repeat
                all_results.extend(turn_results)

    # Write CSV
    if all_results:
        fieldnames = [
            "mode", "seq_len", "repeat", "conv_id", "turn",
            "prompt_tokens", "cumulative_tokens",
            "ttft_ms", "latency_ms", "output_tokens",
        ]
        # Only include error column if there were errors
        has_errors = any("error" in r for r in all_results)
        if has_errors:
            fieldnames.append("error")

        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_results)

        logger.info("Wrote %d rows to %s", len(all_results), args.output)

        # Print quick summary
        print("\n" + "=" * 70)
        print(f"SWEEP COMPLETE: {args.mode} mode")
        print(f"Results: {args.output}")
        print(f"Total data points: {len(all_results)}")
        print("=" * 70)

        # Per-turn TTFT summary
        from collections import defaultdict
        by_turn: dict[tuple, list] = defaultdict(list)
        for r in all_results:
            if r["ttft_ms"] > 0:
                by_turn[(r["seq_len"], r["turn"])].append(r["ttft_ms"])

        print(f"\n{'seq_len':>8} {'turn':>5} {'ttft_p50':>10} {'ttft_p95':>10} {'n':>4}")
        print("-" * 45)
        for (sl, t), vals in sorted(by_turn.items()):
            vals.sort()
            p50 = vals[len(vals) // 2]
            p95 = vals[int(len(vals) * 0.95)]
            print(f"{sl:>8} {t:>5} {p50:>10.1f} {p95:>10.1f} {len(vals):>4}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Blackwell B200 multi-turn TTFT benchmark sweep"
    )
    parser.add_argument(
        "--url", type=str, default="http://localhost:8000",
        help="vLLM server or proxy URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--model", "-m", type=str, required=True,
        help="Model name as registered in vLLM",
    )
    parser.add_argument(
        "--mode", type=str, choices=["baseline", "optimized"], required=True,
        help="baseline (standard P/D) or optimized (bidirectional)",
    )
    parser.add_argument(
        "--num-turns", type=int, default=8,
        help="Number of turns per conversation (default: 8)",
    )
    parser.add_argument(
        "--seq-lens", type=str, default="128,512,2048",
        help="Comma-separated prompt token counts (default: 128,512,2048)",
    )
    parser.add_argument(
        "--response-tokens", type=int, default=200,
        help="Target response tokens per turn (default: 200)",
    )
    parser.add_argument(
        "--repeats", type=int, default=3,
        help="Repeats per (seq_len) cell (default: 3)",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="results/multiturn_raw.csv",
        help="Output CSV path (default: results/multiturn_raw.csv)",
    )
    args = parser.parse_args()

    asyncio.run(run_sweep(args))


if __name__ == "__main__":
    main()
