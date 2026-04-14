#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Analyze Blackwell B200 benchmark results and produce figures.

Reads CSVs from the results/ directory and generates:
  - Figure 1: TTFT vs turn number (baseline vs optimized, per seq length)
  - Figure 2: Prefill latency vs turn number (same layout)
  - Figure 3: NVLink transfer vs recompute crossover chart

Usage:
  python scripts/analyze_results.py \
      --baseline results/baseline_raw.csv \
      --optimized results/optimized_raw.csv \
      --crossover results/crossover.csv \
      --output-dir results/figures
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_and_validate(path: str, required_cols: list[str]) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"WARNING: {path} not found, skipping")
        return pd.DataFrame()
    df = pd.read_csv(path)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"WARNING: {path} missing columns: {missing}")
        return pd.DataFrame()
    return df


def plot_ttft_vs_turn(baseline: pd.DataFrame, optimized: pd.DataFrame, output_dir: str):
    """Figure 1: TTFT vs turn number, baseline vs optimized."""
    seq_lens = sorted(set(baseline["seq_len"].unique()) | set(optimized["seq_len"].unique()))
    if not seq_lens:
        print("No seq_len data for TTFT plot")
        return

    fig, axes = plt.subplots(1, len(seq_lens), figsize=(5 * len(seq_lens), 4), sharey=True)
    if len(seq_lens) == 1:
        axes = [axes]

    for ax, sl in zip(axes, seq_lens):
        for df, label, color, marker in [
            (baseline, "Baseline (no bidir)", "#d62728", "o"),
            (optimized, "Optimized (bidir)", "#2ca02c", "s"),
        ]:
            sub = df[df["seq_len"] == sl]
            if sub.empty:
                continue
            grouped = sub.groupby("turn")["ttft_ms"].agg(["median", lambda x: np.percentile(x, 95)])
            grouped.columns = ["p50", "p95"]
            grouped = grouped.reset_index()

            ax.plot(grouped["turn"], grouped["p50"], color=color, marker=marker,
                    label=f"{label} (p50)", linewidth=2, markersize=5)
            ax.fill_between(grouped["turn"], grouped["p50"], grouped["p95"],
                            alpha=0.15, color=color)

        ax.set_title(f"Prompt = {sl} tokens", fontsize=12)
        ax.set_xlabel("Turn number")
        ax.set_xticks(range(1, 9))
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("TTFT (ms)")
    axes[0].legend(fontsize=8, loc="upper left")

    fig.suptitle("TTFT vs Turn Number — Blackwell B200", fontsize=14, fontweight="bold")
    fig.tight_layout()

    path = os.path.join(output_dir, "ttft_vs_turn.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved {path}")
    plt.close(fig)


def plot_latency_vs_turn(baseline: pd.DataFrame, optimized: pd.DataFrame, output_dir: str):
    """Figure 2: Total request latency vs turn number."""
    seq_lens = sorted(set(baseline["seq_len"].unique()) | set(optimized["seq_len"].unique()))
    if not seq_lens:
        return

    fig, axes = plt.subplots(1, len(seq_lens), figsize=(5 * len(seq_lens), 4), sharey=True)
    if len(seq_lens) == 1:
        axes = [axes]

    for ax, sl in zip(axes, seq_lens):
        for df, label, color, marker in [
            (baseline, "Baseline", "#d62728", "o"),
            (optimized, "Optimized", "#2ca02c", "s"),
        ]:
            sub = df[df["seq_len"] == sl]
            if sub.empty:
                continue
            grouped = sub.groupby("turn")["latency_ms"].median().reset_index()
            ax.plot(grouped["turn"], grouped["latency_ms"], color=color,
                    marker=marker, label=label, linewidth=2, markersize=5)

        ax.set_title(f"Prompt = {sl} tokens", fontsize=12)
        ax.set_xlabel("Turn number")
        ax.set_xticks(range(1, 9))
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Request latency (ms)")
    axes[0].legend(fontsize=8)

    fig.suptitle("Request Latency vs Turn — Blackwell B200", fontsize=14, fontweight="bold")
    fig.tight_layout()

    path = os.path.join(output_dir, "latency_vs_turn.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved {path}")
    plt.close(fig)


def plot_crossover(crossover: pd.DataFrame, output_dir: str):
    """Figure 3: NVLink transfer time vs recompute time vs response length."""
    if crossover.empty:
        print("No crossover data")
        return

    fig, ax1 = plt.subplots(figsize=(8, 5))

    R = crossover["R"]
    ax1.plot(R, crossover["t_recompute_ms_p50"], "o-", color="#d62728",
             label="Recompute (prefill)", linewidth=2, markersize=6)
    ax1.plot(R, crossover["t_transfer_ms_p50"], "s-", color="#1f77b4",
             label="NVLink transfer", linewidth=2, markersize=6)

    # Shaded regions for p50-p95 range
    ax1.fill_between(R, crossover["t_recompute_ms_p50"], crossover["t_recompute_ms_p95"],
                      alpha=0.1, color="#d62728")
    ax1.fill_between(R, crossover["t_transfer_ms_p50"], crossover["t_transfer_ms_p95"],
                      alpha=0.1, color="#1f77b4")

    # Find and mark crossover point
    for i in range(1, len(crossover)):
        prev = crossover.iloc[i - 1]
        curr = crossover.iloc[i]
        d1 = prev["t_transfer_ms_p50"] - prev["t_recompute_ms_p50"]
        d2 = curr["t_transfer_ms_p50"] - curr["t_recompute_ms_p50"]
        if d1 * d2 < 0:
            R1, R2 = prev["R"], curr["R"]
            crossover_R = R1 + (R2 - R1) * (-d1) / (d2 - d1)
            # Interpolate time at crossover
            t1 = prev["t_recompute_ms_p50"]
            t2 = curr["t_recompute_ms_p50"]
            crossover_t = t1 + (t2 - t1) * (crossover_R - R1) / (R2 - R1)
            ax1.axvline(x=crossover_R, color="gray", linestyle="--", alpha=0.7)
            ax1.annotate(
                f"R* ≈ {crossover_R:.0f} tokens",
                xy=(crossover_R, crossover_t),
                xytext=(crossover_R * 1.3, crossover_t * 1.5),
                fontsize=10,
                arrowprops=dict(arrowstyle="->", color="gray"),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"),
            )
            break

    ax1.set_xlabel("Response length (tokens)", fontsize=12)
    ax1.set_ylabel("Time (ms)", fontsize=12)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, which="both")

    # Secondary axis: KV data size
    ax2 = ax1.twiny()
    kv_per_token_kb = 32 * 8 * 128 * 2 * 2 / 1024  # 128 KB
    ax2.set_xlim([r * kv_per_token_kb / 1024 for r in ax1.get_xlim()])
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("KV cache size (MB)", fontsize=10, color="gray")
    ax2.tick_params(axis="x", labelcolor="gray")

    fig.suptitle(
        "NVLink Transfer vs Recompute — Blackwell B200\n"
        "Llama-3-8B, FP16 KV cache",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()

    path = os.path.join(output_dir, "crossover.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved {path}")
    plt.close(fig)


def print_summary_table(baseline: pd.DataFrame, optimized: pd.DataFrame):
    """Print a markdown-ready results table."""
    seq_lens = sorted(set(baseline["seq_len"].unique()) | set(optimized["seq_len"].unique()))

    print("\n## Results Table\n")
    print("| Seq Len | Turn | Baseline TTFT p50 (ms) | Optimized TTFT p50 (ms) | Speedup |")
    print("|---------|------|------------------------|-------------------------|---------|")

    for sl in seq_lens:
        for turn in range(1, 9):
            b_sub = baseline[(baseline["seq_len"] == sl) & (baseline["turn"] == turn)]
            o_sub = optimized[(optimized["seq_len"] == sl) & (optimized["turn"] == turn)]

            b_p50 = b_sub["ttft_ms"].median() if not b_sub.empty else float("nan")
            o_p50 = o_sub["ttft_ms"].median() if not o_sub.empty else float("nan")

            if b_p50 > 0 and o_p50 > 0:
                speedup = f"{b_p50 / o_p50:.2f}x"
            else:
                speedup = "N/A"

            print(f"| {sl:>7} | {turn:>4} | {b_p50:>22.1f} | {o_p50:>23.1f} | {speedup:>7} |")


def main():
    parser = argparse.ArgumentParser(description="Analyze B200 benchmark results")
    parser.add_argument("--baseline", type=str, default="results/baseline_raw.csv")
    parser.add_argument("--optimized", type=str, default="results/optimized_raw.csv")
    parser.add_argument("--crossover", type=str, default="results/crossover.csv")
    parser.add_argument("--output-dir", type=str, default="results/figures")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    multiturn_cols = ["mode", "seq_len", "turn", "ttft_ms", "latency_ms"]
    crossover_cols = ["R", "t_recompute_ms_p50", "t_transfer_ms_p50"]

    baseline = load_and_validate(args.baseline, multiturn_cols)
    optimized = load_and_validate(args.optimized, multiturn_cols)
    crossover = load_and_validate(args.crossover, crossover_cols)

    if not baseline.empty and not optimized.empty:
        plot_ttft_vs_turn(baseline, optimized, args.output_dir)
        plot_latency_vs_turn(baseline, optimized, args.output_dir)
        print_summary_table(baseline, optimized)
    else:
        print("Skipping multi-turn plots (missing baseline or optimized CSV)")

    if not crossover.empty:
        plot_crossover(crossover, args.output_dir)
    else:
        print("Skipping crossover plot (missing crossover CSV)")

    print(f"\nAll figures saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
