#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# RTX Pro 6000 Blackwell — multi-turn + crossover benchmark
#SBATCH -J vllm-bench-blackwell
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:2
#SBATCH -C gpu-rtxpro-blackwell
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

mkdir -p logs
bash scripts/run_benchmark.sh blackwell
