#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# H200 HGX (NVLink) — multi-turn + crossover benchmark
#SBATCH -J vllm-bench-h200
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:H200:2
#SBATCH -C H200
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

mkdir -p logs
bash scripts/run_benchmark.sh h200
