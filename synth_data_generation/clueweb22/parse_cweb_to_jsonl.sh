#!/bin/bash
#SBATCH --job-name=parse_cweb
#SBATCH --output=logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --partition=preempt
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --time=2-00:00:00

python parse_cweb_to_jsonl.py $1