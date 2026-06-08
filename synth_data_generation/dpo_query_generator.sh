#!/bin/bash
#SBATCH --job-name=dpo_generator
#SBATCH --output=logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --partition=general
#SBATCH --cpus-per-task=12
#SBATCH --mem=400G
#SBATCH --gres=gpu:L40S:8
#SBATCH --time=2-00:00:00
#SBATCH --exclude=babel-3-5,babel-6-13,babel-14-17,babel-12-5,babel-6-9,babel-13-5,babel-13-13,babel-12-9,babel-7-9,babel-13-29


eval "$(conda shell.bash hook)"
conda activate vllm

export HF_HOME=/data/datasets/hf_cache
module load cuda-12.4
export NCCL_P2P_DISABLE=1

deepspeed --include localhost:0,1,2,3,4,5,6,7 dpo_query_generator.py