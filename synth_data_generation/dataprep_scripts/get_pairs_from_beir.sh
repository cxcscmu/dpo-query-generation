#!/bin/bash
#SBATCH --job-name=inference-datamodel
#SBATCH --output=logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --partition=preempt
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --gres=gpu:L40S:1
#SBATCH --time=2-00:00:00
#SBATCH --exclude=babel-6-13,babel-14-17,babel-12-5,babel-6-9,babel-13-5,babel-13-13,babel-12-9,babel-7-9,babel-14-37,babel-2-25


eval "$(conda shell.bash hook)"
conda activate vllm

export HF_HOME=/data/datasets/hf_cache
module load cuda-12.4


python dataprep_scripts/get_pairs_from_beir.py $1