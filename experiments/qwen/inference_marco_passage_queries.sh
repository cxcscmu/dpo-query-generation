#!/bin/bash
#SBATCH --job-name=ranker-dpo
#SBATCH --output=logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --partition=preempt
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=100G
#SBATCH --time=2-00:00:00
#SBATCH --exclude=babel-13-13,babel-13-17,babel-14-37,babel-6-9,babel-7-9,babel-3-21,babel-13-25,babel-13-1,babel-14-1,babel-12-9,babel-4-9

export HF_HOME=/data/group_data/cx_group/query_generation_data/hf_cache/
eval "$(conda shell.bash hook)"
conda activate tevatron
module load cuda-12.1
shard=$1

EMBEDDING_OUTPUT_DIR=/data/group_data/cx_group/query_generation_data/temporary_indexes
trained_model_name=Qwen2.5-0.5B-bidirectional-attn-mntp-40M_cweb_sample-random-500K-ranker-dpo-HNS

mkdir -p $EMBEDDING_OUTPUT_DIR/$trained_model_name

for query_split in dev dl19 dl20; do
  python -m tevatron.retriever.driver.encode \
    --output_dir=temp \
    --model_name_or_path /data/user_data/jmcoelho/models/$trained_model_name \
    --bf16 \
    --pooling avg \
    --dataset_cache_dir $HF_HOME \
    --cache_dir $HF_HOME \
    --query_prefix "" \
    --passage_prefix "" \
    --append_eos_token \
    --normalize \
    --encode_is_query \
    --per_device_eval_batch_size 300 \
    --query_max_len 32 \
    --passage_max_len 512 \
    --dataset_name Tevatron/msmarco-passage \
    --dataset_split $query_split \
    --encode_output_path $EMBEDDING_OUTPUT_DIR/$trained_model_name/query-test-marco-passage-$query_split.pkl
done

