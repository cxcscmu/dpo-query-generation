#!/bin/bash
#SBATCH --job-name=ranker-dpo
#SBATCH --output=logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --partition=general
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=60G
#SBATCH --time=2-00:00:00
#SBATCH --exclude=babel-13-13,babel-13-17,babel-14-37,babel-6-9,babel-7-9,babel-3-21,babel-13-25,babel-13-1,babel-14-1,babel-12-9,babel-4-9

export HF_HOME=/data/group_data/cx_group/query_generation_data/hf_cache/
eval "$(conda shell.bash hook)"
conda activate tevatron
module load cuda-12.1
shard=$1

# 'cqadupstack-android'
# 'cqadupstack-english'
# 'cqadupstack-gaming'
# 'cqadupstack-gis'
# 'cqadupstack-mathematica'
# 'cqadupstack-physics'
# 'cqadupstack-programmers'
# 'cqadupstack-stats'
# 'cqadupstack-tex'
# 'cqadupstack-unix'
# 'cqadupstack-webmasters'
# 'cqadupstack-wordpress'

all_data=(
    'arguana'
    'climate-fever'
    'dbpedia-entity'
    'fever'
    'fiqa'
    'hotpotqa'
    'nfcorpus'
    'quora'
    'scidocs'
    'scifact'
    'trec-covid'
    'webis-touche2020'
    'nq'
)

for test_data in "${all_data[@]}"; do

  EMBEDDING_OUTPUT_DIR=/data/group_data/cx_group/query_generation_data/temporary_indexes
  #trained_model_name=Qwen2.5-1.5B-bidirectional-attn-mntp-full_sample-ranker-dpo-scale-HNS
  trained_model_name=Qwen2.5-1.5B-bidirectional-attn-mntp-750k_sample-gpt_dpo_scale-HNS

  echo $test_data
  mkdir -p $EMBEDDING_OUTPUT_DIR/$trained_model_name

  python -m tevatron.retriever.driver.encode \
    --output_dir=temp \
    --model_name_or_path /data/user_data/jmcoelho/models/$trained_model_name \
    --bf16 \
    --dataset_cache_dir $HF_HOME \
    --cache_dir $HF_HOME \
    --pooling avg \
    --query_prefix "" \
    --passage_prefix "" \
    --append_eos_token \
    --normalize \
    --per_device_eval_batch_size 300 \
    --query_max_len 32 \
    --passage_max_len 512 \
    --dataset_name Tevatron/beir-corpus \
    --dataset_config $test_data \
    --encode_output_path $EMBEDDING_OUTPUT_DIR/$trained_model_name/corpus.$test_data.${shard}.pkl \
    --add_markers True \
    --dataset_number_of_shards 8 \
    --dataset_shard_index ${shard}


    echo "################"
done