#!/bin/bash

#SBATCH --job-name=ranker-dpo
#SBATCH --output=logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --partition=preempt
#SBATCH --cpus-per-task=12
#SBATCH --mem=400G
#SBATCH --gres=gpu:L40S:8
#SBATCH --time=2-00:00:00
#SBATCH --exclude=babel-13-13,babel-14-37,babel-6-9,babel-7-9,babel-3-21,babel-13-25,babel-13-1,babel-14-1,babel-12-9

eval "$(conda shell.bash hook)"
conda activate tevatron

model_output_name=Qwen2.5-0.5B-bidirectional-attn-mntp-40M_cweb_sample-random-1M-gpt-dpo-HNS-gecko/checkpoint-729
pooling=avg
echo "Using model $model_output_name to encode MARCO corpus with $pooling pooling"

EMBEDDING_OUTPUT_DIR=/data/group_data/cx_group/query_generation_data/temporary_indexes/

mkdir -p $EMBEDDING_OUTPUT_DIR/$model_output_name/

for shard in {0..7}; do
  (
  EMBEDDING_OUTPUT_FILE=$EMBEDDING_OUTPUT_DIR/$model_output_name/corpus.${shard}.pkl

  if [ -f "$EMBEDDING_OUTPUT_FILE" ]; then
    echo "File $EMBEDDING_OUTPUT_FILE already exists. Skipping shard $shard."
  else
    echo "Encoding shard $shard..."

    CUDA_VISIBLE_DEVICES=$shard python -m tevatron.retriever.driver.encode \
      --output_dir=temp \
      --model_name_or_path /data/user_data/jmcoelho/models/$model_output_name/ \
      --dataset_cache_dir /data/datasets/hf_cache \
      --cache_dir /data/datasets/hf_cache \
      --query_prefix "" \
      --passage_prefix "" \
      --bf16 \
      --pooling $pooling \
      --append_eos_token \
      --normalize \
      --per_device_eval_batch_size 300 \
      --query_max_len 32 \
      --passage_max_len 512 \
      --dataset_path "/data/user_data/jmcoelho/datasets/marco/documents/corpus_firstp_2048.jsonl" \
      --add_markers True \
      --dataset_number_of_shards 8 \
      --dataset_shard_index ${shard} \
      --encode_output_path $EMBEDDING_OUTPUT_FILE
  fi
  ) &
done

wait

echo "Using model $model_output_name to encode MARCO queries with $pooling pooling"


CUDA_VISIBLE_DEVICES=0 python -m tevatron.retriever.driver.encode \
  --output_dir=temp \
  --model_name_or_path /data/user_data/jmcoelho/models/$model_output_name/ \
  --dataset_cache_dir /data/datasets/hf_cache \
  --cache_dir /data/datasets/hf_cache \
  --query_prefix "" \
  --passage_prefix "" \
  --bf16 \
  --pooling $pooling \
  --append_eos_token \
  --normalize \
  --encode_is_query \
  --per_device_eval_batch_size 150 \
  --query_max_len 32 \
  --passage_max_len 512 \
  --dataset_path "/data/user_data/jmcoelho/datasets/marco/documents/dev.query.jsonl" \
  --encode_output_path $EMBEDDING_OUTPUT_DIR/$model_output_name/query-marco-dev.pkl

set -f && CUDA_VISIBLE_DEVICES=0 python -m tevatron.retriever.driver.search \
    --query_reps $EMBEDDING_OUTPUT_DIR/$model_output_name/query-marco-dev.pkl \
    --passage_reps $EMBEDDING_OUTPUT_DIR/$model_output_name/corpus*.pkl \
    --depth 100 \
    --batch_size 128 \
    --save_text \
    --save_ranking_to $EMBEDDING_OUTPUT_DIR/$model_output_name/run.dev.txt


python src/tevatron/utils/format/convert_result_to_trec.py \
    --input $EMBEDDING_OUTPUT_DIR/$model_output_name/run.dev.txt \
    --output $EMBEDDING_OUTPUT_DIR/$model_output_name/run.dev.trec


qrels=./qrels/marco.docs.dev.qrel.tsv
trec_run=$EMBEDDING_OUTPUT_DIR/$model_output_name/run.dev.trec

python scripts/eval_trec.py $qrels $trec_run
python scripts/eval_trec.py -m mrr_cut.100 $qrels $trec_run

