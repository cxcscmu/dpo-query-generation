#!/bin/bash

#SBATCH --job-name=ranker-dpo
#SBATCH --output=logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --partition=general
#SBATCH --cpus-per-task=12
#SBATCH --mem=400G
#SBATCH --gres=gpu:L40S:8
#SBATCH --time=2-00:00:00
#SBATCH --exclude=babel-13-13,babel-14-37,babel-6-9,babel-7-9,babel-3-21,babel-13-25,babel-13-1,babel-14-1,babel-12-9


eval "$(conda shell.bash hook)"
conda activate tevatron

export HF_HOME=/data/group_data/cx_group/query_generation_data/hf_cache/

module load cuda-12.4

DOC_POOL=40M_cweb_sample
SELECTION="random"
GENERATOR=base-generator

CONSISTENCY_PARSING="True"

## Mine negatives for the new queries.
#trained_model_name=Qwen2.5-0.5B-bidirectional-attn-avg-pool-mntp-minicpmembed-10k-warmup
trained_model_name=Qwen2.5-0.5B-bidirectional-attn-avg-pool-mntp-finetune-ep1-1
#trained_model_name=Qwen2.5-0.5B-bidirectional-attn-mntp

pooling=avg
echo "Using model $trained_model_name to encode MARCO train queries with $pooling pooling"

#EMBEDDING_OUTPUT_DIR=/data/user_data/jmcoelho/embeddings/marco_docs/
EMBEDDING_OUTPUT_DIR=/data/group_data/cx_group/query_generation_data/temporary_indexes/
mkdir $EMBEDDING_OUTPUT_DIR/$trained_model_name


Hf_DATASET_OUTPATH="/data/user_data/jmcoelho/datasets/$DOC_POOL/$SELECTION/$GENERATOR/$trained_model_name"
mkdir -p $Hf_DATASET_OUTPATH


if [ ! "$(ls -A "$Hf_DATASET_OUTPATH" 2>/dev/null)" ]; then
  echo "Dataset does not exist. Building."

  
  
  Q_PER_DOC=1
  IN_QUERIES="/data/group_data/cx_group/query_generation_data/paper_release_data/$DOC_POOL/selections/$GENERATOR/$SELECTION/generated_queries/query_generator_llama.jsonl"
  cat /data/group_data/cx_group/query_generation_data/paper_release_data/$DOC_POOL/selections/$GENERATOR/$SELECTION/generated_queries/query_generator_llama.jsonl* > $IN_QUERIES
  
  OUT_QUERIES="/data/group_data/cx_group/query_generation_data/paper_release_data/$DOC_POOL/selections/$GENERATOR/$SELECTION/generated_queries/processed.jsonl"

  

  OUTPUT_FILE=$EMBEDDING_OUTPUT_DIR/$trained_model_name/query-gen-$DOC_POOL.$GENERATOR.$SELECTION.pkl
  OUTPUT_FILE_RUN=$EMBEDDING_OUTPUT_DIR/$trained_model_name/run.gen.$DOC_POOL.$GENERATOR.$SELECTION.txt 

  NEGATIVE_POOL=/data/group_data/cx_group/query_generation_data/paper_release_data/minicpm_cweb_sample/minicpm_pool.jsonl

  python scripts/merge_generated_queries.py $Q_PER_DOC $IN_QUERIES $OUT_QUERIES

  if [ -f "$OUTPUT_FILE" ]; then
    echo "File $OUTPUT_FILE already exists. Skipping encoding."
  else
    echo "Encoding train queries..."

    CUDA_VISIBLE_DEVICES=0 python -m tevatron.retriever.driver.encode \
      --output_dir=temp \
      --model_name_or_path /data/user_data/jmcoelho/models/$trained_model_name/ \
      --dataset_cache_dir /data/datasets/hf_cache \
      --cache_dir /data/datasets/hf_cache \
      --query_prefix "" \
      --passage_prefix "" \
      --bf16 \
      --pooling $pooling \
      --append_eos_token \
      --normalize \
      --encode_is_query \
      --per_device_eval_batch_size 300 \
      --dataset_path $OUT_QUERIES \
      --query_max_len 32 \
      --passage_max_len 512 \
      --encode_output_path $OUTPUT_FILE
  fi

  echo "Encoding train corpus..."

  for shard in {0..7}; do
    (
    EMBEDDING_OUTPUT_FILE=$EMBEDDING_OUTPUT_DIR/$trained_model_name/corpus.$DOC_POOL.$SELECTION.${shard}_temp.pkl

    if [ -f "$EMBEDDING_OUTPUT_FILE" ]; then
      echo "File $EMBEDDING_OUTPUT_FILE already exists. Skipping shard $shard."
    else
      echo "Encoding shard $shard..."

      CUDA_VISIBLE_DEVICES=$shard python -m tevatron.retriever.driver.encode \
        --output_dir=temp \
        --model_name_or_path /data/user_data/jmcoelho/models/$trained_model_name/ \
        --dataset_cache_dir $HF_HOME \
        --cache_dir $HF_HOME \
        --query_prefix "" \
        --passage_prefix "" \
        --bf16 \
        --pooling $pooling \
        --append_eos_token \
        --normalize \
        --per_device_eval_batch_size 600 \
        --query_max_len 32 \
        --passage_max_len 512 \
        --dataset_path $NEGATIVE_POOL \
        --add_markers True \
        --dataset_number_of_shards 8 \
        --dataset_shard_index ${shard} \
        --encode_output_path $EMBEDDING_OUTPUT_FILE
    fi
    ) &
  done

  wait


  set -f && CUDA_VISIBLE_DEVICES=0 python -m tevatron.retriever.driver.search \
      --query_reps $OUTPUT_FILE \
      --passage_reps $EMBEDDING_OUTPUT_DIR/$trained_model_name/corpus.$DOC_POOL.$SELECTION.*.pkl \
      --depth 100 \
      --batch_size 128 \
      --save_text \
      --save_ranking_to $OUTPUT_FILE_RUN
      


  python scripts/merge_generated_queries_after_hns_nomic.py $OUTPUT_FILE_RUN $OUT_QUERIES $Hf_DATASET_OUTPATH $CONSISTENCY_PARSING $NEGATIVE_POOL
fi

export NCCL_P2P_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

trained_model_name=Qwen2.5-0.5B-bidirectional-attn-mntp
group_size=6
port=$((RANDOM % (23000 - 20000 + 1) + 20000))


model_output_name=$trained_model_name-$DOC_POOL-$SELECTION-$GENERATOR-HNS

deepspeed --include localhost:0,1,2,3,4,5,6,7 --master_port $port --module tevatron.retriever.driver.train \
  --deepspeed deepspeed/ds_zero3_config.json \
  --dataset_cache_dir /data/datasets/hf_cache \
  --cache_dir /data/datasets/hf_cache \
  --output_dir /data/user_data/jmcoelho/models/$model_output_name \
  --model_name_or_path "/data/user_data/jmcoelho/models/$trained_model_name" \
  --dataset_name $Hf_DATASET_OUTPATH \
  --save_steps 20000000 \
  --bf16 \
  --pooling $pooling \
  --gradient_checkpointing \
  --append_eos_token \
  --normalize \
  --temperature 0.01 \
  --per_device_train_batch_size 30 \
  --train_group_size $group_size \
  --learning_rate 1e-4 \
  --query_max_len 32 \
  --passage_max_len 512 \
  --num_train_epochs 1 \
  --logging_steps 1 \
  --overwrite_output_dir \
  --gradient_accumulation_steps 2 \
  --report_to wandb \
  --run_name $model_output_name

## Inference

echo "Using model $model_output_name to encode MARCO corpus with $pooling pooling"

EMBEDDING_OUTPUT_DIR=/data/group_data/cx_group/query_generation_data/temporary_indexes/
mkdir $EMBEDDING_OUTPUT_DIR/$trained_model_name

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