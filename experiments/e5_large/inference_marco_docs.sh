#!/bin/bash
#SBATCH --job-name=ranker-dpo
#SBATCH --output=logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --partition=preempt
#SBATCH --gres=gpu:L40S:8
#SBATCH --cpus-per-task=1
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --exclude=babel-13-13,babel-13-17,babel-14-37,babel-6-9,babel-7-9,babel-3-21,babel-13-25,babel-13-1,babel-14-1,babel-12-9,babel-4-9

export HF_HOME=/data/group_data/cx_group/query_generation_data/hf_cache/
eval "$(conda shell.bash hook)"
conda activate tevatron
module load cuda-12.1


EMBEDDING_OUTPUT_DIR=/data/group_data/cx_group/query_generation_data/temporary_indexes/e5_large

echo "Evaluating e5_large on MARCO docs"

mkdir -p $EMBEDDING_OUTPUT_DIR

# for shard in {0..7}; do
#     (
#     CUDA_VISIBLE_DEVICES=$shard python -m tevatron.retriever.driver.encode \
#             --output_dir=temp \
#             --model_name_or_path intfloat/e5-large-unsupervised \
#             --dataset_cache_dir $HF_HOME \
#             --cache_dir $HF_HOME \
#             --query_prefix "query: " \
#             --passage_prefix "passage: " \
#             --pooling avg \
#             --normalize \
#             --per_device_eval_batch_size 300 \
#             --query_max_len 32 \
#             --passage_max_len 512 \
#             --dataset_path "/data/user_data/jmcoelho/datasets/marco/documents/corpus_firstp_2048.jsonl" \
#             --add_markers False \
#             --dataset_number_of_shards 8 \
#             --dataset_shard_index ${shard} \
#             --encode_output_path $EMBEDDING_OUTPUT_DIR/corpus.marco-documents.${shard}.pkl
#     ) &
#     done
# wait


CUDA_VISIBLE_DEVICES=0 python -m tevatron.retriever.driver.encode \
    --output_dir=temp \
    --model_name_or_path intfloat/e5-large-unsupervised \
    --pooling avg \
    --dataset_cache_dir $HF_HOME \
    --cache_dir $HF_HOME \
    --normalize \
    --query_prefix "query: " \
    --passage_prefix "passage: " \
    --encode_is_query \
    --per_device_eval_batch_size 300 \
    --query_max_len 32 \
    --passage_max_len 512 \
    --dataset_path "/data/user_data/jmcoelho/datasets/marco/documents/dev.query.jsonl" \
    --encode_output_path $EMBEDDING_OUTPUT_DIR/query-test-marco-documents.pkl


set -f && CUDA_VISIBLE_DEVICES=0 python -m tevatron.retriever.driver.search \
    --query_reps $EMBEDDING_OUTPUT_DIR/query-test-marco-documents.pkl \
    --passage_reps $EMBEDDING_OUTPUT_DIR/corpus.marco-documents.*.pkl \
    --depth 100 \
    --batch_size 128 \
    --save_text \
    --save_ranking_to $EMBEDDING_OUTPUT_DIR/run.marco.doc.dev.txt


python src/tevatron/utils/format/convert_result_to_trec.py \
    --input $EMBEDDING_OUTPUT_DIR/run.marco.doc.dev.txt \
    --output $EMBEDDING_OUTPUT_DIR/run.marco.doc.dev.trec


qrels=./qrels/marco.docs.dev.qrel.tsv
trec_run=$EMBEDDING_OUTPUT_DIR/run.marco.doc.dev.trec

python scripts/eval_trec.py $qrels $trec_run
python scripts/eval_trec.py -m mrr_cut.100 $qrels $trec_run





