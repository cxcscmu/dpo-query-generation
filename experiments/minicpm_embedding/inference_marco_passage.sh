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
conda activate minicpmembed
module load cuda-12.1


EMBEDDING_OUTPUT_DIR=/data/group_data/cx_group/query_generation_data/temporary_indexes/minicpm-embedding-unsupervised
PATH_TO_MINICPM=/data/group_data/cx_group/query_generation_data/temporary_models/minicpm-embedding-unsup
echo "Evaluating minicpm on MARCO passage"

mkdir -p $EMBEDDING_OUTPUT_DIR

for shard in {0..7}; do
    (
    
    EMBEDDING_OUTPUT_FILE=$EMBEDDING_OUTPUT_DIR/corpus.marco-passage.${shard}.pkl

    if [ -f "$EMBEDDING_OUTPUT_FILE" ]; then
        echo "File $EMBEDDING_OUTPUT_FILE already exists. Skipping shard $shard."
    else
        echo "Encoding shard $shard ..."

        CUDA_VISIBLE_DEVICES=$shard python -m tevatron.retriever.driver.encode \
                --output_dir=temp \
                --bf16 \
                --model_name_or_path $PATH_TO_MINICPM \
                --dataset_cache_dir $HF_HOME \
                --cache_dir $HF_HOME \
                --query_prefix "Query: " \
                --passage_prefix "" \
                --pooling avg \
                --normalize \
                --per_device_eval_batch_size 300 \
                --query_max_len 32 \
                --passage_max_len 512 \
                --dataset_name Tevatron/msmarco-passage-corpus \
                --add_markers False \
                --dataset_number_of_shards 8 \
                --dataset_shard_index ${shard} \
                --encode_output_path $EMBEDDING_OUTPUT_FILE
    fi
    ) &
    done
wait


for query_split in dev dl19 dl20; do
  CUDA_VISIBLE_DEVICES=0 python -m tevatron.retriever.driver.encode \
    --output_dir=temp \
    --model_name_or_path $PATH_TO_MINICPM \
    --bf16 \
    --pooling avg \
    --normalize \
    --dataset_cache_dir $HF_HOME \
    --cache_dir $HF_HOME \
    --query_prefix "Query: " \
    --passage_prefix "" \
    --encode_is_query \
    --per_device_eval_batch_size 300 \
    --query_max_len 32 \
    --passage_max_len 512 \
    --dataset_name Tevatron/msmarco-passage \
    --dataset_split $query_split \
    --encode_output_path $EMBEDDING_OUTPUT_DIR/query-test-marco-passage-$query_split.pkl
done

for query_split in dev dl19 dl20; do
    echo $query_split
    eval "$(conda shell.bash hook)"
    conda activate tevatron

    set -f && OMP_NUM_THREADS=24 python -m tevatron.retriever.driver.search \
        --query_reps $EMBEDDING_OUTPUT_DIR/query-test-marco-passage-$query_split.pkl \
        --passage_reps $EMBEDDING_OUTPUT_DIR/corpus.marco-passage.*.pkl \
        --depth 100 \
        --batch_size 128 \
        --save_text \
        --save_ranking_to $EMBEDDING_OUTPUT_DIR/run.marco-passage-$query_split.txt


    python src/tevatron/utils/format/convert_result_to_trec.py \
        --input $EMBEDDING_OUTPUT_DIR/run.marco-passage-$query_split.txt \
        --output $EMBEDDING_OUTPUT_DIR/run.marco-passage-$query_split.trec

    rm $EMBEDDING_OUTPUT_DIR/run.marco-passage-$query_split.txt

    eval "$(conda shell.bash hook)"
    conda activate pyserini

    if [ "$query_split" == "dev" ]; then
        qrel_file="msmarco-passage-dev-subset"
    elif [ "$query_split" == "dl19" ]; then
        qrel_file="dl19-passage"
    elif [ "$query_split" == "dl20" ]; then
        qrel_file="dl20-passage"
    fi

    python -m pyserini.eval.trec_eval -c -mndcg_cut.10 $qrel_file $EMBEDDING_OUTPUT_DIR/run.marco-passage-$query_split.trec

done
