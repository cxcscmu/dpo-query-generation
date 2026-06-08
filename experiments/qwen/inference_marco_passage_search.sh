#!/bin/bash
#SBATCH --job-name=ranker-dpo
#SBATCH --output=logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --partition=general
#SBATCH --gres=gpu:L40S:8
#SBATCH --cpus-per-task=1
#SBATCH --mem=300G
#SBATCH --time=2-00:00:00
#SBATCH --exclude=babel-13-13,babel-13-17,babel-14-37,babel-6-9,babel-7-9,babel-3-21,babel-13-25,babel-13-1,babel-14-1,babel-12-9,babel-4-9

export HF_HOME=/data/group_data/cx_group/query_generation_data/hf_cache/


module load cuda-12.1


EMBEDDING_OUTPUT_DIR=/data/group_data/cx_group/query_generation_data/temporary_indexes
trained_model_name=Qwen2.5-0.5B-bidirectional-attn-mntp-40M_cweb_sample-random-500K-ranker-dpo-HNS

for query_split in dev dl19 dl20; do
    echo $query_split
    eval "$(conda shell.bash hook)"
    conda activate tevatron

    set -f && OMP_NUM_THREADS=24 python -m tevatron.retriever.driver.search \
        --query_reps $EMBEDDING_OUTPUT_DIR/$trained_model_name/query-test-marco-passage-$query_split.pkl \
        --passage_reps $EMBEDDING_OUTPUT_DIR/$trained_model_name/corpus.marco-passage.*.pkl \
        --depth 100 \
        --batch_size 128 \
        --save_text \
        --save_ranking_to $EMBEDDING_OUTPUT_DIR/$trained_model_name/run.marco-passage-$query_split.txt


    python src/tevatron/utils/format/convert_result_to_trec.py \
        --input $EMBEDDING_OUTPUT_DIR/$trained_model_name/run.marco-passage-$query_split.txt \
        --output $EMBEDDING_OUTPUT_DIR/$trained_model_name/run.marco-passage-$query_split.trec

    rm $EMBEDDING_OUTPUT_DIR/$trained_model_name/run.marco-passage-$query_split.txt

    eval "$(conda shell.bash hook)"
    conda activate pyserini

    if [ "$query_split" == "dev" ]; then
        qrel_file="msmarco-passage-dev-subset"
    elif [ "$query_split" == "dl19" ]; then
        qrel_file="dl19-passage"
    elif [ "$query_split" == "dl20" ]; then
        qrel_file="dl20-passage"
    fi

    python -m pyserini.eval.trec_eval -c -mndcg_cut.10 $qrel_file $EMBEDDING_OUTPUT_DIR/$trained_model_name/run.marco-passage-$query_split.trec

done