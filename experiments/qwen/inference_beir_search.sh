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

eval "$(conda shell.bash hook)"
conda activate tevatron
module load cuda-12.1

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
  trained_model_name=Qwen2.5-1.5B-bidirectional-attn-mntp-beir_cweb_sample-ranker-dpo-scale-HNS

  echo $test_data
  set -f && OMP_NUM_THREADS=24 python -m tevatron.retriever.driver.search \
      --query_reps $EMBEDDING_OUTPUT_DIR/$trained_model_name/query-test-$test_data.pkl \
      --passage_reps $EMBEDDING_OUTPUT_DIR/$trained_model_name/corpus.$test_data.*.pkl \
      --depth 100 \
      --batch_size 128 \
      --save_text \
      --save_ranking_to $EMBEDDING_OUTPUT_DIR/$trained_model_name/run.$test_data.txt
  
  python src/tevatron/utils/format/convert_result_to_trec.py \
    --input $EMBEDDING_OUTPUT_DIR/$trained_model_name/run.$test_data.txt \
    --output $EMBEDDING_OUTPUT_DIR/$trained_model_name/run.$test_data.trec \
    --remove_query
  rm $EMBEDDING_OUTPUT_DIR/$trained_model_name/run.$test_data.txt
  echo "################"
done


eval "$(conda shell.bash hook)"

conda activate pyserini
for test_data in "${all_data[@]}"; do
  echo $test_data
  python -m pyserini.eval.trec_eval -c -mrecall.100 -mndcg_cut.10 beir-v1.0.0-${test_data}-test $EMBEDDING_OUTPUT_DIR/$trained_model_name/run.$test_data.trec
  echo "################"
done