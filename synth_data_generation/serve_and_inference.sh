#!/bin/bash
#SBATCH --job-name=qwen-retriever-train
#SBATCH --output=logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --partition=preempt
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --gres=gpu:L40S:1
#SBATCH --time=2-00:00:00
#SBATCH --exclude=babel-13-17,babel-14-13,babel-13-1,babel-4-9,babel-13-29,babel-3-17,babel-3-13,babel-8-13,babel-6-13,babel-14-17,babel-12-5,babel-6-9,babel-13-5,babel-13-13,babel-12-9,babel-7-9,babel-14-37,babel-2-25


eval "$(conda shell.bash hook)"
conda activate vllm

export HF_HOME=/data/group_data/cx_group/query_generation_data/hf_cache/
module load cuda-12.4
export NCCL_P2P_DISABLE=1

mkdir -p /tmp/$1/.outlines
export OUTLINES_CACHE_DIR=/tmp/$1/.outlines

df -h /tmp

model=/data/models/huggingface/meta-llama/Meta-Llama-3-8B-Instruct
#lora=/home/jmcoelho/query_generator_sft/output/qg-llama-3
#lora="/data/user_data/jmcoelho/models/query_generators/dpo_ranker_random_pairs"
lora="/data/user_data/jmcoelho/models/query_generators/dpo_gpt_pairs"
config=query_generation_en_config.json
start_doc=clueweb22-en0010-46-16789 
port_offset=$1
shards=32

set +x

nohup python -m vllm.entrypoints.openai.api_server  --model $model  --enable-lora  --lora-modules qg-lora=$lora  --dtype auto  --api-key token-abc123  --port $((8000 + $port_offset)) &> /dev/null & #&> server_log_${port_offset}.txt &
sleep 120
python query_generation.py --config config/$config  --openai-api-key token-abc123 --openai-base-url http://127.0.0.1:$((8000 + $port_offset))/v1  --starting_from $start_doc  --no_format_instructions  --shard_id $port_offset  --num_shards $shards
