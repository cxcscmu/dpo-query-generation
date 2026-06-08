import json
from tqdm import tqdm
import random
from datasets import Dataset, concatenate_datasets
import sys
from datasets import load_dataset


random.seed(17121998)

CONSISTENCY_PARSING = "True"

QUERIES_PATH = "/data/user_data/jmcoelho/datasets/llama_generator/beir_sample/all_corpus_sample/processed.jsonl"

DATASETS = [
    "arguana",
    "climate-fever",
    "dbpedia-entity",
    "fever",
    "fiqa",
    "hotpotqa",
    "nfcorpus",
    "quora",
    "scidocs",
    "scifact",
    "trec-covid",
    "webis-touche2020",
    "nq",
]

if CONSISTENCY_PARSING:
    print("running in consistency parsing mode")

else:
    print("running in non-consistency parsing mode")

corpus_map = {}

with open(QUERIES_PATH, "r", encoding="utf-8") as f:
    for line in f:
        entry = json.loads(line.strip())

        doc_a_id = entry["positive_id"]

        corpus_name = doc_a_id.split("_")[0]
        assert corpus_name in DATASETS

        if corpus_name not in corpus_map:
            corpus_map[corpus_name] = []

        entry["positive_id"] = entry["positive_id"].replace(f"{corpus_name}_", "")
        corpus_map[corpus_name].append(entry)

all_datasets = []

global_id = 0

for beir_dataset in DATASETS:
    print("Processing dataset: ", beir_dataset)

    negs = {}
    with open(
        f"/data/group_data/cx_group/query_generation_data/temporary_indexes/Qwen2.5-0.5B-bidirectional-attn-avg-pool-mntp-finetune-ep1-1/run.synthetic.{beir_dataset}.txt",
        "r",
    ) as h:
        for line in h:
            qid, did, sr = line.strip().split()
            if qid == did:  # skip doc2doc which are the same
                continue
            if qid not in negs:
                negs[qid] = {}
            negs[qid][did] = float(sr)

    hf_dataset_data = {
        "query": [],
        "pos": [],
        "neg": [],
        "pos_ids": [],
        "neg_ids": [],
        "query_id": [],
    }

    data = load_dataset(
        "Tevatron/beir-corpus",
        beir_dataset,
        cache_dir="/data/group_data/cx_group/query_generation_data/hf_cache/",
        trust_remote_code=True,
    )

    id_to_text = {}
    for doc in data["train"]:
        id_to_text[doc["docid"]] = f"{doc['title']} {doc['text']}"

    skipped_do_to_consistency = 0
    for data in corpus_map[beir_dataset]:

        query = data["query"]
        query_id = data["query_id"]

        positive = data["positive"]
        positive_id = data["positive_id"]

        try:
            positive_ranked_position = sorted(
                negs[str(query_id)].items(), key=lambda item: item[1], reverse=True
            ).index((str(positive_id), negs[str(query_id)][str(positive_id)]))
        except Exception as e:
            top_1_doc_id = sorted(
                negs[str(query_id)].items(), key=lambda item: item[1], reverse=True
            )[0][0]
            positive_id = top_1_doc_id
            positive = id_to_text[top_1_doc_id]
            skipped_do_to_consistency += 1
            positive_ranked_position = 0

        N = 0
        if positive_ranked_position > N and CONSISTENCY_PARSING:
            top_1_doc_id = sorted(
                negs[str(query_id)].items(), key=lambda item: item[1], reverse=True
            )[0][0]
            positive_id = top_1_doc_id
            positive = id_to_text[top_1_doc_id]
            skipped_do_to_consistency += 1

        negatives = [k for k, v in negs[str(query_id)].items() if k != str(positive_id)]

        sampled_neg_ids = random.sample(negatives, 5)

        sampled_neg_texts = [id_to_text[str(x)] for x in sampled_neg_ids]

        assert positive_id not in sampled_neg_ids

        hf_dataset_data["query"].append(["prompt", query])
        hf_dataset_data["pos"].append(["prompt", positive])
        hf_dataset_data["neg"].append(["prompt"] + sampled_neg_texts)
        hf_dataset_data["query_id"].append([global_id])
        hf_dataset_data["pos_ids"].append([positive_id])
        hf_dataset_data["neg_ids"].append(sampled_neg_ids)
        global_id += 1

    dataset = Dataset.from_dict(hf_dataset_data)
    all_datasets.append(dataset)

    print(dataset)
    print(len(corpus_map[beir_dataset]))

    if CONSISTENCY_PARSING:
        print(
            f"{beir_dataset} - skipped due to consistency parsing: ",
            skipped_do_to_consistency,
        )

# Concatenate all datasets
merged_dataset = concatenate_datasets(all_datasets)

PATH_CWEB = "/data/user_data/jmcoelho/datasets/full_sample/ranker-dpo-scale/Qwen2.5-0.5B-bidirectional-attn-avg-pool-mntp-finetune-ep1-1"
external_dataset = Dataset.load_from_disk(PATH_CWEB)

# Sample 1 million samples from external dataset
external_dataset = external_dataset.select(range(1000000))

# Concatenate external dataset
merged_dataset = concatenate_datasets([merged_dataset, external_dataset])

# merged_dataset = merged_dataset.shuffle(seed=17121998)

# Save to disk
PATH_OUT = "/data/user_data/jmcoelho/datasets/beir_cweb_sample/ranker-dpo-scale/Qwen2.5-0.5B-bidirectional-attn-avg-pool-mntp-finetune-ep1-1"
merged_dataset.save_to_disk(PATH_OUT)

print(merged_dataset)

print(f"Dataset saved to {PATH_OUT}")
