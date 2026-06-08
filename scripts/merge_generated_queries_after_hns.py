import json
from tqdm import tqdm
import random
from datasets import Dataset
import sys

random.seed(17121998)

cwebid2int = {}
int2cwebid = {}
int_id_to_text = {}

PATH_TO_NEGS = sys.argv[1]
PATH_TO_QUERIES = sys.argv[2]
HF_DATASET_OUTPATH = sys.argv[3]
CONSISTENCY_PARSING = sys.argv[4] == "True"
NEGATIVE_POOL = sys.argv[5]

if CONSISTENCY_PARSING:
    print("running in consistency parsing mode")

else:
    print("running in non-consistency parsing mode")

# load a pool of documents. should contain the positives as well.
with open(
    NEGATIVE_POOL,
    "r",
) as h:
    for line in tqdm(h):
        data = json.loads(line)

        doc_id = str(data["docid"])
        cweb_id = str(data["old_docid"])
        text = data["text"]
        int_id_to_text[doc_id] = text

        cwebid2int[cweb_id] = doc_id
        int2cwebid[doc_id] = cweb_id


negs = {}
with open(
    PATH_TO_NEGS,
    "r",
) as h:
    for line in h:
        qid, did, sr = line.strip().split()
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

with open(
    PATH_TO_QUERIES,
    "r",
) as h:

    skipped_do_to_consistency = 0
    for line in h:
        data = json.loads(line)

        query = data["query"]
        query_id = data["query_id"]

        positive = data["positive"]
        positive_cweb_id = data["positive_id"]
        positive_int_id = cwebid2int[positive_cweb_id]

        try:
            positive_ranked_position = sorted(
                negs[str(query_id)].items(), key=lambda item: item[1], reverse=True
            ).index((str(positive_int_id), negs[str(query_id)][str(positive_int_id)]))
        except Exception:
            top_1_doc_id = sorted(
                negs[str(query_id)].items(), key=lambda item: item[1], reverse=True
            )[0][0]
            positive_int_id = top_1_doc_id
            positive_cweb_id = int2cwebid[top_1_doc_id]
            positive = int_id_to_text[top_1_doc_id]
            skipped_do_to_consistency += 1
            positive_ranked_position = 0

        N = 0
        if positive_ranked_position > N and CONSISTENCY_PARSING:
            top_1_doc_id = sorted(
                negs[str(query_id)].items(), key=lambda item: item[1], reverse=True
            )[0][0]
            positive_int_id = top_1_doc_id
            positive_cweb_id = int2cwebid[top_1_doc_id]
            positive = int_id_to_text[top_1_doc_id]
            skipped_do_to_consistency += 1

        negatives = [
            k for k, v in negs[str(query_id)].items() if k != str(positive_int_id)
        ]

        sampled_neg_ids = random.sample(negatives, 5)

        sampled_neg_texts = [int_id_to_text[str(x)] for x in sampled_neg_ids]

        assert int2cwebid[str(positive_int_id)] not in [
            int2cwebid[x] for x in sampled_neg_ids
        ], f"{sampled_neg_ids} | {[int2cwebid[x] for x in sampled_neg_ids]} | {positive_int_id}  | {int2cwebid[str(positive_int_id)]}"

        hf_dataset_data["query"].append(["prompt", query])
        hf_dataset_data["pos"].append(["prompt", positive])
        hf_dataset_data["neg"].append(["prompt"] + sampled_neg_texts)
        hf_dataset_data["query_id"].append([query_id])
        hf_dataset_data["pos_ids"].append([positive_cweb_id])
        hf_dataset_data["neg_ids"].append([int2cwebid[x] for x in sampled_neg_ids])

    dataset = Dataset.from_dict(hf_dataset_data)

    print(dataset)

    if CONSISTENCY_PARSING:
        print("Skipped due to consistency parsing: ", skipped_do_to_consistency)

    dataset.save_to_disk(HF_DATASET_OUTPATH)
