import json
from tqdm import tqdm
import random
from datasets import Dataset
import sys
import glob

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

cwebid_to_text = {}
corpus = {}
for filepath in glob.glob(f"{NEGATIVE_POOL}"):
    print(filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            entry = json.loads(line.strip())
            cwebid_to_text[entry["docid"]] = entry["text"]

# Read the negatives.
# Now, did is already a ClueWeb id.
negs = {}
with open(PATH_TO_NEGS, "r") as h:
    for line in h:
        qid, did, sr = line.strip().split()
        if qid not in negs:
            negs[qid] = {}
        negs[qid][did] = float(sr)

# Initialize the output dataset structure.
hf_dataset_data = {
    "query": [],
    "pos": [],
    "neg": [],
    "pos_ids": [],
    "neg_ids": [],
    "query_id": [],
}

# Process the queries.
skipped_due_to_consistency = 0
with open(PATH_TO_QUERIES, "r") as h:
    for line in h:
        data = json.loads(line)

        query = data["query"]
        query_id = data["query_id"]

        # The positive document information now uses ClueWeb id directly.
        positive = data["positive"]
        positive_cweb_id = data["positive_id"]

        # Check whether the positive document is ranked correctly in the negatives.
        try:
            # The negatives for this query are stored with ClueWeb ids.
            # Sort the negative pool by score (highest first) and then get the index
            # of the positive document.
            sorted_neg_items = sorted(
                negs[str(query_id)].items(), key=lambda item: item[1], reverse=True
            )
            positive_ranked_position = [
                doc_id for doc_id, score in sorted_neg_items
            ].index(positive_cweb_id)
        except Exception:
            # If the positive id is not found in the negatives, we replace it with the top-ranked document.
            top_1_doc_id = sorted(
                negs[str(query_id)].items(), key=lambda item: item[1], reverse=True
            )[0][0]
            positive_cweb_id = top_1_doc_id
            positive = cwebid_to_text[top_1_doc_id]
            skipped_due_to_consistency += 1
            positive_ranked_position = 0

        # Optionally enforce a consistency check.
        N = 0
        if positive_ranked_position > N and CONSISTENCY_PARSING:
            top_1_doc_id = sorted(
                negs[str(query_id)].items(), key=lambda item: item[1], reverse=True
            )[0][0]
            positive_cweb_id = top_1_doc_id
            positive = cwebid_to_text[top_1_doc_id]
            skipped_due_to_consistency += 1

        # Sample negative candidates (all negatives are now ClueWeb ids).
        negatives = [
            doc_id
            for doc_id, score in negs[str(query_id)].items()
            if doc_id != positive_cweb_id
        ]
        sampled_neg_ids = random.sample(negatives, 5)
        sampled_neg_texts = [cwebid_to_text[x] for x in sampled_neg_ids]

        # Sanity check: ensure the positive doc is not in the negatives.
        assert (
            positive_cweb_id not in sampled_neg_ids
        ), f"Positive {positive_cweb_id} found among negatives: {sampled_neg_ids}"

        # Build the HuggingFace dataset entry.
        hf_dataset_data["query"].append(["prompt", query])
        hf_dataset_data["pos"].append(["prompt", positive])
        hf_dataset_data["neg"].append(["prompt"] + sampled_neg_texts)
        hf_dataset_data["query_id"].append([query_id])
        hf_dataset_data["pos_ids"].append([positive_cweb_id])
        hf_dataset_data["neg_ids"].append(sampled_neg_ids)

    dataset = Dataset.from_dict(hf_dataset_data)
    print(dataset)
    dataset.save_to_disk(HF_DATASET_OUTPATH)

    if CONSISTENCY_PARSING:
        print("Skipped due to consistency parsing: ", skipped_due_to_consistency)
