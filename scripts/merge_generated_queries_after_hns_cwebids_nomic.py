import json
from tqdm import tqdm
import random
from datasets import Dataset
import sys
import glob

random.seed(17121998)

# Parse command line arguments.
PATH_TO_NEGS = sys.argv[1]
PATH_TO_QUERIES = sys.argv[2]
HF_DATASET_OUTPATH = sys.argv[3]
CONSISTENCY_PARSING = sys.argv[4] == "True"
NEGATIVE_POOL = sys.argv[5]

if CONSISTENCY_PARSING:
    print("running in consistency parsing mode")
else:
    print("running in non-consistency parsing mode")

# Build a mapping from ClueWeb document id to its text.
print(NEGATIVE_POOL)

cwebid_to_text = {}
for filepath in glob.glob(f"{NEGATIVE_POOL}"):
    print(filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            entry = json.loads(line.strip())
            cwebid_to_text[entry["docid"]] = entry["text"]

print("Len corpus: ", len(cwebid_to_text))
# Read the negatives.
# The negatives file contains lines of the form: query_id doc_id score
negs = {}
with open(PATH_TO_NEGS, "r") as h:
    for line in h:
        qid, did, sr = line.strip().split()
        if qid not in negs:
            negs[qid] = {}
        negs[qid][did] = float(sr)

# Initialize the HuggingFace dataset structure.
hf_dataset_data = {
    "query": [],
    "pos": [],
    "neg": [],
    "pos_ids": [],
    "neg_ids": [],
    "query_id": [],
}

skipped_count = 0
not_in_top_100 = 0
no_5_negs_below_pos = 0
# Process the queries.
with open(PATH_TO_QUERIES, "r") as h:
    for line in h:
        data = json.loads(line)

        query = data["query"]
        query_id = data["query_id"]
        positive = data["positive"]
        positive_cweb_id = data["positive_id"]

        # qid_str = str(query_id)
        # # Skip this query if there are no negatives available or the positive id is not among them.
        # if positive_cweb_id not in negs[qid_str]:
        #     skipped_count += 1
        #     not_in_top_100 += 1
        #     continue

        # pos_score = negs[qid_str][positive_cweb_id]

        # eligible_negatives = [
        #     doc_id
        #     for doc_id, score in negs[qid_str].items()
        #     if doc_id != positive_cweb_id and score < pos_score
        # ]

        qid_str = str(query_id)

        if positive_cweb_id not in negs[qid_str]:
            skipped_count += 1
            not_in_top_100 += 1
            continue

        sorted_negs = sorted(negs[qid_str].items(), key=lambda x: x[1], reverse=True)

        pos_index = next(
            (
                i
                for i, (doc_id, score) in enumerate(sorted_negs)
                if doc_id == positive_cweb_id
            ),
            None,
        )

        eligible_negatives = [
            doc_id
            for doc_id, score in sorted_negs[pos_index + 40 :]
            if doc_id != positive_cweb_id
        ]

        if len(eligible_negatives) < 5:
            skipped_count += 1
            no_5_negs_below_pos += 1
            continue

        sampled_neg_ids = random.sample(eligible_negatives, 5)
        sampled_neg_texts = [cwebid_to_text[x] for x in sampled_neg_ids]

        hf_dataset_data["query"].append(["prompt", query])
        hf_dataset_data["pos"].append(["prompt", positive])
        hf_dataset_data["neg"].append(["prompt"] + sampled_neg_texts)
        hf_dataset_data["query_id"].append([query_id])
        hf_dataset_data["pos_ids"].append([positive_cweb_id])
        hf_dataset_data["neg_ids"].append(sampled_neg_ids)

# Build and save the HuggingFace dataset.
dataset = Dataset.from_dict(hf_dataset_data)
print(dataset)
print("Skipped queries:", skipped_count)
print("Out of top100:", not_in_top_100)
print("No 5 negs below:", no_5_negs_below_pos)
dataset.save_to_disk(HF_DATASET_OUTPATH)
