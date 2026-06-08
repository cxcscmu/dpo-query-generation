import json
from tqdm import tqdm
import random
from datasets import Dataset


random.seed(17121998)

cwebid2int = {}
int2cwebid = {}
int_id_to_text = {}

# load a pool of documents. should contain the positives as well.
with open(
    "/data/group_data/cx_group/query_generation_data/cweb_subset/original_pos_neg.jsonl",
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


# # Config 1 - hard negs from stella model, random from top-100, removing sim(q, neg) >= sim(q,pos) - 0.05
# NEGATIVE_MODEL = "stella_en_400M_v5"
# APPLY_THRESHOLD = True

# # Config 2 - self-hard negatives, random from full top-100
NEGATIVE_MODEL = "Qwen2.5-0.5B-bidirectional-attn-mntp"
APPLY_THRESHOLD = False

# for name in ["random", "min", "max"]:
for name in ["gumbel_datamodel"]:

    negs = {}
    with open(
        f"/data/user_data/jmcoelho/embeddings/marco_docs/{NEGATIVE_MODEL}/run.gen.datamodel.{name}.txt",
        "r",
    ) as h:
        for line in h:
            qid, did, sr = line.strip().split()
            if qid not in negs:
                negs[qid] = {}
            negs[qid][did] = float(sr)

    hf_dataset_data = {
        "query": [],
        "q_pos_score": [],
        "pos": [],
        "neg": [],
        "pos_ids": [],
        "neg_ids": [],
        "query_id": [],
    }

    with open(
        f"/data/user_data/jmcoelho/datasets/llama_generator/base_100k_set2/{name}_score_subset.jsonl",
        "r",
    ) as h:

        in_top100 = 0
        not_in_top100 = 0

        for line in h:
            data = json.loads(line)

            query = data["query"]
            query_id = data["query_id"]

            positive = data["positive"]
            positive_cweb_id = data["positive_id"]
            positive_int_id = cwebid2int[positive_cweb_id]

            score = data["loss"]

            if APPLY_THRESHOLD:

                if str(positive_int_id) in negs[str(query_id)]:
                    in_top100 += 1

                    pos_score = negs[str(query_id)][str(positive_int_id)]
                    threshold = pos_score - 0.05

                    negatives = [
                        k for k, v in negs[str(query_id)].items() if v < threshold
                    ]

                    if len(negatives) < 5:
                        continue

                    sampled_neg_ids = random.sample(negatives, 5)

                    sampled_neg_texts = [
                        int_id_to_text[str(x)] for x in sampled_neg_ids
                    ]

                    assert int2cwebid[str(positive_int_id)] not in [
                        int2cwebid[x] for x in sampled_neg_ids
                    ]

                    hf_dataset_data["query"].append(["prompt", query])
                    hf_dataset_data["q_pos_score"].append([score])
                    hf_dataset_data["pos"].append(["prompt", positive])
                    hf_dataset_data["neg"].append(["prompt"] + sampled_neg_texts)
                    hf_dataset_data["query_id"].append([query_id])
                    hf_dataset_data["pos_ids"].append([positive_cweb_id])
                    hf_dataset_data["neg_ids"].append(
                        [int2cwebid[x] for x in sampled_neg_ids]
                    )

                else:
                    not_in_top100 += 1

            else:
                negatives = [
                    k
                    for k, v in negs[str(query_id)].items()
                    if k != str(positive_int_id)
                ]

                sampled_neg_ids = random.sample(negatives, 5)

                sampled_neg_texts = [int_id_to_text[str(x)] for x in sampled_neg_ids]

                assert int2cwebid[str(positive_int_id)] not in [
                    int2cwebid[x] for x in sampled_neg_ids
                ]

                hf_dataset_data["query"].append(["prompt", query])
                hf_dataset_data["q_pos_score"].append([score])
                hf_dataset_data["pos"].append(["prompt", positive])
                hf_dataset_data["neg"].append(["prompt"] + sampled_neg_texts)
                hf_dataset_data["query_id"].append([query_id])
                hf_dataset_data["pos_ids"].append([positive_cweb_id])
                hf_dataset_data["neg_ids"].append(
                    [int2cwebid[x] for x in sampled_neg_ids]
                )

        print(name, in_top100, not_in_top100)

        dataset = Dataset.from_dict(hf_dataset_data)

        print(dataset)

        dataset.save_to_disk(
            f"/data/user_data/jmcoelho/datasets/minicpm_embedding_unsupervised_queries/llama_generated_clean_datamodel_{NEGATIVE_MODEL}_{name}"
        )
