import sys
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from tqdm import tqdm
from datasets import load_dataset
import json

import math

IN_FILE = "/data/group_data/cx_group/query_generation_data/paper_release_data/40M_cweb_sample/selections/base-generator/random/1M/generated_queries/processed.jsonl"
OUT_FILE = f"/data/group_data/cx_group/query_generation_data/paper_release_data/40M_cweb_sample/selections/base-generator/random/1M/generated_queries/processed_with_ranker_scores.jsonl"

dataset = load_dataset(
    "json",
    data_files=IN_FILE,
    split="train",
)


pairs = []

for example in tqdm(dataset):
    query = example["query"]
    positive = example["positive"]
    pairs.append((query, positive))

print(pairs[0])

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-reranker-v2-m3")
model = AutoModelForSequenceClassification.from_pretrained("BAAI/bge-reranker-v2-m3")
model = model.to("cuda")
model.eval()


def batch(data, batch_size=500):
    for i in range(0, len(data), batch_size):
        yield data[i : i + batch_size]


all_scores = []
with torch.no_grad():
    for sample in tqdm(batch(pairs, 500), total=math.ceil(len(pairs) / 500)):
        inputs = tokenizer(
            sample, padding=True, truncation=True, return_tensors="pt", max_length=512
        )
        inputs = {key: value.to("cuda") for key, value in inputs.items()}
        sample_scores = (
            model(**inputs, return_dict=True)
            .logits.view(
                -1,
            )
            .float()
            .cpu()
            .tolist()
        )
        all_scores.extend(sample_scores)


dataset = dataset.add_column("score", all_scores)

with open(OUT_FILE, "w") as f:
    for example in dataset:
        f.write(json.dumps(example) + "\n")
