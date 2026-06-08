import sys
from datasets import load_dataset
import pickle
import numpy as np
import json
from tqdm import tqdm

DOCS = sys.argv[1]
QUERIES = sys.argv[2]
IN_FILE = sys.argv[3]
OUT_FILE = sys.argv[4]

dataset = load_dataset(
    "json",
    data_files=IN_FILE,
    split="train",
)

with open(DOCS, "rb") as f:
    docs_data = pickle.load(f)
    docs_embeddings, docs_ids = docs_data[0], docs_data[1]
    docs_map = {doc_id: emb for doc_id, emb in zip(docs_ids, docs_embeddings)}

with open(QUERIES, "rb") as f:
    queries_data = pickle.load(f)
    queries_embeddings, queries_ids = queries_data[0], queries_data[1]
    queries_map = {
        query_id: emb for query_id, emb in zip(queries_ids, queries_embeddings)
    }

with open(OUT_FILE, "w") as f:
    for example in tqdm(dataset):
        query_embedding = queries_map[example["query_id"]]
        doc_embedding = docs_map[example["positive_id"]]

        score = np.dot(query_embedding, doc_embedding)
        example["score"] = float(score)
        f.write(json.dumps(example) + "\n")
