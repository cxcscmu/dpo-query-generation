from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datasets import load_dataset

import numpy as np
import random
from tqdm import tqdm
import json
import sys

BEIR_DATASETS = [
    "arguana",
    "fiqa",
    "scidocs",
    "nfcorpus",
    "climate-fever",
    "dbpedia-entity",
    "fever",
    "hotpotqa",
    "quora",
    "scifact",
    "trec-covid",
    "webis-touche2020",
    "nq",
]


def prepare_tfidf_matrix(corpus_data):
    """
    Prepare TF-IDF matrix and document mapping for a corpus (called once per corpus)
    """

    documents = []
    doc_map = {}  # Map to keep track of original documents

    for idx, doc in tqdm(
        enumerate(corpus_data), desc="Preparing documents", total=len(corpus_data)
    ):
        text = f"{doc['title']} {doc['text']}"
        documents.append(text)
        doc_map[idx] = doc

    print("Fitting TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(stop_words="english")
    with tqdm(total=1, desc="Vectorizing documents") as pbar:
        tfidf_matrix = vectorizer.fit_transform(documents)
        pbar.update(1)

    return tfidf_matrix, doc_map


def sample_negative_tfidf(corpus_data, current_docid, tfidf_matrix, doc_map):
    """
    Sample a negative document from the top-100 most similar documents using pre-computed TF-IDF matrix.
    """
    current_idx = None
    for idx, doc in enumerate(corpus_data):
        if doc["docid"] == current_docid:
            current_idx = idx
            break

    if current_idx is None:
        raise ValueError("Current document ID not found in corpus")

    current_doc_vector = tfidf_matrix[current_idx]
    similarities = cosine_similarity(current_doc_vector, tfidf_matrix).flatten()

    most_similar_indices = np.argsort(similarities)[::-1][1:50]
    sampled_idx = random.choice(most_similar_indices)

    return doc_map[sampled_idx]


def sample_negative_random(corpus_data, current_docid):
    # Implement your unsupervised metric here to find a similar document
    # For simplicity, we will randomly select a different document
    while True:
        negative_sample = random.choice(corpus_data)
        if negative_sample["docid"] != current_docid:
            return negative_sample


for corpus in BEIR_DATASETS:
    print("processing: ", corpus)

    data = load_dataset(
        "Tevatron/beir-corpus",
        corpus,
        cache_dir="/data/group_data/cx_group/query_generation_data/hf_cache/",
        trust_remote_code=True,
    )

    # tfidf_matrix, doc_map = prepare_tfidf_matrix(data["train"])
    SAMPLE_SIZE = 3000 if len(data["train"]) < 10000 else min(30000, len(data["train"]))

    sampled_data = data["train"].shuffle(seed=17121998).select(range(SAMPLE_SIZE))
    output_data = []

    for doc in tqdm(sampled_data, desc=f"Processing {corpus}"):
        positive_id = f"{corpus}_{doc['docid']}"
        positive_text = f"{doc['title']} {doc['text']}"

        negative_doc = sample_negative_random(
            data["train"],
            doc["docid"],  # tfidf_matrix, doc_map
        )
        negative_id = f"{corpus}_{negative_doc['docid']}"
        negative_text = f"{negative_doc['title']} {negative_doc['text']}"

        output_data.append(
            {
                "positive_document": positive_text,
                "positive_document_id": positive_id,
                "negative_document": negative_text,
                "negative_document_id": negative_id,
            }
        )

    with open(
        f"/data/user_data/jmcoelho/datasets/llama_generator/beir_sample/{corpus}.jsonl",
        "w",
    ) as f:
        for entry in output_data:
            f.write(json.dumps(entry) + "\n")
