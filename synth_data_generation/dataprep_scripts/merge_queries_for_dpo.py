import json
import random
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import datasets
from datasets import Dataset
from tqdm import tqdm
from transformers import AutoTokenizer
import csv

random.seed(17121998)

INPUT_TEMPLATE = """You are a query generator who generates queries based on web documents. In this task, you are given a pair of documents. Your first mission is to generate a query that is relevant to the first document (Document A) but IRRELEVANT to the second document (Document B). Your generated query should be in English. After generating the query, you are asked to write down a short, keyword-based topic of the query ALWAYS IN ENGLISH, like: "medicine and healthcare", "computer programming", "food", "cars and automobiles", "education".

Here are the documents:

Document A (Your query should be RELEVANT to this document):

<doc>
{doc_a}
</doc>

Document B (Your query should be IRRELEVANT to this document):

<doc>
{doc_b}
</doc>

Your output must always be a JSON object only, first writing down your thought, then the query, and finally the topic. Do not output anything else. If you think you can't generate a query, you can leave the query and topic empty. Be creative!"""

TOKENIZER = AutoTokenizer.from_pretrained(
    "/data/models/huggingface/meta-llama/Meta-Llama-3-8B-Instruct"
)


def truncate_doc(doc, max_seq_len=512):
    doc_truncated = TOKENIZER.decode(
        TOKENIZER.encode(doc, add_special_tokens=False)[:max_seq_len],
        skip_special_tokens=True,
    )
    return doc_truncated


def select_random_score_pair_rr_only(queries, max_attempts: int = 100):
    """
    Randomly select a pair of queries where the correct query has a higher re_ranker_score than the incorrect query.

    Args:
        queries: List of query dictionaries, each containing at least a "re_ranker_score" field
        max_attempts: Maximum number of random sampling attempts before giving up

    Returns:
        Tuple of (correct_query, incorrect_query) if found, None if no valid pair exists
    """
    # Need at least 2 queries to form a pair
    if len(queries) < 2:
        return None

    # Try to find a valid pair
    for _ in range(max_attempts):
        # Select two different random queries
        query1, query2 = random.sample(queries, 2)

        # Check if query1 has higher score than query2
        if query1["re_ranker_score"] > query2["re_ranker_score"]:
            return (query1, query2)
        # Check if query2 has higher score than query1
        elif query2["re_ranker_score"] > query1["re_ranker_score"]:
            return (query2, query1)

    # If we couldn't find a valid pair after max attempts
    return None


def select_random_query_pair(
    queries, threshold: float = 2.3410, max_attempts: int = 100
):
    """
    Randomly select a pair of queries where one is good (below threshold) and one is bad (above threshold).

    Args:
        queries: List of query dictionaries, each containing at least a "loss" field
        threshold: Score threshold to distinguish good from bad queries (default: 2.3410)
        max_attempts: Maximum number of random sampling attempts before giving up

    Returns:
        Tuple of (good_query, bad_query) if found, None if no valid pair exists
    """
    # First separate queries into good and bad pools
    good_queries = [q for q in queries if q["loss"] < threshold]
    bad_queries = [q for q in queries if q["loss"] > threshold]

    # If either pool is empty, we can't form a valid pair
    if not good_queries or not bad_queries:
        return None

    # Try to find a valid pair
    for _ in range(max_attempts):
        good_query = random.choice(good_queries)
        bad_query = random.choice(bad_queries)

        # Check if the pair satisfies the score ordering constraint
        if (
            good_query["loss"] < bad_query["loss"]
            and good_query["re_ranker_score"] > bad_query["re_ranker_score"]
        ):
            return (good_query, bad_query)

    # If we couldn't find a valid pair after max attempts
    return None


def process_jsonl(file_path, mates_scores):

    query2meta = {}
    with open(
        "/data/user_data/jmcoelho/datasets/llama_generator/query_generation_llama.jsonl"
    ) as h:
        for line in tqdm(h):
            data = json.loads(line)
            query2meta[data["query"]] = {}
            query2meta[data["query"]]["thought"] = data["thought"]
            query2meta[data["query"]]["topic"] = data["topic"]
            query2meta[data["query"]]["doc_a"] = data["metadata"]["doc_a"]
            query2meta[data["query"]]["doc_b"] = data["metadata"]["doc_b"]

    print(len(query2meta))

    query2mates = {}

    with open(mates_scores, "r") as h:
        for line in h:
            q, mates, _ = line.strip().split("\t")
            query2mates[int(q)] = float(mates)

    # Read the JSONL file and group by positive_id
    data = defaultdict(list)
    dataset = datasets.load_from_disk(file_path)
    for record in tqdm(dataset):
        if record["query_id"][0] in query2mates:
            record["loss"] = query2mates[record["query_id"][0]]
            data[record["pos_ids"][0]].append(record)

    dpo_data = []
    skipped = 0
    for positive_id, queries in tqdm(data.items()):
        if len(queries) < 5:
            print(f"Warning: Positive ID {positive_id} has fewer than 5 queries.")

        # pair = select_random_query_pair(queries)
        pair = select_random_score_pair_rr_only(queries)

        if pair is None:
            continue

        else:
            correct, incorrect = pair

        correct_doc_a = truncate_doc(query2meta[correct["query"][1]]["doc_a"])
        correct_doc_b = truncate_doc(query2meta[correct["query"][1]]["doc_b"])
        correct_input = INPUT_TEMPLATE.format(doc_a=correct_doc_a, doc_b=correct_doc_b)
        correct_output_text = json.dumps(
            {
                "thought": query2meta[correct["query"][1]]["thought"],
                "query": correct["query"][1],
                "topic": query2meta[correct["query"][1]]["topic"],
            }
        )

        incorrect_doc_a = truncate_doc(query2meta[incorrect["query"][1]]["doc_a"])
        incorrect_doc_b = truncate_doc(query2meta[incorrect["query"][1]]["doc_b"])
        incorrect_input = INPUT_TEMPLATE.format(
            doc_a=incorrect_doc_a, doc_b=incorrect_doc_b
        )
        incorrect_output_text = json.dumps(
            {
                "thought": query2meta[incorrect["query"][1]]["thought"],
                "query": incorrect["query"][1],
                "topic": query2meta[incorrect["query"][1]]["topic"],
            }
        )

        # Add the correct and incorrect examples to the dataset
        if (
            correct_input == incorrect_input
            and correct_output_text
            != incorrect_output_text  # there may be duplicates where (q, pos, n1) (q, pos, n2) lead to same RR but diff mates
        ):
            dpo_data.append([correct_input, correct_output_text, incorrect_output_text])
        else:
            skipped += 1

        # # Find the query with minimum loss
        # correct = min(queries, key=lambda x: x["loss"])
        # if (
        #     correct["loss"] > 2.3410
        # ):  # this means that the correct query is infact impairing the score. no good query was generated for this document, skip.
        #     continue

        # correct_doc_a = truncate_doc(query2meta[correct["query"][1]]["doc_a"])
        # correct_doc_b = truncate_doc(query2meta[correct["query"][1]]["doc_b"])
        # correct_input = INPUT_TEMPLATE.format(doc_a=correct_doc_a, doc_b=correct_doc_b)
        # correct_output_text = json.dumps(
        #     {
        #         "thought": query2meta[correct["query"][1]]["thought"],
        #         "query": correct["query"][1],
        #         "topic": query2meta[correct["query"][1]]["topic"],
        #     }
        # )

        # # Iterate through other queries to create examples
        # for incorrect in queries:
        #     if incorrect == correct or incorrect["loss"] < 2.3410:
        #         continue  # Skip the correct query or incorrect ones that are decent

        #     incorrect_doc_a = truncate_doc(query2meta[incorrect["query"][1]]["doc_a"])
        #     incorrect_doc_b = truncate_doc(query2meta[incorrect["query"][1]]["doc_b"])
        #     incorrect_input = INPUT_TEMPLATE.format(
        #         doc_a=incorrect_doc_a, doc_b=incorrect_doc_b
        #     )
        #     incorrect_output_text = json.dumps(
        #         {
        #             "thought": query2meta[incorrect["query"][1]]["thought"],
        #             "query": incorrect["query"][1],
        #             "topic": query2meta[incorrect["query"][1]]["topic"],
        #         }
        #     )

        #     # Add the correct and incorrect examples to the dataset
        #     if correct_input == incorrect_input:
        #         dpo_data.append(
        #             [correct_input, correct_output_text, incorrect_output_text]
        #         )
        #     else:
        #         skipped += 1

        # Find the query with max score
        # wrong = min(queries, key=lambda x: x["re_ranker_score"])
        # doc_a = truncate_doc(query2meta[wrong["query"][1]]["doc_a"])
        # doc_b = truncate_doc(query2meta[wrong["query"][1]]["doc_b"])
        # wrong_input = INPUT_TEMPLATE.format(doc_a=doc_a, doc_b=doc_b)
        # wrong_output_text = json.dumps(
        #     {
        #         "thought": query2meta[wrong["query"][1]]["thought"],
        #         "query": wrong["query"][1],
        #         "topic": query2meta[wrong["query"][1]]["topic"],
        #     }
        # )

        # right = max(queries, key=lambda x: x["re_ranker_score"])
        # doc_a = truncate_doc(query2meta[right["query"][1]]["doc_a"])
        # doc_b = truncate_doc(query2meta[right["query"][1]]["doc_b"])
        # right_input = INPUT_TEMPLATE.format(doc_a=doc_a, doc_b=doc_b)
        # right_output_text = json.dumps(
        #     {
        #         "thought": query2meta[right["query"][1]]["thought"],
        #         "query": right["query"][1],
        #         "topic": query2meta[right["query"][1]]["topic"],
        #     }
        # )

        # if wrong_input == right_input:
        #     dpo_data.append([right_input, right_output_text, wrong_output_text])
        # else:
        #     skipped += 1

    sampled_data = random.sample(dpo_data, 60000)

    with open(
        "/data/user_data/jmcoelho/datasets/llama_generator/ranker_dpo_dataset_random_pair_rr_only.tsv",
        "w",
        newline="",
        encoding="utf-8",
    ) as tsvfile:
        writer = csv.writer(tsvfile, delimiter="\t")
        writer.writerow(["prompt", "chosen", "rejected"])  # Write header
        writer.writerows(sampled_data)  # Write data rows

    print(skipped)
    print(len(sampled_data))
    print(len(dpo_data))


# Example usage
file_path = "/data/user_data/jmcoelho/datasets/minicpm_embedding_unsupervised_queries/llama_generated_clean_Qwen2.5-0.5B-bidirectional-attn-mntp_all_queries_except_warmup_with_rr_score"
mates_scores = "/data/user_data/jmcoelho/embeddings/marco_docs/Qwen2.5-0.5B-bidirectional-attn-avg-pool-mntp-minicpmembed-random-20k-synth-only-8gpu-6negs/mates_neg_cache_loss_100_6_100k_synth_only_5_q_per_doc_1e-4lr/mates_valid_loss.tsv"
process_jsonl(file_path, mates_scores)
