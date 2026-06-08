import json
import random
from collections import defaultdict
import datasets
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


IN_FILE_RANKER_SCORES = "/data/user_data/jmcoelho/datasets/llama_generator/10k_sample/processed_with_embedding_score.jsonl"
IN_FILE_METADATA = "/data/user_data/jmcoelho/datasets/llama_generator/10k_sample/query_generation_llama.jsonl"

OUT_PREFERENCE_FORMAT = "/data/user_data/jmcoelho/datasets/llama_generator/10k_sample/embedding_dpo_dataset_minmax_pair.tsv"


def truncate_doc(doc, max_seq_len=512):
    doc_truncated = TOKENIZER.decode(
        TOKENIZER.encode(doc, add_special_tokens=False)[:max_seq_len],
        skip_special_tokens=True,
    )
    return doc_truncated


def select_random_pair(queries, max_attempts: int = 100):
    if len(queries) < 2:
        return None

    for _ in range(max_attempts):
        query1, query2 = random.sample(queries, 2)

        if query1["score"] > query2["score"]:
            return (query1, query2)
        elif query2["score"] > query1["score"]:
            return (query2, query1)

    return None


def select_min_max_pair(queries):
    if len(queries) < 2:
        return None

    max_query = max(queries, key=lambda x: x["score"])
    min_query = min(queries, key=lambda x: x["score"])

    return (max_query, min_query)


def select_all_pairs(queries):
    if len(queries) < 2:
        return []

    result = []
    for i in range(len(queries)):
        for j in range(len(queries)):
            if i != j and queries[i]["score"] > queries[j]["score"]:
                result.append((queries[i], queries[j]))

    return result


def process_jsonl(file_path):

    query2meta = {}
    with open(IN_FILE_METADATA) as h:
        for line in tqdm(h):
            data = json.loads(line)
            query2meta[data["query"]] = {}
            query2meta[data["query"]]["thought"] = data["thought"]
            query2meta[data["query"]]["topic"] = data["topic"]
            query2meta[data["query"]]["doc_a"] = data["metadata"]["doc_a"]
            query2meta[data["query"]]["doc_b"] = data["metadata"]["doc_b"]

    # Read the JSONL file and group by positive_id
    data = defaultdict(list)
    with open(file_path, "r") as f:
        for line in tqdm(f):
            record = json.loads(line)
            data[record["positive_id"]].append(record)

    dpo_data = []
    skipped = 0
    for positive_id, queries in tqdm(data.items()):
        if len(queries) < 5:
            print(f"Warning: Positive ID {positive_id} has fewer than 5 queries.")

        pair = select_min_max_pair(queries)

        if pair is None:
            continue

        else:
            correct, incorrect = pair

        correct_doc_a = truncate_doc(query2meta[correct["query"]]["doc_a"])
        correct_doc_b = truncate_doc(query2meta[correct["query"]]["doc_b"])
        correct_input = INPUT_TEMPLATE.format(doc_a=correct_doc_a, doc_b=correct_doc_b)
        correct_output_text = json.dumps(
            {
                "thought": query2meta[correct["query"]]["thought"],
                "query": correct["query"],
                "topic": query2meta[correct["query"]]["topic"],
            }
        )

        incorrect_doc_a = truncate_doc(query2meta[incorrect["query"]]["doc_a"])
        incorrect_doc_b = truncate_doc(query2meta[incorrect["query"]]["doc_b"])
        incorrect_input = INPUT_TEMPLATE.format(
            doc_a=incorrect_doc_a, doc_b=incorrect_doc_b
        )
        incorrect_output_text = json.dumps(
            {
                "thought": query2meta[incorrect["query"]]["thought"],
                "query": incorrect["query"],
                "topic": query2meta[incorrect["query"]]["topic"],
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

    with open(
        OUT_PREFERENCE_FORMAT,
        "w",
        newline="",
        encoding="utf-8",
    ) as tsvfile:
        writer = csv.writer(tsvfile, delimiter="\t")
        writer.writerow(["prompt", "chosen", "rejected"])  # Write header
        writer.writerows(dpo_data)  # Write data rows

    if dpo_data:  # Ensure there's data to select from
        random_entry = random.choice(dpo_data)
        print("Random example----------------")
        print("PROMPT:")
        print(random_entry[0])
        print("###############")

        print("CHOSEN:")
        print(random_entry[1])
        print("###############")

        print("REJECTED:")
        print(random_entry[2])
        print("###############")

        print(f"Total dataset length: {len(dpo_data)} pairs.")


process_jsonl(IN_FILE_RANKER_SCORES)
