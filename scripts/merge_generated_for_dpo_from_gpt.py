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


IN_FILE_GPT_PREFERENCE = (
    "/data/user_data/jmcoelho/datasets/llama_generator/gpt-3.5-turbo_preference2.jsonl"
)
IN_FILE_METADATA = (
    "/data/user_data/jmcoelho/datasets/llama_generator/query_generation_llama.jsonl"
)

OUT_PREFERENCE_FORMAT = (
    "/data/user_data/jmcoelho/datasets/llama_generator/gpt_3.5_turbo_dpo_dataset.tsv"
)


def truncate_doc(doc, max_seq_len=512):
    doc_truncated = TOKENIZER.decode(
        TOKENIZER.encode(doc, add_special_tokens=False)[:max_seq_len],
        skip_special_tokens=True,
    )
    return doc_truncated


def process_jsonl(file_path):

    query2meta = {}
    with open(IN_FILE_METADATA) as h:
        for line in tqdm(h):
            data = json.loads(line)
            q = data["query"].strip()
            query2meta[q] = {}
            query2meta[q]["thought"] = data["thought"]
            query2meta[q]["topic"] = data["topic"]
            query2meta[q]["doc_a"] = data["metadata"]["doc_a"]
            query2meta[q]["doc_b"] = data["metadata"]["doc_b"]

    # Read the JSONL file and group by positive_id
    data = defaultdict(list)
    with open(file_path, "r") as f:
        for line in tqdm(f):
            record = json.loads(line)
            data[record["positive_id"]] = record

    dpo_data = []
    skipped = 0
    print(len(data))
    for positive_id, record in tqdm(data.items()):

        correct, incorrect = record["best_query"], record["worst_query"]

        correct_doc_a = truncate_doc(query2meta[correct]["doc_a"])
        correct_doc_b = truncate_doc(query2meta[correct]["doc_b"])
        correct_input = INPUT_TEMPLATE.format(doc_a=correct_doc_a, doc_b=correct_doc_b)
        correct_output_text = json.dumps(
            {
                "thought": query2meta[correct]["thought"],
                "query": correct,
                "topic": query2meta[correct]["topic"],
            }
        )

        incorrect_doc_a = truncate_doc(query2meta[incorrect]["doc_a"])
        incorrect_doc_b = truncate_doc(query2meta[incorrect]["doc_b"])
        incorrect_input = INPUT_TEMPLATE.format(
            doc_a=incorrect_doc_a, doc_b=incorrect_doc_b
        )
        incorrect_output_text = json.dumps(
            {
                "thought": query2meta[incorrect]["thought"],
                "query": incorrect,
                "topic": query2meta[incorrect]["topic"],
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


process_jsonl(IN_FILE_GPT_PREFERENCE)
