import json
import os

# NOTE: read the OpenAI key from the environment; do NOT hardcode secrets here.
key = os.environ["OPENAI_API_KEY"]

MODEL = "gpt-3.5-turbo"

grouped_by_positive_id = {}
doc_id_to_text = {}
with open(
    "/data/user_data/jmcoelho/datasets/llama_generator/processed.jsonl", "r"
) as f:
    for line in f:
        data = json.loads(line)
        doc_id = data["positive_id"]

        if doc_id not in grouped_by_positive_id:
            grouped_by_positive_id[doc_id] = []
        if doc_id not in doc_id_to_text:
            doc_id_to_text[doc_id] = data["positive"]
        grouped_by_positive_id[doc_id].append(data["query"])


import random

random.seed(17121998)

sampled_doc_ids = random.sample(list(grouped_by_positive_id.keys()), 50000)
grouped_by_positive_id_sample = {
    doc_id: grouped_by_positive_id[doc_id] for doc_id in sampled_doc_ids
}
doc_id_to_text_sample = {
    doc_id: doc_id_to_text[doc_id]
    for doc_id in sampled_doc_ids
    if doc_id in doc_id_to_text
}


import openai
import json
import time
import os
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm

# Set your OpenAI API key
client = openai.OpenAI(api_key=key)

OUTPUT_FILE = f"/data/user_data/jmcoelho/datasets/llama_generator/{MODEL}_preference2.jsonl"  # Results will be appended here

# Ensure output file exists
if not os.path.exists(OUTPUT_FILE):
    open(OUTPUT_FILE, "w").close()


# Function to construct the prompt
def construct_prompt(doc, queries):
    return f"""
You are an expert at information retrieval. Given a document and five queries, identify:

1. The **best query**: The one most relevant to the document, meaning the document fully satisfies the query and they are semantically well-matched.
2. The **worst query**: The one least relevant, meaning it is the least aligned with the document, off-topic, vague, or poorly formulated.

You **must only pick** the best and worst query from the provided list of five queries. Do not generate any new queries.

Output a valid JSON object with the following structure:
{{
  "best_query": <best_query_text>,
  "worst_query": <worst_query_text>
}}

Document:
"{doc}"

Queries:
1. {queries[0]}
2. {queries[1]}
3. {queries[2]}
4. {queries[3]}
5. {queries[4]}

Return a valid JSON object only. Do not include the query numbers provided above, just the text.
"""


# Retry mechanism for API calls
@retry(wait=wait_exponential(multiplier=1, min=2, max=60), stop=stop_after_attempt(5))
def query_openai(prompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": prompt}],
        temperature=0,
        max_tokens=100,
    )
    return response.choices[0].message.content


# Load existing results to avoid duplicate processing
completed_docs = set()
with open(OUTPUT_FILE, "r") as f:
    for line in f:
        try:
            completed_docs.add(json.loads(line)["positive_id"])
        except:
            continue

# Process input file
with open(OUTPUT_FILE, "a") as outfile:
    for doc_id in tqdm(grouped_by_positive_id_sample):
        try:
            if doc_id in completed_docs:
                continue

            doc = doc_id_to_text_sample[doc_id]
            queries = [q.strip() for q in grouped_by_positive_id_sample[doc_id]]

            prompt = construct_prompt(doc, queries)

            response = query_openai(prompt)
            result = json.loads(response)  # Ensure valid JSON

            # Append results to output file immediately
            result["positive"] = doc  # Include document for tracking
            result["positive_id"] = doc_id  # Include document for tracking

            assert (
                result["best_query"].strip() in queries
                and result["worst_query"].strip() in queries
            ), f"{result['best_query']} | {result['worst_query']} | {queries}"

            outfile.write(json.dumps(result) + "\n")
            outfile.flush()  # Force write to disk

        except Exception as e:
            print(f"Error processing document - API issues: {e}")
            time.sleep(5)  # Small delay before retrying next

        except AssertionError as ae:
            print(
                f"Error processing document - returned queries do not match provided ones: {ae}"
            )
            time.sleep(5)  # Small delay before retrying next

print("Processing complete.")
