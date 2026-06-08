import json

import datasets


d = "/data/user_data/jmcoelho/datasets/minicpm_embedding_unsupervised_queries/llama_generated_clean_Qwen2.5-0.5B-bidirectional-attn-mntp-mates-lr1e-4-min_mates_0_rr_treshold_subset"
data = datasets.load_from_disk(d)


output_path = "/data/user_data/jmcoelho/datasets/minicpm_embedding_unsupervised_queries/llama_generated_clean_Qwen2.5-0.5B-bidirectional-attn-mntp-mates-lr1e-4-min_mates_0_rr_treshold_subset_queries.jsonl"
with open(output_path, "w") as f:
    for example in data:
        # Extract query_id and query
        query_id = example["query_id"][0]
        query = example["query"][1]
        pos_id = example["pos_ids"][0]
        pos = example["pos"][1]

        # Ensure the output is correctly formatted as a dictionary
        output_dict = {
            "query_id": query_id,
            "query": query,
            "positive": pos,
            "positive_id": pos_id,
        }

        # Write the dictionary as a JSON line
        f.write(json.dumps(output_dict) + "\n")
