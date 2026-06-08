import json
import random
from collections import defaultdict

# Path to the input and output files
input_file = (
    "/data/user_data/jmcoelho/datasets/llama_generator/query_generation_llama.jsonl"
)
output_file = "/data/user_data/jmcoelho/datasets/llama_generator/10k_sample/query_generation_llama.jsonl"

# Step 1: Group entries by metadata["doc_a"]
grouped_entries = defaultdict(list)

with open(input_file, "r") as infile:
    for line in infile:
        entry = json.loads(line.strip())
        doc_a_id = entry["metadata"]["doc_a"]
        grouped_entries[doc_a_id].append(entry)

# Step 2: Filter groups with at least 5 entries and randomly select 10,000 groups
eligible_groups = [group for group in grouped_entries.values() if len(group) >= 5]
selected_groups = random.sample(eligible_groups, 10000)

# Step 3: For each selected group, randomly pick 5 entries
sampled_groups = [random.sample(group, 5) for group in selected_groups]

# Save the final 10k groups dataset
with open(output_file, "w") as outfile:
    for group in sampled_groups:
        for entry in group:
            outfile.write(json.dumps(entry) + "\n")

print(f"Final dataset with 10k groups of 5 saved to {output_file}")
