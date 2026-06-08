import glob
import json


selection = "random"
num_docs = "1M"
generator = "gpt-dpo"


PATH = f"/data/group_data/cx_group/query_generation_data/paper_release_data/40M_cweb_sample/selections/{generator}/{selection}/{num_docs}/generated_queries/*shard*"
PATH_OUT = f"/data/group_data/cx_group/query_generation_data/paper_release_data/40M_cweb_sample/selections/{generator}/{selection}/{num_docs}/generated_queries/query_generator_llama.jsonl"

all_entries = []
seen_positive_docs = set()
dupes = 0
# Iterate over each file that matches the pattern.
for file_path in glob.glob(PATH):
    print(f"Processing file: {file_path}")
    with open(file_path, "r") as file:
        for line in file:
            entry = json.loads(line.strip())
            if entry["metadata"]["logging"]["doc_a_id"] not in seen_positive_docs:
                all_entries.append(entry)
                seen_positive_docs.add(entry["metadata"]["logging"]["doc_a_id"])
            else:
                dupes += 1


print(f"Total unique entries: {len(all_entries)}")
print(f"Total duplicate entries skipped: {dupes}")

# Save the merged unique entries to a single JSONL file.
with open(PATH_OUT, "w") as outfile:
    for entry in all_entries:
        json_line = json.dumps(entry)
        outfile.write(json_line + "\n")

print(f"Unique entries have been saved to: {PATH_OUT}")
