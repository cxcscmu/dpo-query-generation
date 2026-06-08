from ClueWeb22Api import ClueWeb22Api
import sys
import json
from tqdm import tqdm
import re

MAX_WORDS = 512

subfolder_id = str(sys.argv[1]).zfill(2)

path_out = (
    "/data/group_data/cx_group/query_generation_data/paper_release_data/20M_cweb_sample"
)
path_clueweb = "/data/datasets/clueweb22/ClueWeb22_B"

print(f"en00{subfolder_id}")
print("#################")


# run like:
# python build.py 0
# will process subfolder en0000 of the dataset
# ..
# python build.py 46
# will process subfolder en0046 of the dataset

with open(f"{path_out}/full_corpus_en00{subfolder_id}.jsonl", "w") as raw_jsonl:
    for jsongz_id in tqdm(range(0, 100), desc="JsonGZ-ID"):
        for doc_id in range(0, 25000):

            jjsongz_id = str(jsongz_id).zfill(2)
            ddoc_id = str(doc_id).zfill(5)

            cweb_doc_id = f"clueweb22-en00{subfolder_id}-{jjsongz_id}-{ddoc_id}"
            clueweb_api = ClueWeb22Api(cweb_doc_id, path_clueweb)

            try:
                clean_txt = eval(clueweb_api.get_clean_text())
                in_links = len(eval(clueweb_api.get_inlinks())["anchors"])
                cweb_id = clean_txt["ClueWeb22-ID"]
                content = " ".join(clean_txt["Clean-Text"].split(" ")[:MAX_WORDS])
                content = re.sub(r'[\n\t\r\'"]', "", content).strip()

            except Exception as e:
                # not all jsongz ids have same number of docs (max is ~25k). there is a txt with a count but i just let it raise an exception
                continue

            to_write = {
                "docid": cweb_id,
                "text": content,
                "title": "",
                "in_links": in_links,
            }

            json.dump(to_write, raw_jsonl)
            raw_jsonl.write("\n")
