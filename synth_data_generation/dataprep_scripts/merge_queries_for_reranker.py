from tqdm import tqdm
import json


path_to_in = "/data/user_data/jmcoelho/datasets/llama_generator/dpo_mates_8/query_generation_llama.jsonl"

N_Q_PER_DOC = 1


# will write a jsonl file. each line has {'positive': doc_id 'query': [text1, text2, text3, ...]}
def process_pos_to_query(path_to_in_jsonl):
    positive_doc_to_queries = {}
    docid_to_text = {}
    with open(path_to_in_jsonl, "r") as h:
        for line in tqdm(h):
            try:
                data = json.loads(line)
                positive = data["metadata"]["logging"]["doc_a_id"]
                positive_text = data["metadata"]["doc_a"]
                query = data["query"]
                if query == "":
                    continue

                if positive not in positive_doc_to_queries:
                    positive_doc_to_queries[positive] = []
                if positive not in docid_to_text:
                    docid_to_text[positive] = positive_text
                positive_doc_to_queries[positive].append(query)

            except Exception as e:
                continue

    positive_doc_to_queries = {
        k: (v if len(v) == N_Q_PER_DOC else v[:N_Q_PER_DOC])
        for k, v in positive_doc_to_queries.items()
        if len(v) >= N_Q_PER_DOC
    }

    # sanity check
    for document in positive_doc_to_queries:
        assert len(positive_doc_to_queries[document]) == N_Q_PER_DOC
        for query in positive_doc_to_queries[document]:
            assert isinstance(query, str) and query != ""

    for document in docid_to_text:
        assert (
            isinstance(docid_to_text[document], str) and docid_to_text[document] != ""
        )

    return positive_doc_to_queries, docid_to_text


def build_jsonl(docid2queries, docid2text, output_path):
    qid = 0
    with open(output_path, "w") as f_out:
        for docid, queries in tqdm(docid2queries.items()):
            positive_text = docid2text[docid]
            for query in queries:
                json_line = {
                    "query": query,
                    "positive": positive_text,
                    "positive_id": docid,
                    "query_id": qid,
                }
                f_out.write(json.dumps(json_line) + "\n")
                qid += 1


docid2queries, docid2text = process_pos_to_query(path_to_in)
build_jsonl(
    docid2queries,
    docid2text,
    "/data/user_data/jmcoelho/datasets/llama_generator/dpo_mates_8/processed.jsonl",
)
