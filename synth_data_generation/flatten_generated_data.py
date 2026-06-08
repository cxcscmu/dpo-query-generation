import argparse
import glob
import json

from tqdm import tqdm


def flatten_data(data: dict) -> dict[str]:
    return {
        "query": data["query"],
        "topic": data["topic"],
        "query_length": data["metadata"]["query_length"],
        "clarity": data["metadata"]["clarity"],
        "thought": data["thought"],
        "positive_document": data["metadata"]["doc_a"],
        "negative_document": data["metadata"]["doc_b"],
        "positive_document_id": data["metadata"]["logging"]["doc_a_id"],
        "negative_document_id": data["metadata"]["logging"]["doc_b_id"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_files", type=str)
    parser.add_argument("--output_file", type=str)
    args = parser.parse_args()

    input_files = glob.glob(args.input_files)
    input_data = []
    for input_file in input_files:
        with open(input_file, "r") as f:
            for line in f:
                input_data.append(json.loads(line))

    output_data = [flatten_data(data) for data in tqdm(input_data)]

    with open(args.output_file, "w") as f:
        for data in output_data:
            f.write(json.dumps(data) + "\n")


if __name__ == '__main__':
    main()
