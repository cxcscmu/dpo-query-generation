import argparse
import json
import os
import random
from copy import deepcopy

# from clueweb22 import ClueWeb22Api
from role.query_generator import (
    query_generator,
    query_generator_simple,
    query_generator_simple_no_query_constraints,
    query_generator_simple_no_query_constraints_just_positive,
)
from runner import Runner
from utils import init_llm

from tqdm import tqdm


class DocumentPairSampler:
    def __init__(
        self,
        graph_file_path: str,
        clueweb22_base_path: str,
        starting_from: str = None,
        max_num_words: int = 512,
        shard_id: int = 0,
        num_shards: int = 1,
    ):
        self.graph_file_path = graph_file_path
        self.cw22_api = ClueWeb22Api(clueweb22_base_path)
        self.starting_from = starting_from
        self.max_num_words = max_num_words
        self.shard_id = shard_id
        self.num_shards = num_shards

    def _get_text_by_id(self, doc_id: str) -> str:
        doc = json.loads(self.cw22_api.get_clean_text(doc_id))
        return " ".join(doc["Clean-Text"].split(" ")[: self.max_num_words])

    def _formulate_pair(self, doc_a_id: str, doc_b_id: str) -> dict[str, str]:
        return {
            "doc_a": self._get_text_by_id(doc_a_id),
            "doc_b": self._get_text_by_id(doc_b_id),
            "logging": {
                "doc_a_id": doc_a_id,
                "doc_b_id": doc_b_id,
            },
        }

    def __iter__(self):
        current_doc_id = None
        targets = []
        cnt = 0
        with open(self.graph_file_path, "r") as f:
            # next(iter(f))
            if self.starting_from is not None:
                for line in f:
                    doc_id, _, _ = line.strip().split()
                    if doc_id == self.starting_from:
                        current_doc_id = doc_id
                        break
            for line in f:
                doc_id, target, _ = line.strip().split()
                if doc_id != current_doc_id:
                    if current_doc_id != self.starting_from:
                        if cnt % self.num_shards == self.shard_id:
                            yield self._formulate_pair(
                                current_doc_id, random.choice(targets)
                            )
                        cnt += 1
                    current_doc_id = doc_id
                    targets = []
                targets.append(target)


class InputSampler:
    def __init__(self, input_config: list[dict]):
        self.input_config = input_config

    def sample(self):
        sampled_input = {}
        for item in self.input_config:
            name = item["name"]
            options = [x["text"] for x in item["values"]]
            ratios = [x["ratio"] for x in item["values"]]
            sampled_input[name] = random.choices(options, weights=ratios, k=1)[0]
        return sampled_input


def fill_dict_with_data(dict_to_be_filled: dict, data: dict):
    filled_dict = deepcopy(dict_to_be_filled)
    for key, value in filled_dict.items():
        if isinstance(value, dict):
            filled_dict[key] = fill_dict_with_data(value, data)
        elif isinstance(value, str):
            filled_dict[key] = value.format(**data)
    return filled_dict


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--openai-api-key", type=str, default=None, help="OpenAI API key"
    )
    parser.add_argument(
        "--openai-base-url", type=str, default=None, help="OpenAI base URL"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/query_generation_config.json",
        help="Path to the generation config file",
    )
    parser.add_argument(
        "--starting_from",
        type=str,
        default=None,
        help="Starting from a specific document id",
    )
    parser.add_argument(
        "--no_format_instructions",
        action="store_true",
        help="Do not include format instructions in the input template",
    )
    parser.add_argument(
        "--shard_id",
        type=int,
        default=0,
        help="Shard ID",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="Number of shards",
    )
    args = parser.parse_args()

    args.openai_api_key = args.openai_api_key or os.environ.get("OPENAI_API_KEY")
    if not args.openai_api_key:
        raise ValueError("OpenAI API key must be provided")
    args.openai_base_url = args.openai_base_url or os.environ.get(
        "OPENAI_BASE_URL", "https://api.openai.com"
    )
    return args


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        config = json.load(f)
    llm = init_llm(
        args.openai_api_key, args.openai_base_url, config["model_cfg"]
    )

    N_GEN_PER_DOC = 1

    # doc_pair_sampler = DocumentPairSampler(
    #     graph_file_path=config["graph_file_path"],
    #     clueweb22_base_path=config["clueweb22_base_path"],
    #     starting_from=args.starting_from,
    #     shard_id=args.shard_id,
    #     num_shards=args.num_shards,
    # )

    output_filename = f"{config['write_to']}.shard_{args.shard_id}_of_{args.num_shards}"

    completed_examples = 0

    if os.path.exists(output_filename):
        with open(output_filename, "r") as h1:
            completed_examples = sum(1 for _ in h1) // N_GEN_PER_DOC
        print(
            f"File '{output_filename}' already exists with {completed_examples} entries. Resuming from there."
        )
    else:
        print(
            f"File '{output_filename}' does not exist. Starting sampling from the beginning."
        )

    doc_pair_sampler = PreSampledDocPairs(args.shard_id, skip=completed_examples)

    input_sampler = InputSampler(config["input"])
    runner = Runner(
        pipeline=(
            query_generator_simple if args.no_format_instructions else query_generator
        ),
        # pipeline=query_generator_simple_no_query_constraints_just_positive,
        # pipeline=query_generator_simple_no_query_constraints,
        llm=llm,
        no_format_instructions=args.no_format_instructions,
    )

    with open(output_filename, "a") as f:
        for data in tqdm(doc_pair_sampler, total=doc_pair_sampler.line_count):
            # print(data["logging"])
            for _ in range(N_GEN_PER_DOC):
                sampled_input = input_sampler.sample()
                sampled_input = fill_dict_with_data(sampled_input, data)
                try:
                    output = runner.invoke(sampled_input)
                except Exception as e:
                    print(f"Error: {e}. Skip.")
                    continue
                output = {
                    **output.dict(),
                    "metadata": {**sampled_input, "logging": data["logging"]},
                }
                f.write(json.dumps(output, ensure_ascii=False) + "\n")

            # f.flush()


class PreSampledDocPairs:
    def __init__(self, shard_id, skip=0):
        # self.file_path = f"/data/group_data/cx_group/query_generation_data/query_generation_llama_sample_750k_{str(shard_id).zfill(2)}"
        # self.file_path = f"/data/group_data/cx_group/query_generation_data/paper_release_data/20M_cweb_sample/selections/top-k/split/top-k-with-contrastive-example-{str(shard_id).zfill(2)}"
        # self.file_path = f"/data/group_data/cx_group/query_generation_data/paper_release_data/40M_cweb_sample/selections/ranker-dpo/random/split/random-with-contrastive-example-{str(shard_id).zfill(2)}"
        # self.file_path = f"/data/group_data/cx_group/query_generation_data/paper_release_data/40M_cweb_sample/selections/ranker-dpo/mab/split/mab-with-contrastive-example-{str(shard_id).zfill(2)}"
        self.file_path = f"/data/group_data/cx_group/query_generation_data/paper_release_data/40M_cweb_sample/selections/gpt-dpo/random/1M/split/random-with-contrastive-example-{str(shard_id).zfill(2)}"
        # self.file_path = f"/data/user_data/jmcoelho/datasets/llama_generator/beir_sample/input_for_query_generation/beir_sample_{str(shard_id).zfill(2)}"
        # self.file_path = (
        #     "/data/group_data/cx_group/query_generation_data/qual_sample.jsonl"
        # )
        self.skip = skip

        self.line_count = self._count_lines() - self.skip

        print(f"Sampling from: {self.file_path}")
        print(
            f"Skipping {self.skip} lines, for a total of {self.line_count} remaining examples."
        )

    def _count_lines(self) -> int:
        """Counts the total number of lines in the file."""
        with open(self.file_path, "r") as f:
            return sum(1 for _ in f)

    def _formulate_pair(
        self, doc_a: str, doc_b: str, doc_a_id: str, doc_b_id: str
    ) -> dict[str, str]:
        return {
            "doc_a": doc_a,
            "doc_b": doc_b,
            "logging": {
                "doc_a_id": doc_a_id,
                "doc_b_id": doc_b_id,
            },
        }

    def _formulate_pair_2(
        self,
        doc: str,
        doc_id: str,
    ) -> dict[str, str]:
        return {
            "doc": doc,
            "logging": {
                "doc_id": doc_id,
            },
        }

    def __iter__(self):
        with open(self.file_path, "r") as f:
            for _ in range(self.skip):
                next(f, None)

            for line in f:
                record = json.loads(line)
                doc_a = record["positive_document"]
                doc_b = record["negative_document"]
                doc_a_id = record["positive_document_id"]
                doc_b_id = record["negative_document_id"]

                yield self._formulate_pair(doc_a, doc_b, doc_a_id, doc_b_id)
                # yield self._formulate_pair_2(doc_a, doc_a_id)


def debug():
    args = parse_args()
    with open(args.config, "r") as f:
        config = json.load(f)
    llm = init_llm(
        args.openai_api_key, args.openai_base_url, config["model_cfg"]
    )

    doc_pair_sampler = DocumentPairSampler(
        graph_file_path=config["graph_file_path"],
        clueweb22_base_path=config["clueweb22_base_path"],
        starting_from=args.starting_from,
    )

    input_sampler = InputSampler(config["input"])
    runner = Runner(pipeline=query_generator, llm=llm)

    data = doc_pair_sampler._formulate_pair(
        "clueweb22-en0000-00-10387", "clueweb22-en0039-89-11531"
    )
    sampled_input = input_sampler.sample()
    sampled_input = fill_dict_with_data(sampled_input, data)
    output = runner.invoke(sampled_input)
    print(output.dict())


if __name__ == "__main__":
    main()
    # debug()
