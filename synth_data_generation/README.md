# synth_data_generation/

The [top-level repo](../README.md) trains the *retriever*; this folder produces the
synthetic queries it consumes (`query_generator_llama.jsonl`) and the DPO-aligned
generator that produces them.


## Pipeline

### 1. Query generation (contrastive prompting, vLLM)
- [`query_generation.py`](query_generation.py) — core generator. Samples document pairs
  `(doc_a positive, doc_b negative)` and prompts the LLM to write a query relevant to
  `doc_a` but not `doc_b`. Input doc pairs come from pre-sampled
  `...-with-contrastive-example-NN` files (see `PreSampledDocPairs` paths inside).
- [`serve_and_inference.sh`](serve_and_inference.sh) — serves `Llama-3-8B + LoRA` via vLLM,
  then runs `query_generation.py` against it. Args: `<base_model> <lora> <config> <start_doc> <port_offset> <shards>`.
- [`clueweb22/`](clueweb22/) — `ClueWeb22Api` to read clean doc text by ID + raw→jsonl parsing.
- [`query_generation_merge.py`](query_generation_merge.py) — merges sharded output and
  dedups by positive doc → **`query_generator_llama.jsonl`** (the file the retriever
  pipeline reads).
- [`flatten_generated_data.py`](flatten_generated_data.py) — flatten generated records.

### 2. Build the DPO preference dataset (reward → pairs)
- **Ranker reward:** [`merge_queries_for_reranker.py`](dataprep_scripts/merge_queries_for_reranker.py)
  → score with bge cross-encoder (`../scripts/rerank.py`) →
  [`merge_queries_after_reranker.py`](dataprep_scripts/merge_queries_after_reranker.py) →
  [`merge_queries_for_dpo.py`](dataprep_scripts/merge_queries_for_dpo.py) builds the
  `(prompt, chosen, rejected)` TSV by sampling a higher-vs-lower reward query pair per doc
  (`select_random_score_pair_rr_only`).
- **GPT reward:** [`get_dpo_data_from_gpt.py`](dataprep_scripts/get_dpo_data_from_gpt.py) —
  prompts GPT-3.5 to pick best/worst of 5 queries per doc → preference labels → same TSV format.
- Hard-neg / format helpers: [`merge_queries_after_hns.py`](dataprep_scripts/merge_queries_after_hns.py),
  [`merge_queries_after_hns_single.py`](dataprep_scripts/merge_queries_after_hns_single.py),
  [`queries_from_train_to_jsonl.py`](dataprep_scripts/queries_from_train_to_jsonl.py),
  [`get_pairs_from_beir.py`](dataprep_scripts/get_pairs_from_beir.py).

### 3. DPO-train the generator
- [`dpo_query_generator.py`](dpo_query_generator.py) — TRL `DPOTrainer` over the TSV.
  Base = `Llama-3-8B-Instruct` + the SFT LoRA in [`lora/qg-llama-3/`](lora/qg-llama-3),
  trainable; 1 epoch, lr 1e-5, LoRA, DeepSpeed ([`deepspeed/ds.json`](deepspeed/ds.json)).
  Set `PATH_TO_TRIPLETS` / `OUTPATH` inside. [`dpo_query_generator.sh`](dpo_query_generator.sh)
  launches it on 8×L40S.
- Output → `M*_g` (e.g. `/data/user_data/jmcoelho/models/query_generators/dpo_gpt_pairs`,
  `.../dpo_ranker_random_pairs`). Then go back to step 1's `serve_and_inference.sh` with the
  new LoRA to regenerate aligned queries.

## Released generators (Hugging Face)
- [jmvcoelho/Llama-3-8B-Instruct-dpo-ranker](https://huggingface.co/jmvcoelho/Llama-3-8B-Instruct-dpo-ranker) — DPO-aligned generator M*_g (Ranker reward).
- [jmvcoelho/Llama-3-8B-Instruct-dpo-gpt](https://huggingface.co/jmvcoelho/Llama-3-8B-Instruct-dpo-gpt) — DPO-aligned generator M*_g (GPT reward).

Both are PEFT LoRA adapters on `meta-llama/Meta-Llama-3-8B-Instruct` (load with PEFT). The
un-aligned base generator M_g is the SFT adapter vendored at [`lora/qg-llama-3/`](lora/qg-llama-3).

- **Base generator M_g:** `Llama-3-8B-Instruct` + SFT adapter [`lora/qg-llama-3/`](lora/qg-llama-3).


## Acknowledgements

Base model and harness: [Shi Yu](https://yu-shi.github.io/)