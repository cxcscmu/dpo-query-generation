# Aligning Web Query Generation with Ranking Objectives via Direct Preference Optimization

Code for [[arXiv:2505.19307](https://arxiv.org/abs/2505.19307)]

This repository is a fork of [Tevatron v2](./tevatron.README.md) (framework code under
[`src/tevatron`](src/tevatron)). All paper-specific code lives in
[`experiments/`](experiments) and [`scripts/`](scripts).

## TL;DR

Instead of *filtering* noisy LLM-generated training queries post-hoc, we fold the
ranking signal **into** the query generator via DPO, so it learns to produce queries
that maximize downstream retrieval. Two reward variants: a cross-encoder re-ranker
(**Ranker-DPO**) and GPT list-wise selection (**GPT-DPO**). A 0.5B Qwen retriever
trained on the resulting synthetic data beats larger open-source baselines on MS MARCO
and TREC-DL.

> This top level repo trains the **retriever** (Stages 0–6 below). The
> **query generation + generator-DPO** part lives in
> [`synth_data_generation/`](synth_data_generation). It produces the
> `query_generator_llama.jsonl` files the retriever pipeline consumes.
> See [`synth_data_generation/README.md`](synth_data_generation/README.md).
> The `scripts/merge_generated_for_dpo*.py` here are retriever-side equivalents of that
> folder's DPO data builders.

## Pipeline

### Stage 0 — Data prep / format conversion
| Script | Purpose |
|---|---|
| [`scripts/parse_clueweb_to_jsonl.py`](scripts/parse_clueweb_to_jsonl.py) | ClueWeb22 raw → `{docid,text,title}` jsonl + ID-mapper pickle |
| [`scripts/marco_corpus_tsv_to_jsonl.py`](scripts/marco_corpus_tsv_to_jsonl.py), [`scripts/marco_queries_tsv_to_jsonl.py`](scripts/marco_queries_tsv_to_jsonl.py) | MARCO TSV → jsonl |
| [`scripts/parse_minicpm_queries.py`](scripts/parse_minicpm_queries.py) | Extract queries/positives from MiniCPM-embedding data |

### Stage 1 — DPO preference data (reward → preference pairs)
| Script | Purpose |
|---|---|
| [`scripts/rerank.py`](scripts/rerank.py) | **Ranker reward** — `bge-reranker-v2-m3` scores `(q,d)` pairs |
| [`scripts/score_embeddings.py`](scripts/score_embeddings.py) | Alt. reward — dot-product `(q,d)` from precomputed embeddings |
| [`scripts/merge_generated_for_dpo.py`](scripts/merge_generated_for_dpo.py) | **Ranker-DPO** preference TSV: per doc, max-reward query = `chosen`, min = `rejected` |
| [`scripts/merge_generated_for_dpo_from_gpt.py`](scripts/merge_generated_for_dpo_from_gpt.py) | **GPT-DPO** preference TSV from GPT best/worst labels |

*(The output TSV feeds generator DPO training — see [`synth_data_generation/`](synth_data_generation).)*

### Stage 2 — Retriever pretraining (Masked Next Token Prediction)
| Script | Purpose |
|---|---|
| [`experiments/qwen/pretrain_qwen.sh`](experiments/qwen/pretrain_qwen.sh) | Qwen2.5-0.5B, bidirectional attention + masked-next-token-prediction → base retriever `Qwen2.5-0.5B-bidirectional-attn-mntp` |

### Stage 3 — Retriever fine-tuning on synthetic queries

One driver runs it end-to-end (process queries → encode → search → mine hard negatives → train → eval):
**[`experiments/ranker_dpo_train_retriever_fixed_neg_pool.sh`](experiments/ranker_dpo_train_retriever_fixed_neg_pool.sh)**. Set:
- `GENERATOR`: which generator's queries to train on — `ranker-dpo` or `gpt-dpo` (DPO-aligned → **Table 1**)
- `N_DOCS`: training-set size — `1M` (Table 1) or `750K` (Fig 2 scaling point).

Defaults `SELECTION=random` and `PARSING_STRATEGY=gecko` (hard-negative parsing) match the paper.


### Stage 4 — Evaluation
| Script | Benchmark |
|---|---|
| [`experiments/qwen/inference_marco_docs_full.sh`](experiments/qwen/inference_marco_docs_full.sh) | MS MARCO Doc (MRR@100) |
| [`experiments/qwen/inference_marco_passage_{corpus,queries,search}.sh`](experiments/qwen) | MS MARCO Passage + TREC-DL 19/20 (nDCG@10) |
| [`experiments/qwen/inference_beir_*.sh`](experiments/qwen) | BEIR |
| [`scripts/eval_trec.py`](scripts/eval_trec.py), [`scripts/eval_beir.sh`](scripts/eval_beir.sh), [`scripts/reduce_results.py`](scripts/reduce_results.py) | Metrics / shard merge |

### Stage 5 — Baselines (Table 1)
[`experiments/contriever`](experiments/contriever) · [`experiments/e5_large`](experiments/e5_large) ·
[`experiments/minicpm_embedding`](experiments/minicpm_embedding) · [`experiments/webdro`](experiments/webdro)
— MARCO doc + passage inference for each baseline.


## Models (Hugging Face)

| Repo | Role |
|---|---|
| [jmvcoelho/Qwen2.5-0.5B-retriever-ranker-dpo-1M](https://huggingface.co/jmvcoelho/Qwen2.5-0.5B-retriever-ranker-dpo-1M) | **Table 1 — Ranker-DPO** retriever |
| [jmvcoelho/Qwen2.5-0.5B-retriever-gpt-dpo-1M](https://huggingface.co/jmvcoelho/Qwen2.5-0.5B-retriever-gpt-dpo-1M) | **Table 1 — GPT-DPO** retriever |
| [jmvcoelho/Qwen2.5-0.5B-bidirectional-attn-mntp](https://huggingface.co/jmvcoelho/Qwen2.5-0.5B-bidirectional-attn-mntp) | MNTP base retriever (fine-tuning start point) |
| [jmvcoelho/Qwen2.5-0.5B-bidirectional-attn-avg-pool-mntp-finetune-neg-sampler](https://huggingface.co/jmvcoelho/Qwen2.5-0.5B-bidirectional-attn-avg-pool-mntp-finetune-neg-sampler) | negative-mining / corpus encoder |
| [jmvcoelho/Llama-3-8B-Instruct-dpo-ranker](https://huggingface.co/jmvcoelho/Llama-3-8B-Instruct-dpo-ranker) | DPO-aligned query generator (Ranker reward) |
| [jmvcoelho/Llama-3-8B-Instruct-dpo-gpt](https://huggingface.co/jmvcoelho/Llama-3-8B-Instruct-dpo-gpt) | DPO-aligned query generator (GPT reward) |

The Qwen retrievers use a custom architecture — load with `trust_remote_code=True`, mean-pool, then
L2-normalize (cosine/dot). The un-aligned base generator (SFT adapter) is vendored at
[`synth_data_generation/lora/qg-llama-3`](synth_data_generation/lora/qg-llama-3).

## Data

The released models (above) are openly available. For the synthetic data, each query is generated from a positive/negative document pair drawn from [ClueWeb22](https://lemurproject.org/clueweb22/), which is licensed. 

If you hold a ClueWeb22 license and need the synthetic queries together with the positive/negative documents, email **jmcoelho@andrew.cmu.edu**.
