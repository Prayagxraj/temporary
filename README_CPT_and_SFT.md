1# QAT16: COVID-19 Domain LLM Training Pipeline

A modular Python pipeline for training a **COVID-19 / medical-domain language model** based on **Llama 3.1 8B**. It performs **Continued Pre-Training (CPT)** on scientific/COVID-19 text, then **Instructional Fine-Tuning (SFT)** with a chat template for medical Q&A. The codebase was converted from the Jupyter notebook `train_model_QAT16_final.ipynb` into reusable modules and runnable scripts.

---

## Table of Contents

- [Objective](#objective)
- [Pipeline Overview](#pipeline-overview)
- [Requirements](#requirements)
- [Project Structure & File Usage](#project-structure--file-usage)
- [How to Run](#how-to-run)
- [Configuration](#configuration)
- [Input Data](#input-data)
- [Outputs](#outputs)
- [Optional: GGUF & Inference](#optional-gguf--inference)

---

## Objective

**Goal:** Produce a single model that:

1. **Understands COVID-19 and related medical content** (via CPT on domain text).
2. **Answers medical questions in a helpful, chat-style format** (via SFT on instruction/response pairs).

**Approach:**

- **CPT (Continued Pre-Training):** Train on chunked, deduplicated scientific text (e.g. from `new_covid.jsonl`) with LoRA (including `embed_tokens` and `lm_head`) to adapt the base model to the domain.
- **SFT (Instructional Fine-Tuning):** Load the CPT model, apply the Llama-3 chat template, and fine-tune on instruction/input/output triples (e.g. from `chatdoctor_healthcaremagic_train.jsonl`) so the model follows instructions and answers in a consistent format.

The final artifact is a **merged 16-bit Hugging Face model** suitable for inference or conversion to GGUF for deployment.

---

## Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  DATA PROCESSING (CPT)                                                        │
│  new_covid.jsonl → chunk → filter & dedup → EOS + split → pre-tokenize       │
│  Outputs: _covid_cache_*, covid19_data_chunked_deduped.jsonl, tokenized cache│
└─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  CPT TRAINING                                                                 │
│  Load Llama-3.1-8B → LoRA (r=32, embed_tokens+lm_head) → UnslothTrainer      │
│  Outputs: llama3.1-8b-covid-cpt-checkpoints/, llama3.1-8b-covid-cpt-bf16/   │
└─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  SFT DATA + TRAINING                                                          │
│  Load CPT model → Llama-3 chat template → load SFT JSONL → pre-tokenize      │
│  → SFTTrainer → save LoRA + merge                                            │
│  Outputs: llama3.1-8b-covid-sft-checkpoints/, sft-lora/, sft-merged-bf16/   │
└─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  INFERENCE / EXPORT                                                           │
│  HF inference (streaming or one-shot), or convert to GGUF for llama.cpp     │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Requirements

- **Python:** 3.10+ (recommended).
- **Hardware:** GPU with sufficient VRAM (e.g. A100 80GB for full BF16; adjust batch size / 4-bit in `config.py` for smaller GPUs).
- **Dependencies:** See [Requirements](#requirements) and `requirements.txt`. Install **Unsloth** and **PyTorch** according to Unsloth’s instructions (e.g. CUDA version).
- **Input files:**  
  - **CPT:** `new_covid.jsonl` (one JSON object per line with a `"text"` field).  
  - **SFT:** `chatdoctor_healthcaremagic_train.jsonl` with at least `instruction` and `output` (optional `input`). See [Input Data](#input-data).

---

## Project Structure & File Usage

| File | Purpose |
|------|--------|
| **`train_model_QAT16_final.py`** | Main entry point. Parses CLI and runs full pipeline, data-only, CPT-only, SFT-only, or inference. |
| **`config.py`** | Central configuration: model names, paths, LoRA hyperparameters, chunk/filter settings, cache and checkpoint paths. |
| **`model_loader.py`** | Load base or CPT model and tokenizer; apply LoRA for CPT or SFT (`load_base_model_and_tokenizer`, `get_peft_model_cpt`, `load_cpt_model_for_sft`). |
| **`data_chunking.py`** | Parallel chunking of raw papers into fixed-size token windows; uses a local tokenizer copy to avoid HF rate limits. Writes `_covid_cache_01_chunks_raw.jsonl`. |
| **`data_filtering.py`** | Filter and deduplicate chunks: exact + MD5 dedup, length/alpha/language/boilerplate filters, MinHash LSH near-dedup. Writes `_covid_cache_02_chunks_final.jsonl`. |
| **`data_dataset.py`** | Build HuggingFace dataset from final chunks: add EOS, token-budget cap, 90/10 train/val split, token counting. Writes `covid19_data_chunked_deduped.jsonl`. |
| **`data_tokenize_cache.py`** | Pre-tokenize CPT or SFT dataset with multiple workers and save to disk; load from cache on later runs. CPT cache: `_covid_tokenized_cache/`; SFT: `_sft_tokenized_cache/`. |
| **`cpt_trainer.py`** | Create Unsloth CPT trainer, resume from latest checkpoint, train, save merged 16-bit model. |
| **`sft_trainer.py`** | Llama-3 chat template, load/format SFT dataset, token-length profiling, SFTTrainer setup, train, save LoRA adapter and merged model. |
| **`eval_utils.py`** | Eval loss → perplexity; CPT completion spot-checks; SFT medical Q&A spot-checks. |
| **`gguf_utils.py`** | Convert HuggingFace model to GGUF (via `llama.cpp` script); run CPT/SFT GGUF inference examples. |
| **`inference.py`** | Streaming and non-streaming inference with the HF model (completion and chat). |
| **`run_cpt.py`** | CPT pipeline: data (optional) → dataset build → tokenize → train → save merged. Exposes `run_data_only()` for data-only runs. |
| **`run_sft.py`** | SFT pipeline: load CPT model → chat template → SFT data → tokenize → train → save LoRA + merged. |
| **`run_inference.py`** | Load final SFT model and run HF or GGUF inference; supports `--gguf`, `--model-path`, `--question`. |

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
# Install Unsloth + PyTorch per Unsloth docs, e.g.:
# pip install unsloth==2026.1.3 torch
```

### 2. Prepare input data

- Place **`new_covid.jsonl`** in the project root (one JSON object per line with key `"text"`).
- Place **`chatdoctor_healthcaremagic_train.jsonl`** in the project root for SFT (keys: `instruction`, `output`, and optionally `input`).

Paths and names can be changed in `config.py`.

### 3. Main entry point: `train_model_QAT16_final.py`

| Command | What it does |
|--------|----------------|
| `python train_model_QAT16_final.py` | **Full pipeline:** data processing → CPT training → SFT training. |
| `python train_model_QAT16_final.py --data-only` | **Data only:** chunk → filter → dataset build → pre-tokenize and cache. No model load, no training. Good for preparing data once or on a CPU-only node. |
| `python train_model_QAT16_final.py --cpt-only` | **CPT only:** run data (if needed) + CPT training, then exit. |
| `python train_model_QAT16_final.py --cpt-only --skip-data` | **CPT training only:** assume caches exist; build dataset from cache, load tokenized data, then train CPT. |
| `python train_model_QAT16_final.py --sft-only` | **SFT only:** load saved CPT model, run SFT data + training. Requires `llama3.1-8b-covid-cpt-bf16/` (or path set in config). |
| `python train_model_QAT16_final.py --inference` | **Inference:** load final SFT model and run a sample chat (HF). |
| `python train_model_QAT16_final.py --no-eval` | Skip evaluation (perplexity + spot-checks) after training. Can be combined with any of the above. |

### 4. Running stages separately (alternative to main script)

- **Data only (no GPU):**  
  `python run_cpt.py` is for the full CPT pipeline; for data-only, use:
  ```bash
  python train_model_QAT16_final.py --data-only
  ```
  which calls `run_data_only()` inside `run_cpt.py`.

- **CPT only:**  
  `python run_cpt.py` runs the full CPT pipeline (data + train). To train only with existing caches, use:
  ```bash
  python train_model_QAT16_final.py --cpt-only --skip-data
  ```

- **SFT only:**  
  ```bash
  python train_model_QAT16_final.py --sft-only
  ```

- **Inference:**  
  ```bash
  python train_model_QAT16_final.py --inference
  # or
  python run_inference.py
  python run_inference.py --gguf
  python run_inference.py --question "Your question here"
  ```

---

## Configuration

Edit **`config.py`** to change:

- **Models:** `BASE_MODEL_NAME`, `CPT_MERGED_DIR`, `SFT_MERGED_DIR`, etc.
- **CPT data:** `RAW_PAPERS_JSONL`, `CACHE_RAW_CHUNKS`, `CACHE_FINAL_CHUNKS`, `CHUNK_SIZE`, `OVERLAP`, `NUM_WORKERS`, `TOKEN_BUDGET_M`.
- **Filtering:** `JACCARD_THRESHOLD`, `MINHASH_NUM_PERM`, `MIN_TEXT_LEN`, `ALPHA_RATIO_THR`, etc.
- **LoRA:** `CPT_LORA_R`, `CPT_LORA_ALPHA`, `SFT_LORA_R`, `SFT_TARGET_MODULES`, etc.
- **Checkpoints:** `CPT_CHECKPOINT_DIR`, `SFT_CHECKPOINT_DIR`.
- **SFT data:** `SFT_DATASET_PATH`, `SFT_CACHE_TOKENIZED`.
- **GGUF:** `LLAMA_CPP_SCRIPT`, `CPT_GGUF_PATH`, `SFT_GGUF_PATH`.

---

## Input Data

### CPT: `new_covid.jsonl`

- **Format:** One JSON object per line.
- **Required field:** `"text"` (string), one document or concatenated paper text per line.
- Example line: `{"text": "Full paper or abstract text here..."}`

### SFT: `chatdoctor_healthcaremagic_train.jsonl`

- **Format:** One JSON object per line.
- **Required fields:** `instruction` (str), `output` (str).
- **Optional:** `input` (str); if missing, treated as empty.
- Example line: `{"instruction": "You are a medical assistant...", "input": "What is COVID-19?", "output": "COVID-19 is..."}`

---

## Outputs

| Stage | Output | Description |
|-------|--------|-------------|
| Data | `_covid_cache_01_chunks_raw.jsonl` | Raw chunks from papers. |
| Data | `_covid_cache_02_chunks_final.jsonl` | Filtered and deduplicated chunks. |
| Data | `covid19_data_chunked_deduped.jsonl` | Train+val combined with EOS; token budget applied. |
| Data | `_covid_tokenized_cache/` | Pre-tokenized CPT dataset (HuggingFace dataset on disk). |
| CPT | `llama3.1-8b-covid-cpt-checkpoints/` | Training checkpoints (e.g. `checkpoint-500`, …). |
| CPT | `llama3.1-8b-covid-cpt-bf16/` | Merged 16-bit CPT model (input for SFT). |
| SFT | `_sft_tokenized_cache/` | Pre-tokenized SFT dataset. |
| SFT | `llama3.1-8b-covid-sft-checkpoints/` | SFT training checkpoints. |
| SFT | `llama3.1-8b-covid-sft-lora/` | SFT LoRA adapter only. |
| SFT | `llama3.1-8b-covid-sft-merged-bf16/` | **Final merged 16-bit model** for inference or GGUF conversion. |

---

## Optional: GGUF & Inference

- **Convert to GGUF:** Use `llama.cpp` (clone repo, install deps), then run its `convert_hf_to_gguf.py` on `llama3.1-8b-covid-cpt-bf16` or `llama3.1-8b-covid-sft-merged-bf16`. Helpers and paths are in **`gguf_utils.py`** (`convert_cpt_to_gguf`, `convert_sft_to_gguf`); script path is set in `config.py` (`LLAMA_CPP_SCRIPT`).
- **GGUF inference:** After conversion, use **`run_inference.py --gguf`** or call `gguf_utils.run_sft_gguf_inference()` / `run_cpt_gguf_inference()` with the path to the `.gguf` file.
- **HF inference:** Use **`inference.py`** (streaming or one-shot) or **`run_inference.py`** (default loads the merged SFT model and runs a sample chat).

---

## Summary

- **Objective:** Train a COVID-19/medical domain chat model via CPT then SFT on Llama 3.1 8B.
- **Use:** Run data processing, CPT, and/or SFT via `train_model_QAT16_final.py` (or the individual `run_*.py` scripts).
- **File usage:** Config in `config.py`; data modules for chunking, filtering, dataset build, tokenize cache; model load in `model_loader.py`; training in `cpt_trainer.py` and `sft_trainer.py`; eval and GGUF in `eval_utils.py` and `gguf_utils.py`; inference in `inference.py` and `run_inference.py`.
- **Final pipeline:** Data → CPT training → SFT training → merged model in `llama3.1-8b-covid-sft-merged-bf16/`.
- **How to run:** Install deps, add `new_covid.jsonl` and `chatdoctor_healthcaremagic_train.jsonl`, then use the commands in [How to Run](#how-to-run).
