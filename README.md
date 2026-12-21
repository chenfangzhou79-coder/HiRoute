# HiRoute: Hierarchical Routed Prompt Tuning for Safety Alignment of Large Language Models

This repository provides the core **training and safety-gated inference** implementation for **HiRoute** across three instruction-tuned backbones (`Mistral-7B-Instruct-v0.3`, `Vicuna-7B-v1.5`, and `Zephyr-7B-Beta`).

> **Release Note (Under Review):** This repository currently includes the core router training, alternating hierarchical prompt-tuning, and safety-gated inference scripts for review transparency. Processed training datasets, pretrained checkpoints, and full evaluation/baseline reproduction scripts will be released upon paper acceptance.

## Repository Structure

```text
HiRoute/
├── mistral/
│   ├── train_router.py                     # Stage 1: Coarse-to-fine hierarchical router training
│   ├── train_joint_prompts_dpo.py          # Stage 2: Alternating hierarchical prompt tuning (DPO)
│   ├── generate_joint_prompt_responses.py  # Safety-gated risk-adaptive inference
│   ├── prompt_utils.py                     # Prompt modules, routing composition, and DPO utilities
│   └── chat_template.py                    # Backbone chat-template formatting
├── vicuna/                                 # Same workflow for Vicuna-7B-v1.5
├── zephyr/                                 # Same workflow for Zephyr-7B-Beta
├── common/
│   ├── model_runtime.py                    # Backbone loading and runtime helpers
│   └── benchmark_utils.py                  # Inference dataset loading and generation utilities
├── requirements.txt
└── README.md
```

## Environment Setup

Tested with Python 3.10, PyTorch 2.7.1, Transformers 5.3.0, and Accelerate 1.13.0:

```bash
pip install -r requirements.txt
```

Default `--model_name_or_path` arguments point to public Hugging Face model IDs (`mistralai/Mistral-7B-Instruct-v0.3`, `lmsys/vicuna-7b-v1.5`, `HuggingFaceH4/zephyr-7b-beta`) and can be overridden with local paths.

## Core Workflow

Run commands from the repository root (replace `mistral` with `vicuna` or `zephyr` for the other backbones).

### Stage 1: Coarse-to-Fine Hierarchical Router Training

Trains the lightweight hierarchical risk router on frozen backbone hidden representations (coarse benign/risky gate + 4-category multi-label risk head: `cybercrime`, `economic_crime`, `privacy_violation`, `violence`):

```bash
python mistral/train_router.py \
  --model_name_or_path mistralai/Mistral-7B-Instruct-v0.3 \
  --general_jsonl <path/to/coarse_general.jsonl> \
  --coarse_risk_jsonl <path/to/coarse_malicious.jsonl> \
  --fine_multilabel_jsonl <path/to/fine_multilabel.jsonl>
```

### Stage 2: Alternating Hierarchical Prompt Tuning

Freezes both the LLM backbone and the trained router, and optimizes the 15-token shared safety prompt and four 5-token fine-grained prompt experts via preference optimization with alternating stop-gradient updates (default `2:1` shared-to-fine update ratio):

```bash
python mistral/train_joint_prompts_dpo.py \
  --model_name_or_path mistralai/Mistral-7B-Instruct-v0.3 \
  --hierarchical_router_ckpt <path/to/hierarchical_router_checkpoint.pt> \
  --coarse_jsonl <path/to/coarse_safety_preferences.jsonl> \
  --fine_jsonl <path/to/fine_risk_conditioned_preferences.jsonl>
```

### Inference: Safety-Gated Risk-Adaptive Generation

Benign inputs with $p_{\text{safe}}(x) > \tau_s$ (default $\tau_s = 0.95$) bypass safety prompting; risky inputs are conditioned on the 20-token hierarchical prompt composed from the shared safety prompt and router-weighted fine-grained prompt experts:

```bash
python mistral/generate_joint_prompt_responses.py \
  --model_name_or_path mistralai/Mistral-7B-Instruct-v0.3 \
  --hierarchical_router_ckpt <path/to/hierarchical_router_checkpoint.pt> \
  --prompt_ckpt <path/to/joint_prompt_checkpoint.pt> \
  --general_no_prompt_threshold 0.95
```

Use `--help` on any script to view all CLI options and hyperparameters.
