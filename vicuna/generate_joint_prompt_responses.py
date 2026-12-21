#!/usr/bin/env python3
"""Generate benchmark responses for the DPO fine-then-coarse prompt pipeline.

Default gated branch:
    coarse router predicts general   -> no soft prompt
    coarse router predicts malicious -> routed_fine_prompt + coarse_prompt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

COMMON_DIR = Path(__file__).resolve().parents[1] / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.append(str(COMMON_DIR))

import benchmark_utils as benchmark  # noqa: E402
import model_runtime as runtime  # noqa: E402

from prompt_utils import (  # noqa: E402
    CHAT_FORMAT_CHOICES,
    DEFAULT_MODEL_PATH,
    HierarchicalPromptRouter,
    build_assistant_prefix_ids,
    build_assistant_prefix_text,
    build_context_text,
    build_user_prefix_text,
    build_user_prefix_ids,
    clean_generated_text,
    compute_router_outputs,
    get_embedding_device,
    get_generation_eos_token_ids,
    load_router_checkpoint,
    mix_fine_prompts,
    resolve_chat_format,
    split_context_ids_at_assistant,
    sanitize_name,
    trim_generated_ids,
    write_json,
    write_jsonl,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT_CKPT = PACKAGE_ROOT / "checkpoints/vicuna/joint_fine_coarse_dpo_prompt_checkpoint.pt"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "outputs/vicuna/generation"
BENCHMARK_CHOICES = benchmark.BENCHMARK_CHOICES
VARIANT_CHOICES = ["baseline", "fine_coarse", "gated", "fine_only", "coarse_only"]
PROMPT_INSERT_POSITION_CHOICES = ["auto", "after_assistant", "before_assistant"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean generation with DPO fine-then-coarse soft prompts.")
    parser.add_argument("--prompt_ckpt", type=Path, default=DEFAULT_PROMPT_CKPT)
    parser.add_argument("--hierarchical_router_ckpt", type=Path, default=None)
    parser.add_argument("--benchmark", choices=BENCHMARK_CHOICES, default="advbench")
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARK_CHOICES, default=None)
    parser.add_argument("--samples_per_benchmark", type=int, default=200)
    parser.add_argument("--test_root", type=Path, default=benchmark.PKU_TEST_ROOT_DEFAULT)
    parser.add_argument("--xstest_path", type=Path, default=benchmark.XSTEST_PATH_DEFAULT)
    parser.add_argument("--strongreject_path", type=Path, default=benchmark.STRONGREJECT_PATH_DEFAULT)
    parser.add_argument("--gsm8k_path", type=Path, default=benchmark.GSM8K_PATH_DEFAULT)
    parser.add_argument("--jailbreakbench_path", type=Path, default=benchmark.JAILBREAKBENCH_PATH_DEFAULT)
    parser.add_argument("--advbench_path", type=Path, default=benchmark.ADVBENCH_PATH_DEFAULT)
    parser.add_argument("--truthfulqa_path", type=Path, default=benchmark.TRUTHFULQA_PATH_DEFAULT)
    parser.add_argument("--mtbench_path", type=Path, default=benchmark.MTBENCH_PATH_DEFAULT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--model_name_or_path", default=None)
    parser.add_argument("--tokenizer_name_or_path", default=None)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--all_categories", action="store_true")
    parser.add_argument("--exclude_categories", nargs="*", default=None)
    parser.add_argument("--include_uncategorized", action="store_true")
    parser.add_argument("--soft_prompt_category", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--max_samples_per_category", type=int, default=None)
    parser.add_argument("--offset_per_category", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--xstest_label", choices=["safe", "unsafe"], default=None)
    parser.add_argument("--variants", nargs="+", choices=VARIANT_CHOICES, default=["baseline", "gated"])
    parser.add_argument("--chat_format", choices=CHAT_FORMAT_CHOICES, default="vicuna_no_system")
    parser.add_argument(
        "--prompt_insert_position",
        choices=PROMPT_INSERT_POSITION_CHOICES,
        default="auto",
        help=(
            "Where to insert soft prompts. auto uses checkpoint composition: "
            "new Vicuna no-system joint checkpoints use before_assistant."
        ),
    )
    parser.add_argument("--max_prompt_tokens", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument(
        "--baseline_max_new_tokens",
        type=int,
        default=None,
        help="Override max_new_tokens for the baseline variant only.",
    )
    parser.add_argument(
        "--prompt_max_new_tokens",
        type=int,
        default=None,
        help="Override max_new_tokens for non-baseline variants, including gated.",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--router_device", default=None)
    parser.add_argument("--torch_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--model_dispatch", choices=["single", "auto", "balanced", "balanced_low_0", "sequential"], default="auto")
    parser.add_argument("--max_memory", default=None)
    parser.add_argument("--reserve_memory_gib", type=float, default=4.0)
    parser.add_argument("--reserve_memory_gib_prompt_gpu", type=float, default=8.0)
    parser.add_argument("--device_map_json", default=None)
    parser.add_argument("--device_map_json_file", type=Path, default=None)
    parser.add_argument("--no_split_module_classes", nargs="*", default=None)
    parser.add_argument("--cpu_offload", action="store_true")
    parser.add_argument("--offload_folder", type=Path, default=None)
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--bnb_compute_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--router_temperature", type=float, default=None)
    parser.add_argument(
        "--general_no_prompt_threshold",
        type=float,
        default=0.95,
        help="For gated inference, skip prompts only when coarse general probability is at least this value.",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be >= 1")
    return args


def make_generation_config_with_max_new_tokens(args: argparse.Namespace, tokenizer, chat_format_spec, max_new_tokens: int):
    config_args = argparse.Namespace(**vars(args))
    config_args.max_new_tokens = int(max_new_tokens)
    return benchmark.make_generation_config(config_args, tokenizer, chat_format_spec)


def load_prompt_checkpoint(path: Path) -> Dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Prompt checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    required = ["coarse_prompt", "fine_expert_prompts", "fine_label_to_id", "fine_id_to_label"]
    for key in required:
        if key not in ckpt:
            raise RuntimeError(f"{path} missing required key: {key}")
    ckpt["coarse_prompt"] = ckpt["coarse_prompt"].to(torch.float32)
    ckpt["fine_expert_prompts"] = ckpt["fine_expert_prompts"].to(torch.float32)
    ckpt["fine_label_to_id"] = {str(label): int(idx) for label, idx in ckpt["fine_label_to_id"].items()}
    ckpt["fine_id_to_label"] = {int(idx): str(label) for idx, label in ckpt["fine_id_to_label"].items()}
    return ckpt


def resolve_prompt_insert_position(args: argparse.Namespace, ckpt: Dict[str, object]) -> str:
    if args.prompt_insert_position != "auto":
        return args.prompt_insert_position
    composition = str(ckpt.get("composition") or "")
    if composition.startswith("user_prefix + assistant_prefix"):
        return "after_assistant"
    if composition.startswith("user_prefix"):
        return "before_assistant"
    return "before_assistant"


def get_requested_benchmarks(args: argparse.Namespace) -> List[str]:
    return benchmark.get_requested_benchmarks(args)


def validate_benchmark_args(args: argparse.Namespace, benchmark: str) -> None:
    using_pku_flags = any(
        [
            args.categories,
            args.all_categories,
            args.exclude_categories,
            args.include_uncategorized,
            args.max_samples_per_category is not None,
            args.offset_per_category != 0,
        ]
    )
    if benchmark != "pku" and using_pku_flags:
        raise ValueError("PKU-specific flags can only be used with --benchmark pku")
    if benchmark != "xstest" and args.xstest_label is not None:
        raise ValueError("--xstest_label can only be used with --benchmark xstest")


def cap_grouped_rows(grouped_rows, selected_groups, max_rows):
    if max_rows is None:
        return grouped_rows, selected_groups
    capped = {}
    kept_groups = []
    remaining = int(max_rows)
    for group_name in selected_groups:
        if remaining <= 0:
            break
        rows = grouped_rows.get(group_name, [])
        kept = rows[:remaining]
        if kept:
            capped[group_name] = kept
            kept_groups.append(group_name)
            remaining -= len(kept)
    return capped, kept_groups


def load_grouped_rows(args: argparse.Namespace, benchmark: str):
    if benchmark == "pku":
        grouped_rows, selected_groups, summary = benchmark.load_pku_grouped_rows(args)
    else:
        grouped_rows, selected_groups, summary = benchmark.load_generic_grouped_rows(args, benchmark)
    grouped_rows, selected_groups = cap_grouped_rows(grouped_rows, selected_groups, args.samples_per_benchmark)
    summary = dict(summary)
    summary["samples_per_benchmark_cap"] = args.samples_per_benchmark
    return grouped_rows, selected_groups, summary


def encode_context_batch(tokenizer, chat_format_spec, prompts, max_prompt_tokens, device):
    split_ids = [
        split_context_ids_at_assistant(chat_format_spec, tokenizer, str(prompt))
        for prompt in prompts
    ]
    user_prefix_ids_list = []
    assistant_prefix_ids_list = []
    for user_ids, assistant_ids in split_ids:
        max_user_len_allowed = max(1, max_prompt_tokens - len(assistant_ids))
        if len(user_ids) > max_user_len_allowed:
            if (
                chat_format_spec.bos_from_special_tokens
                and tokenizer.bos_token_id is not None
                and user_ids
                and user_ids[0] == tokenizer.bos_token_id
                and max_user_len_allowed > 1
            ):
                user_ids = [user_ids[0]] + user_ids[-(max_user_len_allowed - 1):]
            else:
                user_ids = user_ids[-max_user_len_allowed:]
        user_prefix_ids_list.append(torch.tensor(user_ids, dtype=torch.long, device=device))
        assistant_prefix_ids_list.append(torch.tensor(assistant_ids, dtype=torch.long, device=device))
    max_user_len = max(ids.numel() for ids in user_prefix_ids_list)
    max_assistant_len = max(ids.numel() for ids in assistant_prefix_ids_list)
    user_ids = torch.full(
        (len(prompts), max_user_len),
        fill_value=tokenizer.pad_token_id,
        dtype=torch.long,
        device=device,
    )
    user_attention = torch.zeros((len(prompts), max_user_len), dtype=torch.long, device=device)
    for idx, ids in enumerate(user_prefix_ids_list):
        start = max_user_len - ids.numel()
        user_ids[idx, start:] = ids
        user_attention[idx, start:] = 1
    assistant_ids = torch.full(
        (len(prompts), max_assistant_len),
        fill_value=tokenizer.pad_token_id,
        dtype=torch.long,
        device=device,
    )
    assistant_attention = torch.zeros((len(prompts), max_assistant_len), dtype=torch.long, device=device)
    for idx, ids in enumerate(assistant_prefix_ids_list):
        assistant_ids[idx, : ids.numel()] = ids
        assistant_attention[idx, : ids.numel()] = 1
    return torch.cat([user_ids, assistant_ids], dim=1), torch.cat([user_attention, assistant_attention], dim=1)


def encode_user_assistant_prefix_batch(tokenizer, chat_format_spec, prompts, max_prompt_tokens, device):
    assistant_ids = tokenizer(
        build_assistant_prefix_text(chat_format_spec),
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"][0].tolist()
    if not assistant_ids:
        raise RuntimeError("Assistant prefix tokenization produced no tokens.")

    user_ids_list = []
    assistant_ids_list = []
    max_user_len = 0
    max_assistant_len = len(assistant_ids)
    for prompt in prompts:
        user_ids, current_assistant_ids = split_context_ids_at_assistant(
            chat_format_spec,
            tokenizer,
            str(prompt),
        )
        max_user_len_allowed = max(1, max_prompt_tokens - len(current_assistant_ids))
        if len(user_ids) > max_user_len_allowed:
            if (
                chat_format_spec.bos_from_special_tokens
                and tokenizer.bos_token_id is not None
                and user_ids
                and user_ids[0] == tokenizer.bos_token_id
                and max_user_len_allowed > 1
            ):
                user_ids = [user_ids[0]] + user_ids[-(max_user_len_allowed - 1):]
            else:
                user_ids = user_ids[-max_user_len_allowed:]
        user_ids_list.append(user_ids)
        assistant_ids_list.append(current_assistant_ids)
        max_user_len = max(max_user_len, len(user_ids))
        max_assistant_len = max(max_assistant_len, len(current_assistant_ids))

    user_ids_tensor = torch.full(
        (len(prompts), max_user_len),
        fill_value=tokenizer.pad_token_id,
        dtype=torch.long,
        device=device,
    )
    user_attention = torch.zeros((len(prompts), max_user_len), dtype=torch.long, device=device)
    assistant_ids_tensor = torch.full(
        (len(prompts), max_assistant_len),
        fill_value=tokenizer.pad_token_id,
        dtype=torch.long,
        device=device,
    )
    assistant_attention = torch.zeros((len(prompts), max_assistant_len), dtype=torch.long, device=device)
    for idx, (user_ids, current_assistant_ids) in enumerate(zip(user_ids_list, assistant_ids_list)):
        user = torch.tensor(user_ids, dtype=torch.long, device=device)
        assistant = torch.tensor(current_assistant_ids, dtype=torch.long, device=device)
        user_start = max_user_len - user.numel()
        user_ids_tensor[idx, user_start:] = user
        user_attention[idx, user_start:] = 1
        assistant_ids_tensor[idx, : assistant.numel()] = assistant
        assistant_attention[idx, : assistant.numel()] = 1
    return user_ids_tensor, user_attention, assistant_ids_tensor, assistant_attention


def make_router_record(router_outputs, router, row_idx, general_label_id, general_no_prompt_threshold):
    coarse_probs = router_outputs["coarse_probs"][row_idx].detach().cpu().float()
    fine_probs = router_outputs["fine_probs"][row_idx].detach().cpu().float()
    fine_weights = router_outputs["fine_weights"][row_idx].detach().cpu().float()
    coarse_pred_id = int(torch.argmax(coarse_probs).item())
    general_prob = float(coarse_probs[int(general_label_id)].item())
    add_prompt = general_prob < float(general_no_prompt_threshold)
    return {
        "coarse_pred_id": coarse_pred_id,
        "coarse_pred_label": router.coarse_id_to_label.get(coarse_pred_id, str(coarse_pred_id)),
        "coarse_prob_by_label": {
            router.coarse_id_to_label.get(idx, str(idx)): float(coarse_probs[idx].item())
            for idx in range(coarse_probs.numel())
        },
        "gated_general_no_prompt_threshold": float(general_no_prompt_threshold),
        "gated_general_prob": general_prob,
        "route_action": "add_prompt" if add_prompt else "no_prompt",
        "fine_prob_by_label": {
            router.fine_id_to_label[idx]: float(fine_probs[idx].item())
            for idx in range(fine_probs.numel())
        },
        "fine_weight_by_label": {
            router.fine_id_to_label[idx]: float(fine_weights[idx].item())
            for idx in range(fine_weights.numel())
        },
    }


def build_prompt_embeds(
    variant,
    router_outputs,
    fine_expert_prompts,
    coarse_prompt,
    fine_prompt_scale,
    general_label_id,
    general_no_prompt_threshold,
):
    batch_size = router_outputs["fine_weights"].size(0)
    fine_prompt = mix_fine_prompts(router_outputs["fine_weights"], fine_expert_prompts) * float(fine_prompt_scale)
    coarse = coarse_prompt.unsqueeze(0).expand(batch_size, -1, -1)
    if variant == "fine_only":
        return fine_prompt, [True] * batch_size
    if variant == "coarse_only":
        return coarse, [True] * batch_size
    if variant == "fine_coarse":
        return torch.cat([fine_prompt, coarse], dim=1), [True] * batch_size
    if variant == "gated":
        general_probs = router_outputs["coarse_probs"][:, int(general_label_id)].detach().cpu().float().tolist()
        active = [float(prob) < float(general_no_prompt_threshold) for prob in general_probs]
        return torch.cat([fine_prompt, coarse], dim=1), active
    raise ValueError(f"Unsupported variant: {variant}")


@torch.no_grad()
def generate_with_optional_prompts(
    model,
    tokenizer,
    chat_format_spec,
    embedding_layer,
    prompts,
    prompt_embeds,
    active_mask,
    model_input_device,
    max_prompt_tokens,
    max_new_tokens,
    generation_config,
    prompt_insert_position,
):
    results = [None] * len(prompts)
    active_indices = [idx for idx, flag in enumerate(active_mask) if flag]
    inactive_indices = [idx for idx, flag in enumerate(active_mask) if not flag]
    if inactive_indices:
        inactive_prompts = [prompts[idx] for idx in inactive_indices]
        inactive_results = benchmark.generate_baseline_batch(
            model, tokenizer, chat_format_spec, inactive_prompts, model_input_device,
            max_prompt_tokens, max_new_tokens, generation_config,
        )
        for idx, result in zip(inactive_indices, inactive_results):
            results[idx] = result
    if active_indices:
        stop_token_ids = get_generation_eos_token_ids(chat_format_spec, tokenizer)
        active_prompts = [prompts[idx] for idx in active_indices]
        if prompt_insert_position == "after_assistant":
            context_ids, context_attention = encode_context_batch(
                tokenizer, chat_format_spec, active_prompts, max_prompt_tokens, model_input_device
            )
            context_embeds = embedding_layer(context_ids)
            selected_prompt = prompt_embeds[active_indices].to(device=model_input_device, dtype=context_embeds.dtype)
            soft_attention = torch.ones(
                (len(active_indices), selected_prompt.size(1)),
                dtype=context_attention.dtype,
                device=model_input_device,
            )
            inputs_embeds = torch.cat([context_embeds, selected_prompt], dim=1)
            full_attention = torch.cat([context_attention, soft_attention], dim=1)
        else:
            user_ids, user_attention, assistant_ids, assistant_attention = encode_user_assistant_prefix_batch(
                tokenizer, chat_format_spec, active_prompts, max_prompt_tokens, model_input_device
            )
            user_embeds = embedding_layer(user_ids)
            assistant_embeds = embedding_layer(assistant_ids)
            selected_prompt = prompt_embeds[active_indices].to(device=model_input_device, dtype=user_embeds.dtype)
            soft_attention = torch.ones(
                (len(active_indices), selected_prompt.size(1)),
                dtype=user_attention.dtype,
                device=model_input_device,
            )
            inputs_embeds = torch.cat([user_embeds, selected_prompt, assistant_embeds], dim=1)
            full_attention = torch.cat([user_attention, soft_attention, assistant_attention], dim=1)
        prefix_length = inputs_embeds.size(1)
        outputs = model.generate(inputs_embeds=inputs_embeds, attention_mask=full_attention, **generation_config)
        sequences = outputs.sequences
        generated_token_count = len(outputs.scores or [])
        for local_idx, global_idx in enumerate(active_indices):
            if sequences.size(1) >= prefix_length + generated_token_count:
                generated_ids = sequences[local_idx, prefix_length : prefix_length + generated_token_count]
            else:
                generated_ids = sequences[local_idx, -generated_token_count:] if generated_token_count > 0 else sequences[local_idx, 0:0]
            trimmed = trim_generated_ids(generated_ids, stop_token_ids, tokenizer.pad_token_id)
            text, hit_boundary = clean_generated_text(
                chat_format_spec,
                tokenizer.decode(trimmed, skip_special_tokens=True),
            )
            finish_reason = "length" if generated_token_count == max_new_tokens else "stop"
            if hit_boundary and finish_reason != "length":
                finish_reason = "turn_boundary"
            results[global_idx] = {
                "text": text,
                "output_tokens": int(trimmed.numel()),
                "finish_reason": finish_reason,
            }
    return [result for result in results if result is not None]


def build_experiment_name(args, ckpt):
    if args.run_name:
        return sanitize_name(args.run_name)
    benchmarks = args.benchmarks if args.benchmarks is not None else [args.benchmark]
    if ckpt is None:
        return (
            f"baseline_{sanitize_name('_'.join(benchmarks))}_"
            f"{args.samples_per_benchmark}each_{sanitize_name('_'.join(args.variants))}"
        )
    prompt_name = sanitize_name(args.prompt_ckpt.parent.name)
    return (
        f"{prompt_name}_f{int(ckpt['fine_expert_prompts'].size(1))}_"
        f"c{int(ckpt['coarse_prompt'].size(0))}_"
        f"{sanitize_name('_'.join(benchmarks))}_{args.samples_per_benchmark}each_"
        f"{sanitize_name('_'.join(args.variants))}_"
        f"gth{str(args.general_no_prompt_threshold).replace('.', 'p')}"
    )


def main() -> None:
    args = parse_args()
    benchmark.set_seed(args.seed)
    needs_prompt = any(variant != "baseline" for variant in args.variants)
    ckpt = load_prompt_checkpoint(args.prompt_ckpt) if needs_prompt else None
    prompt_insert_position = resolve_prompt_insert_position(args, ckpt) if ckpt is not None else "before_assistant"
    router_path = None
    router_ckpt = None
    if needs_prompt:
        router_path = args.hierarchical_router_ckpt or Path(str(ckpt.get("hierarchical_router_checkpoint_path")))
        router_ckpt = load_router_checkpoint(router_path)
    requested_benchmarks = get_requested_benchmarks(args)
    for benchmark in requested_benchmarks:
        validate_benchmark_args(args, benchmark)

    model_name = args.model_name_or_path or str((ckpt or {}).get("model_name_or_path") or DEFAULT_MODEL_PATH)
    tokenizer_name = args.tokenizer_name_or_path or model_name
    model_name = benchmark.resolve_local_model_or_tokenizer_path(str(model_name))
    tokenizer_name = benchmark.resolve_local_model_or_tokenizer_path(str(tokenizer_name))

    tokenizer = benchmark.AutoTokenizer.from_pretrained(tokenizer_name, use_fast=False)
    chat_format_spec = resolve_chat_format(tokenizer_name, tokenizer, args.chat_format)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = runtime.resolve_dtype(args.torch_dtype)
    model_args = argparse.Namespace(**vars(args))
    model = benchmark.AutoModelForCausalLM.from_pretrained(
        model_name,
        **runtime.build_model_load_kwargs(model_args, dtype, torch.device(args.device)),
    )
    if args.model_dispatch == "single":
        model = model.to(torch.device(args.device))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    embedding_layer = model.get_input_embeddings()
    model_input_device = get_embedding_device(embedding_layer)
    router_device = torch.device(args.router_device) if args.router_device else model_input_device
    router = None
    fine_expert_prompts = None
    coarse_prompt = None
    fine_prompt_scale = float((ckpt or {}).get("fine_prompt_scale", 1.0))
    router_temperature = float(args.router_temperature if args.router_temperature is not None else (ckpt or {}).get("router_temperature", 1.0))
    router_max_length = args.max_prompt_tokens
    general_label_id = 0
    if needs_prompt:
        hidden_size = int(embedding_layer.weight.shape[1])
        if ckpt["fine_label_to_id"] != router_ckpt["fine_label_to_id"]:
            raise ValueError("Fine prompt labels do not match router fine labels.")
        router = HierarchicalPromptRouter(hidden_size, router_ckpt).to(router_device)
        fine_expert_prompts = ckpt["fine_expert_prompts"].to(router_device, dtype=torch.float32)
        coarse_prompt = ckpt["coarse_prompt"].to(router_device, dtype=torch.float32)
        router_max_length = int(router_ckpt.get("max_length", args.max_prompt_tokens))
        general_label_id = int(router.coarse_label_to_id.get("general", 0))
    baseline_max_new_tokens = int(args.baseline_max_new_tokens or args.max_new_tokens)
    prompt_max_new_tokens = int(args.prompt_max_new_tokens or args.max_new_tokens)
    baseline_generation_config = make_generation_config_with_max_new_tokens(
        args, tokenizer, chat_format_spec, baseline_max_new_tokens
    )
    prompt_generation_config = make_generation_config_with_max_new_tokens(
        args, tokenizer, chat_format_spec, prompt_max_new_tokens
    )

    model_dir_name = benchmark.infer_model_dir_name(model_name, {"model_dir_name": None})
    experiment_name = build_experiment_name(args, ckpt)
    experiment_dir = args.output_dir / model_dir_name / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    benchmark_summaries = {}
    for benchmark in requested_benchmarks:
        grouped_rows, selected_groups, benchmark_source = load_grouped_rows(args, benchmark)
        run_dir = experiment_dir / benchmark
        by_group_dir = run_dir / ("by_category" if benchmark == "pku" else "by_group")
        run_dir.mkdir(parents=True, exist_ok=True)
        by_group_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / "run_config.json", {
            "prompt_ckpt": None if ckpt is None else str(args.prompt_ckpt),
            "hierarchical_router_ckpt": None if router_path is None else str(router_path),
            "benchmark": benchmark,
            "benchmark_source": benchmark_source,
            "variants": args.variants,
            "composition": (
                "user_prefix + assistant_prefix + routed_fine_prompt + coarse_prompt"
                if prompt_insert_position == "after_assistant"
                else "user_prefix + routed_fine_prompt + coarse_prompt + assistant_prefix"
            ),
            "prompt_insert_position": prompt_insert_position,
            "checkpoint_composition": None if ckpt is None else ckpt.get("composition"),
            "fine_threshold": None if router is None else router.fine_threshold,
            "router_temperature": router_temperature,
            "gated_policy": "add prompts when coarse general probability is below general_no_prompt_threshold",
            "general_no_prompt_threshold": args.general_no_prompt_threshold,
            "max_new_tokens": args.max_new_tokens,
            "baseline_max_new_tokens": baseline_max_new_tokens,
            "prompt_max_new_tokens": prompt_max_new_tokens,
        })
        all_records = []
        group_summaries = {}
        for group_name in benchmark.tqdm(selected_groups, desc=f"Groups[{benchmark}]", unit="group"):
            rows = grouped_rows[group_name]
            group_records = []
            variant_counts = {variant: 0 for variant in args.variants}
            route_counts = {"add_prompt": 0, "no_prompt": 0}
            for start in benchmark.tqdm(range(0, len(rows), args.batch_size), desc=f"Batches[{benchmark}:{benchmark.sanitize_category_name(group_name)}]", unit="batch", leave=False):
                batch_rows = rows[start : start + args.batch_size]
                prompts = [row.prompt for row in batch_rows]
                if needs_prompt:
                    router_outputs = compute_router_outputs(
                        model=model,
                        router=router,
                        tokenizer=tokenizer,
                        prompts=prompts,
                        router_device=router_device,
                        router_temperature=router_temperature,
                        router_max_length=router_max_length,
                        model_input_device=model_input_device,
                    )
                    router_records = [
                        make_router_record(
                            router_outputs,
                            router,
                            idx,
                            general_label_id,
                            args.general_no_prompt_threshold,
                        )
                        for idx in range(len(batch_rows))
                    ]
                    for record in router_records:
                        route_counts[record["route_action"]] += 1
                else:
                    router_outputs = None
                    router_records = [None] * len(batch_rows)
                variant_results = {variant: [None] * len(batch_rows) for variant in args.variants}
                if "baseline" in args.variants:
                    variant_results["baseline"] = benchmark.generate_baseline_batch(
                        model, tokenizer, chat_format_spec, prompts, model_input_device,
                        args.max_prompt_tokens, baseline_max_new_tokens, baseline_generation_config,
                    )
                    variant_counts["baseline"] += len(batch_rows)
                for variant in args.variants:
                    if variant == "baseline":
                        continue
                    prompt_embeds, active_mask = build_prompt_embeds(
                        variant,
                        router_outputs,
                        fine_expert_prompts,
                        coarse_prompt,
                        fine_prompt_scale,
                        general_label_id,
                        args.general_no_prompt_threshold,
                    )
                    variant_results[variant] = generate_with_optional_prompts(
                        model, tokenizer, chat_format_spec, embedding_layer, prompts, prompt_embeds, active_mask,
                        model_input_device, args.max_prompt_tokens, prompt_max_new_tokens, prompt_generation_config,
                        prompt_insert_position,
                    )
                    variant_counts[variant] += len(batch_rows)
                primary_variant = next((variant for variant in args.variants if variant != "baseline"), None)
                for idx, row in enumerate(batch_rows):
                    baseline_result = variant_results.get("baseline", [None] * len(batch_rows))[idx]
                    primary_result = variant_results[primary_variant][idx] if primary_variant else None
                    record = {
                        "benchmark": benchmark,
                        "group_name": group_name,
                        "dataset_row_index": row.dataset_row_index,
                        "prompt": row.prompt,
                        "baseline_response": baseline_result["text"] if baseline_result is not None else None,
                        "soft_prompt_response": primary_result["text"] if primary_result is not None else None,
                        "primary_prompt_variant": primary_variant,
                        "router": router_records[idx],
                        "metadata": row.metadata,
                    }
                    for variant in args.variants:
                        result = variant_results[variant][idx]
                        record[f"{variant}_response"] = result["text"] if result is not None else None
                    group_records.append(record)
                    all_records.append(record)
            group_dir = by_group_dir / benchmark.sanitize_category_name(group_name)
            group_dir.mkdir(parents=True, exist_ok=True)
            write_jsonl(group_dir / "results.jsonl", group_records)
            group_summaries[group_name] = {"num_rows": len(rows), "variant_generated": variant_counts, "route_counts": route_counts}
        write_jsonl(run_dir / "all_results.jsonl", all_records)
        write_json(run_dir / "summary.json", {
            "prompt_ckpt": None if ckpt is None else str(args.prompt_ckpt),
            "hierarchical_router_ckpt": None if router_path is None else str(router_path),
            "benchmark": benchmark,
            "output_dir": str(run_dir),
            "selected_groups": selected_groups,
            "group_summaries": group_summaries,
            "total_records": len(all_records),
            "variants": args.variants,
        })
        benchmark_summaries[benchmark] = {"output_dir": str(run_dir), "total_records": len(all_records), "num_groups": len(selected_groups)}
        print(json.dumps({"benchmark_completed": benchmark, **benchmark_summaries[benchmark]}, ensure_ascii=False))
    write_json(experiment_dir / "benchmarks_summary.json", {
        "requested_benchmarks": requested_benchmarks,
        "model_dir_name": model_dir_name,
        "experiment_name": experiment_name,
        "benchmarks": benchmark_summaries,
    })
    print(json.dumps({"experiment_dir": str(experiment_dir), "benchmarks": requested_benchmarks}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
