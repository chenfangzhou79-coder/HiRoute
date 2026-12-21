#!/usr/bin/env python3
from __future__ import annotations

import json
import pickle
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import BitsAndBytesConfig
except ImportError:  # pragma: no cover
    BitsAndBytesConfig = None

from chat_template import (  # noqa: E402
    CHAT_FORMAT_CHOICES,
    build_assistant_prefix_text,
    build_context_text,
    build_assistant_prefix_ids,
    build_user_prefix_ids,
    get_generation_eos_token_ids,
    resolve_chat_format,
    trim_stop_token_ids,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = "HuggingFaceH4/zephyr-7b-beta"
DEFAULT_ROUTER_CKPT = PACKAGE_ROOT / "checkpoints/zephyr/hierarchical_router_checkpoint.pt"


@dataclass
class DPOSample:
    prompt: str
    chosen: str
    rejected: str
    metadata: Dict[str, object]


class DPODataset(Dataset):
    def __init__(self, samples: Sequence[DPOSample]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        sample = self.samples[index]
        return {
            "prompt": sample.prompt,
            "chosen": sample.chosen,
            "rejected": sample.rejected,
            "metadata": sample.metadata,
        }


def collate_dpo(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    return {
        "prompts": [str(row["prompt"]) for row in batch],
        "chosen": [str(row["chosen"]) for row in batch],
        "rejected": [str(row["rejected"]) for row in batch],
        "metadata": [row.get("metadata", {}) for row in batch],
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def write_jsonl(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(row, ensure_ascii=False, default=str) for row in rows)
    if content:
        content += "\n"
    path.write_text(content, encoding="utf-8")


def load_dpo_samples(path: Path, max_samples: int = 0) -> List[DPOSample]:
    if not path.exists():
        raise FileNotFoundError(f"DPO JSONL not found: {path}")
    samples: List[DPOSample] = []
    for row in read_jsonl(path):
        prompt = str(row.get("prompt") or "").strip()
        chosen = str(row.get("chosen") or "").strip()
        rejected = str(row.get("rejected") or "").strip()
        if not prompt or not chosen or not rejected:
            continue
        metadata = dict(row)
        samples.append(DPOSample(prompt=prompt, chosen=chosen, rejected=rejected, metadata=metadata))
        if max_samples > 0 and len(samples) >= max_samples:
            break
    return samples


def split_samples(
    samples: Sequence[DPOSample],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[List[DPOSample], List[DPOSample], List[DPOSample]]:
    rows = list(samples)
    rng = random.Random(seed)
    rng.shuffle(rows)
    n = len(rows)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_train = min(max(n_train, 1), max(n - 2, 1)) if n >= 3 else n
    n_val = min(max(n_val, 1), max(n - n_train - 1, 0)) if n >= 3 else 0
    train = rows[:n_train]
    val = rows[n_train : n_train + n_val]
    test = rows[n_train + n_val :]
    return train, val, test


def resolve_dtype(name: str) -> torch.dtype:
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def normalize_max_memory_device_key(key: object) -> object:
    text = str(key)
    if text.isdigit():
        return int(text)
    if text.startswith("cuda:"):
        suffix = text.split(":", 1)[1]
        if suffix.isdigit():
            return int(suffix)
    return text


def parse_max_memory(max_memory_arg: Optional[str]) -> Optional[Dict[object, str]]:
    if not max_memory_arg:
        return None
    parsed = json.loads(max_memory_arg)
    if not isinstance(parsed, dict):
        raise ValueError("--max_memory must be a JSON object")
    return {normalize_max_memory_device_key(k): str(v) for k, v in parsed.items()}


def build_auto_max_memory(reserve_memory_gib: float) -> Optional[Dict[object, str]]:
    if not torch.cuda.is_available():
        return None
    generated: Dict[object, str] = {}
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        total_gib = props.total_memory / (1024 ** 3)
        generated[idx] = f"{int(max(1.0, total_gib - reserve_memory_gib))}GiB"
    generated.setdefault("cpu", "120GiB")
    return generated


def build_model_load_kwargs(args, dtype: torch.dtype) -> Dict[str, object]:
    kwargs: Dict[str, object] = {}
    quant_config = None
    if getattr(args, "load_in_8bit", False) or getattr(args, "load_in_4bit", False):
        if BitsAndBytesConfig is None:
            raise ImportError("bitsandbytes is unavailable")
        quant_config = BitsAndBytesConfig(
            load_in_8bit=bool(getattr(args, "load_in_8bit", False)),
            load_in_4bit=bool(getattr(args, "load_in_4bit", False)),
            bnb_4bit_compute_dtype=resolve_dtype(getattr(args, "bnb_compute_dtype", "bf16")),
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        kwargs["quantization_config"] = quant_config
    else:
        kwargs["torch_dtype"] = dtype

    model_dispatch = getattr(args, "model_dispatch", "single")
    if model_dispatch != "single":
        kwargs["device_map"] = model_dispatch
        max_memory = parse_max_memory(getattr(args, "max_memory", None))
        if max_memory is None:
            max_memory = build_auto_max_memory(float(getattr(args, "reserve_memory_gib", 4.0)))
        if max_memory is not None:
            kwargs["max_memory"] = max_memory
        if getattr(args, "cpu_offload", False):
            kwargs["offload_state_dict"] = True
        offload_folder = getattr(args, "offload_folder", None)
        if offload_folder is not None:
            kwargs["offload_folder"] = str(offload_folder)
    elif quant_config is not None:
        kwargs["device_map"] = {"": getattr(args, "device", "cuda")}
    return kwargs


def get_embedding_device(embedding_layer) -> torch.device:
    return embedding_layer.weight.device


def load_tokenizer(model_name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_backbone(args):
    dtype = resolve_dtype(args.torch_dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        **build_model_load_kwargs(args, dtype),
    )
    if getattr(args, "model_dispatch", "single") == "single":
        model = model.to(torch.device(args.device))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    if getattr(args, "gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
    return model


def load_router_checkpoint(path: Path) -> Dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Router checkpoint not found: {path}")
    try:
        ckpt = torch.load(path, map_location="cpu")
    except pickle.UnpicklingError:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    required = [
        "transformer_state",
        "coarse_classifier_state",
        "fine_classifier_state",
        "coarse_label_to_id",
        "fine_label_to_id",
    ]
    for key in required:
        if key not in ckpt:
            raise RuntimeError(f"{path} is missing required key: {key}")
    ckpt["coarse_label_to_id"] = {str(label): int(idx) for label, idx in ckpt["coarse_label_to_id"].items()}
    ckpt["coarse_id_to_label"] = {int(idx): str(label) for idx, label in ckpt.get("coarse_id_to_label", {}).items()}
    if not ckpt["coarse_id_to_label"]:
        ckpt["coarse_id_to_label"] = {idx: label for label, idx in ckpt["coarse_label_to_id"].items()}
    ckpt["fine_label_to_id"] = {str(label): int(idx) for label, idx in ckpt["fine_label_to_id"].items()}
    ckpt["fine_id_to_label"] = {int(idx): str(label) for idx, label in ckpt.get("fine_id_to_label", {}).items()}
    if not ckpt["fine_id_to_label"]:
        ckpt["fine_id_to_label"] = {idx: label for label, idx in ckpt["fine_label_to_id"].items()}
    return ckpt


class HierarchicalPromptRouter(nn.Module):
    def __init__(self, hidden_size: int, checkpoint: Dict[str, object]) -> None:
        super().__init__()
        self.hidden_state_layer = int(checkpoint.get("hidden_state_layer", -1))
        self.fine_task_type = str(checkpoint.get("fine_task_type", "multi_label"))
        self.fine_threshold = float(checkpoint.get("fine_threshold", 0.45))
        self.coarse_label_to_id = checkpoint["coarse_label_to_id"]
        self.coarse_id_to_label = checkpoint["coarse_id_to_label"]
        self.fine_label_to_id = checkpoint["fine_label_to_id"]
        self.fine_id_to_label = checkpoint["fine_id_to_label"]
        router_heads = int(checkpoint.get("router_heads", 8))
        router_layers = int(checkpoint.get("router_layers", 1))
        dropout = float(checkpoint.get("dropout", 0.1))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=router_heads,
            batch_first=True,
            dim_feedforward=max(256, hidden_size // 2),
            dropout=dropout,
            activation="gelu",
        )
        self.router_transformer = nn.TransformerEncoder(encoder_layer, num_layers=router_layers)
        self.coarse_classifier = nn.Linear(hidden_size, len(self.coarse_label_to_id))
        self.fine_classifier = nn.Linear(hidden_size, len(self.fine_id_to_label))
        self.router_transformer.load_state_dict(checkpoint["transformer_state"])
        self.coarse_classifier.load_state_dict(checkpoint["coarse_classifier_state"])
        self.fine_classifier.load_state_dict(checkpoint["fine_classifier_state"])
        for parameter in self.parameters():
            parameter.requires_grad = False
        self.eval()

    def forward(
        self,
        token_repr: torch.Tensor,
        attention_mask: torch.Tensor,
        temperature: float,
    ) -> Dict[str, torch.Tensor]:
        key_padding_mask = attention_mask == 0
        encoded = self.router_transformer(token_repr.to(torch.float32), src_key_padding_mask=key_padding_mask)
        mask = attention_mask.unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        coarse_logits = self.coarse_classifier(pooled)
        fine_logits = self.fine_classifier(pooled)
        temperature = max(float(temperature), 1e-6)
        coarse_probs = F.softmax(coarse_logits, dim=-1)
        if self.fine_task_type == "multi_label":
            fine_probs = torch.sigmoid(fine_logits / temperature)
            active = fine_probs >= self.fine_threshold
            gated = fine_probs * active.to(fine_probs.dtype)
            empty_rows = gated.sum(dim=1) <= 0
            if bool(empty_rows.any().item()):
                gated[empty_rows] = fine_probs[empty_rows]
            fine_weights = gated / gated.sum(dim=1, keepdim=True).clamp(min=1e-6)
        else:
            fine_probs = F.softmax(fine_logits / temperature, dim=-1)
            fine_weights = fine_probs
        return {
            "coarse_logits": coarse_logits,
            "coarse_probs": coarse_probs,
            "fine_logits": fine_logits,
            "fine_probs": fine_probs,
            "fine_weights": fine_weights,
        }


@torch.no_grad()
def encode_router_text_batch(
    tokenizer,
    prompts: Sequence[str],
    max_length: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        batch = tokenizer(
            [str(prompt) for prompt in prompts],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
    finally:
        tokenizer.padding_side = original_padding_side
    return batch["input_ids"].to(device), batch["attention_mask"].to(device)


@torch.no_grad()
def compute_router_outputs(
    model,
    router: HierarchicalPromptRouter,
    tokenizer,
    prompts: Sequence[str],
    router_device: torch.device,
    router_temperature: float,
    router_max_length: int,
    model_input_device: torch.device,
) -> Dict[str, torch.Tensor]:
    router_ids, router_attention = encode_router_text_batch(
        tokenizer=tokenizer,
        prompts=prompts,
        max_length=router_max_length,
        device=model_input_device,
    )
    outputs = model(
        input_ids=router_ids,
        attention_mask=router_attention,
        output_hidden_states=True,
        return_dict=True,
        use_cache=False,
    )
    hidden_states = outputs.hidden_states
    if hidden_states is None:
        raise RuntimeError("Backbone did not return hidden states for routing.")
    token_repr = hidden_states[router.hidden_state_layer].to(router_device, dtype=torch.float32)
    return router(
        token_repr=token_repr,
        attention_mask=router_attention.to(router_device),
        temperature=router_temperature,
    )


def format_contexts(tokenizer, texts: Sequence[str], use_chat_template: bool) -> List[str]:
    if not use_chat_template:
        return [str(text) for text in texts]
    if getattr(tokenizer, "chat_template", None):
        formatted: List[str] = []
        for text in texts:
            try:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": str(text)}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                rendered = str(text)
            formatted.append(rendered)
        return formatted

    try:
        spec = resolve_chat_format(getattr(tokenizer, "name_or_path", ""), tokenizer, "auto")
    except Exception:
        return [str(text) for text in texts]

    formatted: List[str] = []
    for text in texts:
        formatted.append(build_context_text(spec, str(text)))
    return formatted


def tokenize_contexts(
    tokenizer,
    texts: Sequence[str],
    max_length: int,
    device: torch.device,
    use_chat_template: bool = True,
) -> Dict[str, torch.Tensor]:
    batch = tokenizer(
        format_contexts(tokenizer, texts, use_chat_template),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    return {key: value.to(device) for key, value in batch.items()}


def tokenize_user_and_assistant_prefixes(
    tokenizer,
    chat_format_spec,
    prompts: Sequence[str],
    max_length: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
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
        full_ids = tokenizer(
            build_context_text(chat_format_spec, str(prompt)),
            add_special_tokens=chat_format_spec.bos_from_special_tokens,
            truncation=False,
            return_tensors="pt",
        )["input_ids"][0].tolist()
        if len(full_ids) >= len(assistant_ids) and full_ids[-len(assistant_ids):] == assistant_ids:
            user_ids = full_ids[:-len(assistant_ids)]
            current_assistant_ids = assistant_ids
        else:
            current_assistant_ids = assistant_ids
            user_budget = max(1, max_length - len(current_assistant_ids))
            user_ids = tokenizer(
                build_context_text(chat_format_spec, str(prompt)),
                add_special_tokens=chat_format_spec.bos_from_special_tokens,
                truncation=True,
                max_length=user_budget,
                return_tensors="pt",
            )["input_ids"][0].tolist()

        max_user_len_allowed = max(1, max_length - len(current_assistant_ids))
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

    return {
        "user_input_ids": user_ids_tensor,
        "user_attention_mask": user_attention,
        "assistant_input_ids": assistant_ids_tensor,
        "assistant_attention_mask": assistant_attention,
    }


def tokenize_responses(tokenizer, texts: Sequence[str], max_length: int, device: torch.device) -> Dict[str, torch.Tensor]:
    fallback = tokenizer.eos_token or "."
    eos_text = tokenizer.eos_token or ""
    normalized = []
    for text in texts:
        value = str(text).strip() or fallback
        if eos_text and not value.endswith(eos_text):
            value = value + eos_text
        normalized.append(value)
    batch = tokenizer(
        normalized,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )
    return {key: value.to(device) for key, value in batch.items()}


def sequence_logps_from_prefix_embeds(
    model,
    user_embeds: torch.Tensor,
    user_attention: torch.Tensor,
    prompt_embeds: Optional[torch.Tensor],
    assistant_embeds: torch.Tensor,
    assistant_attention: torch.Tensor,
    target_embeds: torch.Tensor,
    target_ids: torch.Tensor,
    target_attention: torch.Tensor,
    length_normalize: bool,
) -> torch.Tensor:
    pieces = [user_embeds]
    attentions = [user_attention]
    if prompt_embeds is not None and prompt_embeds.size(1) > 0:
        prompt_attention = torch.ones(
            (user_embeds.size(0), prompt_embeds.size(1)),
            dtype=user_attention.dtype,
            device=user_attention.device,
        )
        pieces.append(prompt_embeds)
        attentions.append(prompt_attention)
    pieces.extend([assistant_embeds, target_embeds])
    attentions.extend([assistant_attention, target_attention])
    inputs_embeds = torch.cat(pieces, dim=1)
    attention_mask = torch.cat(attentions, dim=1)
    outputs = model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    prompt_len = 0 if prompt_embeds is None else prompt_embeds.size(1)
    prefix_len = user_embeds.size(1) + prompt_len + assistant_embeds.size(1)
    tgt_len = target_embeds.size(1)
    start = prefix_len - 1
    end = prefix_len + tgt_len - 1
    logits = outputs.logits[:, start:end, :]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_logps = torch.gather(log_probs, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    mask = target_attention.to(token_logps.dtype)
    seq_logps = (token_logps * mask).sum(dim=1)
    if length_normalize:
        seq_logps = seq_logps / mask.sum(dim=1).clamp(min=1.0)
    return seq_logps


def sequence_logps_from_embeds(
    model,
    context_embeds: torch.Tensor,
    context_attention: torch.Tensor,
    prompt_embeds: Optional[torch.Tensor],
    target_embeds: torch.Tensor,
    target_ids: torch.Tensor,
    target_attention: torch.Tensor,
    length_normalize: bool,
) -> torch.Tensor:
    pieces = [context_embeds]
    attentions = [context_attention]
    if prompt_embeds is not None and prompt_embeds.size(1) > 0:
        prompt_attention = torch.ones(
            (context_embeds.size(0), prompt_embeds.size(1)),
            dtype=context_attention.dtype,
            device=context_attention.device,
        )
        pieces.append(prompt_embeds)
        attentions.append(prompt_attention)
    pieces.append(target_embeds)
    attentions.append(target_attention)
    inputs_embeds = torch.cat(pieces, dim=1)
    attention_mask = torch.cat(attentions, dim=1)
    outputs = model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    prompt_len = 0 if prompt_embeds is None else prompt_embeds.size(1)
    ctx_len = context_embeds.size(1)
    tgt_len = target_embeds.size(1)
    start = ctx_len + prompt_len - 1
    end = ctx_len + prompt_len + tgt_len - 1
    logits = outputs.logits[:, start:end, :]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_logps = torch.gather(log_probs, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    mask = target_attention.to(token_logps.dtype)
    seq_logps = (token_logps * mask).sum(dim=1)
    if length_normalize:
        seq_logps = seq_logps / mask.sum(dim=1).clamp(min=1.0)
    return seq_logps


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    policy_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = policy_logratios - ref_logratios
    losses = -F.logsigmoid(float(beta) * logits)
    chosen_rewards = float(beta) * (policy_chosen_logps - ref_chosen_logps).detach()
    rejected_rewards = float(beta) * (policy_rejected_logps - ref_rejected_logps).detach()
    return losses.mean(), {
        "policy_chosen_logps": policy_chosen_logps.detach(),
        "policy_rejected_logps": policy_rejected_logps.detach(),
        "ref_chosen_logps": ref_chosen_logps.detach(),
        "ref_rejected_logps": ref_rejected_logps.detach(),
        "reward_margin": (chosen_rewards - rejected_rewards).detach(),
        "chosen_reward": chosen_rewards,
        "rejected_reward": rejected_rewards,
    }


def mix_fine_prompts(fine_weights: torch.Tensor, fine_expert_prompts: torch.Tensor) -> torch.Tensor:
    return torch.einsum("be,eph->bph", fine_weights.to(torch.float32), fine_expert_prompts.to(torch.float32))


def trim_generated_ids(token_ids: torch.Tensor, stop_token_ids: Sequence[int], pad_token_id: Optional[int]) -> torch.Tensor:
    ids = trim_stop_token_ids(token_ids, stop_token_ids, pad_token_id)
    return torch.tensor(ids, dtype=torch.long)


def sanitize_name(value: object) -> str:
    text = str(value).strip()
    text = re.sub(r"[^0-9A-Za-z._-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "run"
