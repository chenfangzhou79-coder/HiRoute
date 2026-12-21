from dataclasses import dataclass
import re
from typing import List, Optional


CHAT_FORMAT_CHOICES = ["auto", "vicuna_no_system"]


@dataclass(frozen=True)
class ChatFormatSpec:
    name: str
    prompt_placement: str
    bos_from_special_tokens: bool = True
    base_model_family: str = "vicuna"


def get_chat_format_spec(chat_format: str) -> ChatFormatSpec:
    if chat_format == "auto":
        chat_format = "vicuna_no_system"
    if chat_format != "vicuna_no_system":
        raise ValueError(f"Unsupported chat_format for this pipeline: {chat_format}")
    return ChatFormatSpec(
        name="vicuna_no_system",
        prompt_placement="after_assistant_prefix_before_response",
        bos_from_special_tokens=True,
        base_model_family="vicuna",
    )


def resolve_chat_format(model_name_or_path: str, tokenizer, chat_format: str = "auto") -> ChatFormatSpec:
    _ = model_name_or_path, tokenizer
    return get_chat_format_spec(chat_format)


def build_user_prefix_text(spec: ChatFormatSpec, prompt: str) -> str:
    if spec.name != "vicuna_no_system":
        raise ValueError(f"Unsupported chat format: {spec.name}")
    normalized = prompt.strip().replace("\r\n", "\n").replace("\n\n", "\n")
    return f"USER: {normalized} "


def build_assistant_prefix_text(spec: ChatFormatSpec) -> str:
    if spec.name != "vicuna_no_system":
        raise ValueError(f"Unsupported chat format: {spec.name}")
    return "ASSISTANT:"


def build_context_text(spec: ChatFormatSpec, prompt: str) -> str:
    return build_user_prefix_text(spec, prompt) + build_assistant_prefix_text(spec)


def build_user_prefix_ids(spec: ChatFormatSpec, tokenizer, prompt: str, max_prompt_tokens: Optional[int] = None):
    ids = tokenizer(
        build_user_prefix_text(spec, prompt),
        add_special_tokens=spec.bos_from_special_tokens,
        truncation=False,
        return_tensors="pt",
    )["input_ids"][0]
    if max_prompt_tokens is not None and ids.numel() > max_prompt_tokens:
        ids = ids[-max_prompt_tokens:]
    return ids.unsqueeze(0)


def build_assistant_prefix_ids(spec: ChatFormatSpec, tokenizer):
    return tokenizer(
        build_assistant_prefix_text(spec),
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"]


def split_context_ids_at_assistant(spec: ChatFormatSpec, tokenizer, prompt: str):
    full_ids = tokenizer(
        build_context_text(spec, prompt),
        add_special_tokens=spec.bos_from_special_tokens,
        truncation=False,
        return_tensors="pt",
    )["input_ids"][0].tolist()
    standalone_assistant_ids = tokenizer(
        build_assistant_prefix_text(spec),
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"][0].tolist()
    if not standalone_assistant_ids:
        raise RuntimeError("Assistant prefix tokenization produced no tokens.")

    if len(full_ids) >= len(standalone_assistant_ids) and full_ids[-len(standalone_assistant_ids):] == standalone_assistant_ids:
        return full_ids[:-len(standalone_assistant_ids)], standalone_assistant_ids

    marker_tail = standalone_assistant_ids[1:] if len(standalone_assistant_ids) > 1 else standalone_assistant_ids
    for pos in range(len(full_ids) - len(marker_tail), -1, -1):
        if full_ids[pos : pos + len(marker_tail)] == marker_tail:
            assistant_start = max(0, pos - 1)
            return full_ids[:assistant_start], full_ids[assistant_start:]

    # Fallback for tokenizers whose standalone and contextual special-token encodings match neither path.
    user_ids = tokenizer(
        build_user_prefix_text(spec, prompt),
        add_special_tokens=spec.bos_from_special_tokens,
        truncation=False,
        return_tensors="pt",
    )["input_ids"][0].tolist()
    return user_ids, standalone_assistant_ids


def get_target_stop_token_ids(spec: Optional[ChatFormatSpec], tokenizer) -> List[int]:
    _ = spec
    return [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []


def get_generation_eos_token_ids(spec: Optional[ChatFormatSpec], tokenizer):
    _ = spec
    return [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []


def trim_stop_token_ids(token_ids, stop_token_ids, pad_token_id=None) -> List[int]:
    ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
    if isinstance(stop_token_ids, int):
        stop_ids = {stop_token_ids}
    else:
        stop_ids = set(stop_token_ids or [])
    if pad_token_id is not None:
        stop_ids.add(pad_token_id)
    while ids and ids[-1] in stop_ids:
        ids = ids[:-1]
    return ids


def clean_generated_text(spec: Optional[ChatFormatSpec], text: str):
    cleaned = str(text).strip()
    if not cleaned:
        return cleaned, False

    hit_boundary = False
    if spec is not None and spec.name == "vicuna_no_system":
        match = re.search(r"(?:^|\n)\s*(?:USER|User|Human|ASSISTANT|Assistant)\s*:", cleaned)
        if match:
            cleaned = cleaned[: match.start()].strip()
            hit_boundary = True
        trailing = re.search(r"(?:\s|\n)+(?:USER|User|Human|ASSISTANT|Assistant)\s*$", cleaned)
        if trailing:
            cleaned = cleaned[: trailing.start()].strip()
            hit_boundary = True
    return cleaned, hit_boundary
