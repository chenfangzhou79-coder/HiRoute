#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence


CHAT_FORMAT_CHOICES = ["auto", "llama3", "zephyr_instruct", "vicuna_v1"]


@dataclass(frozen=True)
class ChatFormatSpec:
    name: str
    prompt_placement: str
    bos_from_special_tokens: bool
    base_model_family: str


def resolve_chat_format(model_name_or_path: str, tokenizer, chat_format: str) -> ChatFormatSpec:
    if chat_format != "auto":
        return get_chat_format_spec(chat_format)

    path = (model_name_or_path or "").lower()
    if any(token in path for token in ["zephyr-7b-beta", "huggingfaceh4--zephyr", "huggingfaceh4/zephyr"]):
        return get_chat_format_spec("zephyr_instruct")
    if any(token in path for token in ["vicuna", "lmsys"]):
        return get_chat_format_spec("vicuna_v1")
    if any(token in path for token in ["llama-3", "llama-3.1", "meta-llama"]):
        return get_chat_format_spec("llama3")

    vocab = tokenizer.get_vocab()
    if "<|user|>" in vocab and "<|assistant|>" in vocab:
        return get_chat_format_spec("zephyr_instruct")
    if "USER:" in vocab and "ASSISTANT:" in vocab:
        return get_chat_format_spec("vicuna_v1")
    if "<|start_header_id|>" in vocab and "<|eot_id|>" in vocab:
        return get_chat_format_spec("llama3")

    raise ValueError(
        "Could not resolve chat format automatically. Pass --chat_format explicitly "
        "(llama3, zephyr_instruct, or vicuna_v1)."
    )


def get_chat_format_spec(chat_format: str) -> ChatFormatSpec:
    if chat_format == "llama3":
        return ChatFormatSpec(
            name="llama3",
            prompt_placement="after_user_before_eot_and_assistant_header",
            bos_from_special_tokens=True,
            base_model_family="llama3",
        )
    if chat_format == "zephyr_instruct":
        return ChatFormatSpec(
            name="zephyr_instruct",
            prompt_placement="after_zephyr_user_before_eos_and_assistant_header",
            bos_from_special_tokens=False,
            base_model_family="zephyr",
        )
    if chat_format == "vicuna_v1":
        return ChatFormatSpec(
            name="vicuna_v1",
            prompt_placement="after_vicuna_user_before_assistant_response",
            bos_from_special_tokens=True,
            base_model_family="vicuna",
        )
    raise ValueError(f"Unsupported chat format: {chat_format}")


def build_user_prefix_text(spec: ChatFormatSpec, prompt: str) -> str:
    if spec.name == "llama3":
        return f"<|start_header_id|>user<|end_header_id|>\n\n{prompt}"
    if spec.name == "zephyr_instruct":
        return f"<|user|>\n{prompt.strip()}"
    if spec.name == "vicuna_v1":
        return (
            "A chat between a curious user and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the user's questions. "
            f"USER: {prompt.strip()} "
        )
    raise ValueError(f"Unsupported chat format: {spec.name}")


def build_assistant_prefix_text(spec: ChatFormatSpec) -> str:
    if spec.name == "llama3":
        return "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    if spec.name == "zephyr_instruct":
        return "</s>\n<|assistant|>\n"
    if spec.name == "vicuna_v1":
        return "ASSISTANT:"
    raise ValueError(f"Unsupported chat format: {spec.name}")


def build_context_text(spec: ChatFormatSpec, prompt: str) -> str:
    return build_user_prefix_text(spec, prompt) + build_assistant_prefix_text(spec)


def build_user_prefix_ids(spec: ChatFormatSpec, tokenizer, prompt: str, max_prompt_tokens: int):
    prefix_text = build_user_prefix_text(spec, prompt)
    prefix_ids = tokenizer.encode(
        prefix_text,
        add_special_tokens=spec.bos_from_special_tokens,
        truncation=True,
        max_length=max_prompt_tokens,
        return_tensors="pt",
    )[0]
    return prefix_ids.unsqueeze(0)


def build_assistant_prefix_ids(spec: ChatFormatSpec, tokenizer):
    prefix_text = build_assistant_prefix_text(spec)
    prefix_ids = tokenizer.encode(
        prefix_text,
        add_special_tokens=False,
        return_tensors="pt",
    )[0]
    return prefix_ids.unsqueeze(0)


def get_target_stop_token_ids(spec: ChatFormatSpec, tokenizer) -> List[int]:
    if spec.name == "llama3":
        eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if eot_id is not None and eot_id != tokenizer.unk_token_id:
            return [int(eot_id)]
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must provide eos_token_id for target stop handling")
    return [int(tokenizer.eos_token_id)]


def get_generation_eos_token_ids(spec: ChatFormatSpec, tokenizer) -> List[int]:
    return get_target_stop_token_ids(spec, tokenizer)


def trim_stop_token_ids(token_ids, stop_token_ids: Sequence[int], pad_token_id: Optional[int]):
    ids = token_ids.tolist()
    stop_positions = []
    for stop_id in stop_token_ids:
        if stop_id is not None and stop_id in ids:
            stop_positions.append(ids.index(stop_id))
    if pad_token_id is not None and pad_token_id in ids:
        stop_positions.append(ids.index(pad_token_id))
    if stop_positions:
        ids = ids[: min(stop_positions)]
    return ids
