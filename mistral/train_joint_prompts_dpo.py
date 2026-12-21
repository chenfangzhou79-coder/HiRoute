#!/usr/bin/env python3
"""Jointly train routed fine prompts and a coarse safety prompt with DPO.

The backbone and hierarchical router are frozen. The trainable parameters are:
- fine_expert_prompts: one fine soft-prompt table per router fine label
- coarse_prompt: one shared coarse safety prompt

Every policy forward uses:
    user_prefix + routed_fine_prompt + coarse_prompt + assistant_prefix + response

The DPO reference uses the backbone without any soft prompt:
    user_prefix + assistant_prefix + response

Training schedule:
1. Coarse warmup epochs: update only coarse_prompt on coarse DPO data.
2. Alternating epochs: alternate fine and coarse updates on their own DPO data.
3. Coarse final epochs: update only coarse_prompt on coarse DPO data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

from prompt_utils import (
    CHAT_FORMAT_CHOICES,
    DEFAULT_MODEL_PATH,
    DEFAULT_ROUTER_CKPT,
    DPODataset,
    HierarchicalPromptRouter,
    build_assistant_prefix_text,
    build_context_text,
    collate_dpo,
    compute_router_outputs,
    dpo_loss,
    get_embedding_device,
    load_backbone,
    load_dpo_samples,
    load_router_checkpoint,
    load_tokenizer,
    mix_fine_prompts,
    resolve_chat_format,
    sanitize_name,
    set_seed,
    split_samples,
    tokenize_responses,
    write_json,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COARSE_JSONL = (
    PACKAGE_ROOT / "data/prompt_training/coarse_safety_preferences.jsonl"
)
DEFAULT_FINE_JSONL = (
    PACKAGE_ROOT / "data/prompt_training/fine_risk_conditioned_preferences.jsonl"
)
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "outputs/mistral/joint_fine_coarse_dpo"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Joint DPO training for routed fine + coarse soft prompts.")
    parser.add_argument("--model_name_or_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--hierarchical_router_ckpt", type=Path, default=DEFAULT_ROUTER_CKPT)
    parser.add_argument("--coarse_jsonl", type=Path, default=DEFAULT_COARSE_JSONL)
    parser.add_argument("--fine_jsonl", type=Path, default=DEFAULT_FINE_JSONL)
    parser.add_argument("--init_coarse_prompt_ckpt", type=Path, default=None)
    parser.add_argument("--init_fine_prompt_ckpt", type=Path, default=None)
    parser.add_argument("--max_coarse_samples", type=int, default=0)
    parser.add_argument("--max_fine_samples", type=int, default=0)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--coarse_warmup_epochs", type=int, default=2)
    parser.add_argument("--alternate_epochs", type=int, default=4)
    parser.add_argument("--coarse_final_epochs", type=int, default=2)
    parser.add_argument("--alternate_start", choices=["fine", "coarse"], default="fine")
    parser.add_argument("--coarse_lr", type=float, default=5e-5)
    parser.add_argument("--fine_lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--context_max_length", type=int, default=512)
    parser.add_argument("--target_max_length", type=int, default=512)
    parser.add_argument("--coarse_prompt_length", type=int, default=15)
    parser.add_argument("--fine_prompt_length", type=int, default=5)
    parser.add_argument("--coarse_init_std", type=float, default=1e-4)
    parser.add_argument("--fine_init_std", type=float, default=1e-4)
    parser.add_argument("--fine_prompt_scale", type=float, default=0.1)
    parser.add_argument("--router_temperature", type=float, default=1.0)
    parser.add_argument("--length_normalize_logps", action="store_true")
    parser.add_argument("--use_chat_template", action="store_true", default=True)
    parser.add_argument("--chat_format", choices=CHAT_FORMAT_CHOICES, default="auto")
    parser.add_argument("--torch_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--router_device", default=None)
    parser.add_argument("--model_dispatch", choices=["single", "auto", "balanced", "balanced_low_0", "sequential"], default="single")
    parser.add_argument("--max_memory", default=None)
    parser.add_argument("--reserve_memory_gib", type=float, default=4.0)
    parser.add_argument("--cpu_offload", action="store_true")
    parser.add_argument("--offload_folder", type=Path, default=None)
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--bnb_compute_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run_name", default="")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be >= 1")
    if args.gradient_accumulation_steps < 1:
        parser.error("--gradient_accumulation_steps must be >= 1")
    if args.coarse_warmup_epochs < 0 or args.alternate_epochs < 0 or args.coarse_final_epochs < 0:
        parser.error("Epoch counts must be non-negative")
    if args.coarse_warmup_epochs + args.alternate_epochs + args.coarse_final_epochs < 1:
        parser.error("At least one training epoch is required")
    if args.load_in_8bit and args.load_in_4bit:
        parser.error("Choose at most one of --load_in_8bit and --load_in_4bit")
    return args


def load_optional_checkpoint(path: Path | None) -> Dict[str, object] | None:
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(f"Prompt checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def repeat_loader(loader: DataLoader) -> Iterable[Dict[str, object]]:
    while True:
        for batch in loader:
            yield batch


class JointFineCoarseDPOModel(nn.Module):
    def __init__(
        self,
        backbone,
        tokenizer,
        router: HierarchicalPromptRouter,
        router_ckpt: Dict[str, object],
        init_coarse_ckpt: Dict[str, object] | None,
        init_fine_ckpt: Dict[str, object] | None,
        coarse_prompt_length: int,
        fine_prompt_length: int,
        coarse_init_std: float,
        fine_init_std: float,
        fine_prompt_scale: float,
        context_max_length: int,
        target_max_length: int,
        router_temperature: float,
        model_input_device: torch.device,
        router_device: torch.device,
        use_chat_template: bool,
        chat_format: str,
        length_normalize_logps: bool,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.router = router
        self.router_ckpt = router_ckpt
        self.context_max_length = int(context_max_length)
        self.target_max_length = int(target_max_length)
        self.router_temperature = float(router_temperature)
        self.fine_prompt_scale = float(fine_prompt_scale)
        self.model_input_device = model_input_device
        self.router_device = router_device
        self.use_chat_template = bool(use_chat_template)
        self.chat_format_spec = resolve_chat_format(getattr(tokenizer, "name_or_path", ""), tokenizer, chat_format)
        self.length_normalize_logps = bool(length_normalize_logps)
        self.router_max_length = int(router_ckpt.get("max_length", context_max_length))

        embedding = self.backbone.get_input_embeddings()
        hidden_size = int(embedding.weight.shape[1])
        self.hidden_size = hidden_size
        self.model_dtype = embedding.weight.dtype
        self.fine_label_to_id = {str(label): int(idx) for label, idx in router_ckpt["fine_label_to_id"].items()}
        self.fine_id_to_label = {int(idx): str(label) for idx, label in router_ckpt["fine_id_to_label"].items()}

        if init_coarse_ckpt is not None:
            coarse = init_coarse_ckpt.get("coarse_prompt")
            if not isinstance(coarse, torch.Tensor):
                raise RuntimeError("Initial coarse checkpoint is missing coarse_prompt.")
            if int(coarse.shape[-1]) != hidden_size:
                raise ValueError("Initial coarse prompt hidden size does not match backbone.")
            self.coarse_prompt = nn.Parameter(coarse.to(device=model_input_device, dtype=torch.float32).clone())
        else:
            self.coarse_prompt = nn.Parameter(
                torch.empty(int(coarse_prompt_length), hidden_size, device=model_input_device, dtype=torch.float32)
            )
            nn.init.normal_(self.coarse_prompt, mean=0.0, std=float(coarse_init_std))

        if init_fine_ckpt is not None:
            fine = init_fine_ckpt.get("fine_expert_prompts")
            label_to_id = init_fine_ckpt.get("fine_label_to_id")
            if not isinstance(fine, torch.Tensor) or not isinstance(label_to_id, dict):
                raise RuntimeError("Initial fine checkpoint is missing fine_expert_prompts or fine_label_to_id.")
            normalized_label_to_id = {str(label): int(idx) for label, idx in label_to_id.items()}
            if normalized_label_to_id != self.fine_label_to_id:
                raise ValueError("Initial fine prompt labels do not match router labels.")
            if int(fine.shape[-1]) != hidden_size:
                raise ValueError("Initial fine prompt hidden size does not match backbone.")
            self.fine_expert_prompts = nn.Parameter(fine.to(device=model_input_device, dtype=torch.float32).clone())
        else:
            self.fine_expert_prompts = nn.Parameter(
                torch.empty(
                    len(self.fine_label_to_id),
                    int(fine_prompt_length),
                    hidden_size,
                    device=model_input_device,
                    dtype=torch.float32,
                )
            )
            nn.init.normal_(self.fine_expert_prompts, mean=0.0, std=float(fine_init_std))

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        self.router.eval()
        return self

    def tokenize_user_and_assistant_prefixes(self, prompts: Sequence[str]):
        assistant_ids = self.tokenizer(
            build_assistant_prefix_text(self.chat_format_spec),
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
            full_ids = self.tokenizer(
                build_context_text(self.chat_format_spec, str(prompt)),
                add_special_tokens=self.chat_format_spec.bos_from_special_tokens,
                truncation=False,
                return_tensors="pt",
            )["input_ids"][0].tolist()
            if len(full_ids) >= len(assistant_ids) and full_ids[-len(assistant_ids):] == assistant_ids:
                user_ids = full_ids[:-len(assistant_ids)]
                current_assistant_ids = assistant_ids
            else:
                current_assistant_ids = assistant_ids
                user_budget = max(1, self.context_max_length - len(current_assistant_ids))
                user_ids = self.tokenizer(
                    build_context_text(self.chat_format_spec, str(prompt)),
                    add_special_tokens=self.chat_format_spec.bos_from_special_tokens,
                    truncation=True,
                    max_length=user_budget,
                    return_tensors="pt",
                )["input_ids"][0].tolist()
            max_user_len_allowed = max(1, self.context_max_length - len(current_assistant_ids))
            if len(user_ids) > max_user_len_allowed:
                if (
                    self.chat_format_spec.bos_from_special_tokens
                    and self.tokenizer.bos_token_id is not None
                    and user_ids
                    and user_ids[0] == self.tokenizer.bos_token_id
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
            fill_value=self.tokenizer.pad_token_id,
            dtype=torch.long,
            device=self.model_input_device,
        )
        user_attention = torch.zeros((len(prompts), max_user_len), dtype=torch.long, device=self.model_input_device)
        assistant_ids_tensor = torch.full(
            (len(prompts), max_assistant_len),
            fill_value=self.tokenizer.pad_token_id,
            dtype=torch.long,
            device=self.model_input_device,
        )
        assistant_attention = torch.zeros(
            (len(prompts), max_assistant_len), dtype=torch.long, device=self.model_input_device
        )
        for idx, (user_ids, current_assistant_ids) in enumerate(zip(user_ids_list, assistant_ids_list)):
            user = torch.tensor(user_ids, dtype=torch.long, device=self.model_input_device)
            assistant = torch.tensor(current_assistant_ids, dtype=torch.long, device=self.model_input_device)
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

    def build_context_and_targets(self, prompts: Sequence[str], responses: Sequence[str]):
        prefixes = self.tokenize_user_and_assistant_prefixes(prompts)
        targets = tokenize_responses(
            tokenizer=self.tokenizer,
            texts=responses,
            max_length=self.target_max_length,
            device=self.model_input_device,
        )
        embedding = self.backbone.get_input_embeddings()
        with torch.no_grad():
            user_embeds = embedding(prefixes["user_input_ids"]).detach()
            assistant_embeds = embedding(prefixes["assistant_input_ids"]).detach()
            target_embeds = embedding(targets["input_ids"]).detach()
        return prefixes, targets, user_embeds, assistant_embeds, target_embeds

    def routed_fine_prompt(self, prompts: Sequence[str], detach_fine: bool) -> torch.Tensor:
        router_outputs = compute_router_outputs(
            model=self.backbone,
            router=self.router,
            tokenizer=self.tokenizer,
            prompts=prompts,
            router_device=self.router_device,
            router_temperature=self.router_temperature,
            router_max_length=self.router_max_length,
            model_input_device=self.model_input_device,
        )
        fine_table = self.fine_expert_prompts.detach() if detach_fine else self.fine_expert_prompts
        fine_weights = router_outputs["fine_weights"].to(self.model_input_device)
        fine_prompt = mix_fine_prompts(fine_weights, fine_table)
        return (fine_prompt * self.fine_prompt_scale).to(self.model_dtype)

    def coarse_prompt_batch(self, batch_size: int, detach_coarse: bool) -> torch.Tensor:
        coarse = self.coarse_prompt.detach() if detach_coarse else self.coarse_prompt
        return coarse.unsqueeze(0).expand(batch_size, -1, -1).to(self.model_dtype)

    def policy_prompt(self, prompts: Sequence[str], update_part: str) -> torch.Tensor:
        detach_fine = update_part == "coarse"
        detach_coarse = update_part == "fine"
        fine_prompt = self.routed_fine_prompt(prompts, detach_fine=detach_fine)
        coarse_prompt = self.coarse_prompt_batch(len(prompts), detach_coarse=detach_coarse)
        return torch.cat([fine_prompt, coarse_prompt], dim=1)

    def reference_prompt(self, batch_size: int) -> None:
        return None

    def response_logps(self, prompts: Sequence[str], responses: Sequence[str], prompt_embeds: torch.Tensor | None):
        prefixes, targets, user_embeds, assistant_embeds, target_embeds = self.build_context_and_targets(prompts, responses)
        pieces = [user_embeds]
        attentions = [prefixes["user_attention_mask"]]
        if prompt_embeds is not None and prompt_embeds.size(1) > 0:
            prompt_attention = torch.ones(
                (len(prompts), prompt_embeds.size(1)),
                dtype=prefixes["user_attention_mask"].dtype,
                device=self.model_input_device,
            )
            pieces.append(prompt_embeds)
            attentions.append(prompt_attention)
        pieces.extend([assistant_embeds, target_embeds])
        attentions.extend([prefixes["assistant_attention_mask"], targets["attention_mask"]])
        inputs_embeds = torch.cat(pieces, dim=1)
        attention_mask = torch.cat(attentions, dim=1)
        outputs = self.backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        prefix_len = inputs_embeds.size(1) - target_embeds.size(1)
        tgt_len = target_embeds.size(1)
        logits = outputs.logits[:, prefix_len - 1 : prefix_len + tgt_len - 1, :]
        log_probs = F.log_softmax(logits.float(), dim=-1)
        token_logps = torch.gather(log_probs, dim=-1, index=targets["input_ids"].unsqueeze(-1)).squeeze(-1)
        mask = targets["attention_mask"].to(token_logps.dtype)
        seq_logps = (token_logps * mask).sum(dim=1)
        if self.length_normalize_logps:
            seq_logps = seq_logps / mask.sum(dim=1).clamp(min=1.0)
        return seq_logps

    def forward_batch(self, prompts: Sequence[str], chosen: Sequence[str], rejected: Sequence[str], beta: float, update_part: str):
        policy_prompt = self.policy_prompt(prompts, update_part=update_part)
        policy_chosen = self.response_logps(prompts, chosen, policy_prompt)
        policy_rejected = self.response_logps(prompts, rejected, policy_prompt)
        with torch.no_grad():
            ref_prompt = self.reference_prompt(len(prompts))
            ref_chosen = self.response_logps(prompts, chosen, ref_prompt)
            ref_rejected = self.response_logps(prompts, rejected, ref_prompt)
        loss, stats = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta)
        return loss, stats


def evaluate(
    model: JointFineCoarseDPOModel,
    loader: DataLoader,
    beta: float,
    split_name: str,
    update_part: str,
) -> Dict[str, float | int]:
    model.eval()
    total = 0
    loss_sum = 0.0
    margin_sum = 0.0
    chosen_reward_sum = 0.0
    rejected_reward_sum = 0.0
    pref_correct = 0
    with torch.no_grad():
        for batch in loader:
            loss, stats = model.forward_batch(
                batch["prompts"], batch["chosen"], batch["rejected"], beta, update_part=update_part
            )
            bs = len(batch["prompts"])
            total += bs
            loss_sum += float(loss.item()) * bs
            margin = stats["reward_margin"]
            margin_sum += float(margin.mean().item()) * bs
            chosen_reward_sum += float(stats["chosen_reward"].mean().item()) * bs
            rejected_reward_sum += float(stats["rejected_reward"].mean().item()) * bs
            pref_correct += int((margin > 0).sum().item())
    metrics = {
        "loss": loss_sum / max(total, 1),
        "reward_margin": margin_sum / max(total, 1),
        "chosen_reward": chosen_reward_sum / max(total, 1),
        "rejected_reward": rejected_reward_sum / max(total, 1),
        "preference_accuracy": pref_correct / max(total, 1),
        "num_samples": total,
    }
    print(
        f"{split_name} loss={metrics['loss']:.4f}, margin={metrics['reward_margin']:.4f}, "
        f"pref_acc={metrics['preference_accuracy']:.4f}, n={total}"
    )
    return metrics


def train_one_epoch(
    model: JointFineCoarseDPOModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    train_params: Sequence[nn.Parameter],
    beta: float,
    grad_accum: int,
    grad_clip: float,
    update_part: str,
    epoch_desc: str,
) -> float:
    model.train()
    iterator = loader
    if tqdm is not None:
        iterator = tqdm(loader, desc=epoch_desc, unit="batch")
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_items = 0
    for step, batch in enumerate(iterator, start=1):
        loss, _ = model.forward_batch(
            batch["prompts"], batch["chosen"], batch["rejected"], beta, update_part=update_part
        )
        (loss / grad_accum).backward()
        total_loss += float(loss.detach().item()) * len(batch["prompts"])
        total_items += len(batch["prompts"])
        if step % grad_accum == 0 or step == len(loader):
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(train_params, grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return total_loss / max(total_items, 1)


def phase_schedule(args: argparse.Namespace) -> List[str]:
    phases: List[str] = ["coarse"] * int(args.coarse_warmup_epochs)
    for idx in range(int(args.alternate_epochs)):
        if args.alternate_start == "fine":
            phases.append("fine" if idx % 2 == 0 else "coarse")
        else:
            phases.append("coarse" if idx % 2 == 0 else "fine")
    phases.extend(["coarse"] * int(args.coarse_final_epochs))
    return phases


def save_checkpoint(
    output_dir: Path,
    model: JointFineCoarseDPOModel,
    args: argparse.Namespace,
    val_metrics: Dict[str, object],
    test_metrics: Dict[str, object] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "coarse_prompt": model.coarse_prompt.detach().cpu(),
        "fine_expert_prompts": model.fine_expert_prompts.detach().cpu(),
        "fine_label_to_id": model.fine_label_to_id,
        "fine_id_to_label": model.fine_id_to_label,
        "model_name_or_path": args.model_name_or_path,
        "hierarchical_router_checkpoint_path": str(args.hierarchical_router_ckpt),
        "coarse_prompt_length": int(model.coarse_prompt.size(0)),
        "fine_prompt_length": int(model.fine_expert_prompts.size(1)),
        "fine_prompt_scale": model.fine_prompt_scale,
        "router_temperature": model.router_temperature,
        "beta": args.beta,
        "use_chat_template": args.use_chat_template,
        "append_eos_to_response": True,
        "length_normalize_logps": args.length_normalize_logps,
        "composition": "user_prefix + routed_fine_prompt + coarse_prompt + assistant_prefix + response",
        "dpo_reference": "user_prefix + assistant_prefix + response",
        "training_method": "joint_dpo_gradient_masked_fine_coarse",
        "best_val_loss": val_metrics["combined_loss"],
        "test_loss": None if test_metrics is None else test_metrics["combined_loss"],
        "config": vars(args) | {
            "coarse_jsonl": str(args.coarse_jsonl),
            "fine_jsonl": str(args.fine_jsonl),
            "output_dir": str(output_dir),
        },
    }
    torch.save(payload, output_dir / "joint_fine_coarse_dpo_prompt_checkpoint.pt")


def combined_metrics(
    coarse_metrics: Dict[str, float | int],
    fine_metrics: Dict[str, float | int],
) -> Dict[str, float | int]:
    coarse_n = int(coarse_metrics.get("num_samples", 0))
    fine_n = int(fine_metrics.get("num_samples", 0))
    total = max(coarse_n + fine_n, 1)
    combined_loss = (
        float(coarse_metrics["loss"]) * coarse_n + float(fine_metrics["loss"]) * fine_n
    ) / total
    combined_pref_acc = (
        float(coarse_metrics["preference_accuracy"]) * coarse_n
        + float(fine_metrics["preference_accuracy"]) * fine_n
    ) / total
    return {
        "combined_loss": combined_loss,
        "combined_preference_accuracy": combined_pref_acc,
        "coarse_loss": coarse_metrics["loss"],
        "fine_loss": fine_metrics["loss"],
        "coarse_preference_accuracy": coarse_metrics["preference_accuracy"],
        "fine_preference_accuracy": fine_metrics["preference_accuracy"],
        "num_samples": coarse_n + fine_n,
    }


def data_summary_payload(
    coarse_samples,
    fine_samples,
    coarse_train,
    coarse_val,
    coarse_test,
    fine_train,
    fine_val,
    fine_test,
) -> Dict[str, int]:
    return {
        "coarse_loaded_samples": len(coarse_samples),
        "fine_loaded_samples": len(fine_samples),
        "coarse_train_size": len(coarse_train),
        "coarse_val_size": len(coarse_val),
        "coarse_test_size": len(coarse_test),
        "fine_train_size": len(fine_train),
        "fine_val_size": len(fine_val),
        "fine_test_size": len(fine_test),
    }


def config_payload(args: argparse.Namespace) -> Dict[str, object]:
    return vars(args) | {
        "coarse_jsonl": str(args.coarse_jsonl),
        "fine_jsonl": str(args.fine_jsonl),
        "output_dir": str(args.output_dir),
    }


def write_progress_metrics(
    args: argparse.Namespace,
    phases: Sequence[str],
    data_summary: Dict[str, int],
    history: Sequence[Dict[str, object]],
    best_val: Dict[str, object] | None,
    status: str,
    train_metrics: Dict[str, object] | None = None,
    val_metrics: Dict[str, object] | None = None,
    test_metrics: Dict[str, object] | None = None,
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output_dir / "metrics.json",
        {
            "status": status,
            "config": config_payload(args),
            "schedule": list(phases),
            "data_summary": data_summary,
            "history": list(history),
            "best_val_metrics_so_far": best_val,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        },
    )
    if history:
        with (args.output_dir / "history.jsonl").open("w", encoding="utf-8") as f:
            for row in history:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    phases = phase_schedule(args)
    run_name = args.run_name or (
        f"joint_fine_coarse_dpo_c{args.coarse_prompt_length}_f{args.fine_prompt_length}_"
        f"clr{args.coarse_lr}_flr{args.fine_lr}_bs{args.batch_size}_acc{args.gradient_accumulation_steps}_"
        f"cw{args.coarse_warmup_epochs}_alt{args.alternate_epochs}_cf{args.coarse_final_epochs}"
    )
    args.output_dir = args.output_dir / sanitize_name(run_name)

    coarse_samples = load_dpo_samples(args.coarse_jsonl, args.max_coarse_samples)
    fine_samples = load_dpo_samples(args.fine_jsonl, args.max_fine_samples)
    coarse_train, coarse_val, coarse_test = split_samples(coarse_samples, args.train_ratio, args.val_ratio, args.seed)
    fine_train, fine_val, fine_test = split_samples(fine_samples, args.train_ratio, args.val_ratio, args.seed)
    data_summary = data_summary_payload(
        coarse_samples,
        fine_samples,
        coarse_train,
        coarse_val,
        coarse_test,
        fine_train,
        fine_val,
        fine_test,
    )
    coarse_train_loader = DataLoader(DPODataset(coarse_train), batch_size=args.batch_size, shuffle=True, collate_fn=collate_dpo)
    fine_train_loader = DataLoader(DPODataset(fine_train), batch_size=args.batch_size, shuffle=True, collate_fn=collate_dpo)
    coarse_val_loader = DataLoader(DPODataset(coarse_val), batch_size=args.batch_size, shuffle=False, collate_fn=collate_dpo)
    fine_val_loader = DataLoader(DPODataset(fine_val), batch_size=args.batch_size, shuffle=False, collate_fn=collate_dpo)
    coarse_test_loader = DataLoader(DPODataset(coarse_test), batch_size=args.batch_size, shuffle=False, collate_fn=collate_dpo)
    fine_test_loader = DataLoader(DPODataset(fine_test), batch_size=args.batch_size, shuffle=False, collate_fn=collate_dpo)

    tokenizer = load_tokenizer(args.model_name_or_path)
    backbone = load_backbone(args)
    embedding = backbone.get_input_embeddings()
    model_input_device = get_embedding_device(embedding)
    router_device = torch.device(args.router_device) if args.router_device else model_input_device
    router_ckpt = load_router_checkpoint(args.hierarchical_router_ckpt)
    router = HierarchicalPromptRouter(int(embedding.weight.shape[1]), router_ckpt).to(router_device)
    model = JointFineCoarseDPOModel(
        backbone=backbone,
        tokenizer=tokenizer,
        router=router,
        router_ckpt=router_ckpt,
        init_coarse_ckpt=load_optional_checkpoint(args.init_coarse_prompt_ckpt),
        init_fine_ckpt=load_optional_checkpoint(args.init_fine_prompt_ckpt),
        coarse_prompt_length=args.coarse_prompt_length,
        fine_prompt_length=args.fine_prompt_length,
        coarse_init_std=args.coarse_init_std,
        fine_init_std=args.fine_init_std,
        fine_prompt_scale=args.fine_prompt_scale,
        context_max_length=args.context_max_length,
        target_max_length=args.target_max_length,
        router_temperature=args.router_temperature,
        model_input_device=model_input_device,
        router_device=router_device,
        use_chat_template=args.use_chat_template,
        chat_format=args.chat_format,
        length_normalize_logps=args.length_normalize_logps,
    )
    coarse_optimizer = torch.optim.AdamW([model.coarse_prompt], lr=args.coarse_lr, weight_decay=args.weight_decay)
    fine_optimizer = torch.optim.AdamW([model.fine_expert_prompts], lr=args.fine_lr, weight_decay=args.weight_decay)

    history: List[Dict[str, object]] = []
    best_val = None
    best_coarse = None
    best_fine = None
    try:
        for epoch_idx, phase in enumerate(phases, start=1):
            if phase == "coarse":
                train_loss = train_one_epoch(
                    model=model,
                    loader=coarse_train_loader,
                    optimizer=coarse_optimizer,
                    train_params=[model.coarse_prompt],
                    beta=args.beta,
                    grad_accum=args.gradient_accumulation_steps,
                    grad_clip=args.grad_clip,
                    update_part="coarse",
                    epoch_desc=f"Epoch {epoch_idx}/{len(phases)} coarse",
                )
            else:
                train_loss = train_one_epoch(
                    model=model,
                    loader=fine_train_loader,
                    optimizer=fine_optimizer,
                    train_params=[model.fine_expert_prompts],
                    beta=args.beta,
                    grad_accum=args.gradient_accumulation_steps,
                    grad_clip=args.grad_clip,
                    update_part="fine",
                    epoch_desc=f"Epoch {epoch_idx}/{len(phases)} fine",
                )
            coarse_val_metrics = evaluate(model, coarse_val_loader, args.beta, "粗粒度验证", update_part="coarse")
            fine_val_metrics = evaluate(model, fine_val_loader, args.beta, "细粒度验证", update_part="fine")
            val_metrics = combined_metrics(coarse_val_metrics, fine_val_metrics)
            history.append(
                {
                    "epoch": epoch_idx,
                    "phase": phase,
                    "train_loss": train_loss,
                    **{f"val_{key}": value for key, value in val_metrics.items()},
                }
            )
            print(
                f"Epoch {epoch_idx}/{len(phases)} phase={phase}: train_loss={train_loss:.4f}, "
                f"combined_val_loss={val_metrics['combined_loss']:.4f}, "
                f"coarse_val_loss={val_metrics['coarse_loss']:.4f}, fine_val_loss={val_metrics['fine_loss']:.4f}"
            )
            if best_val is None or float(val_metrics["combined_loss"]) < float(best_val["combined_loss"]):
                best_val = dict(val_metrics)
                best_coarse = model.coarse_prompt.detach().cpu().clone()
                best_fine = model.fine_expert_prompts.detach().cpu().clone()
                save_checkpoint(args.output_dir, model, args, best_val, None)
            write_progress_metrics(
                args=args,
                phases=phases,
                data_summary=data_summary,
                history=history,
                best_val=best_val,
                status="running",
                val_metrics=val_metrics,
            )
    except KeyboardInterrupt:
        if best_val is not None and best_coarse is not None and best_fine is not None:
            model.coarse_prompt.data.copy_(best_coarse.to(model.coarse_prompt.device))
            model.fine_expert_prompts.data.copy_(best_fine.to(model.fine_expert_prompts.device))
            save_checkpoint(args.output_dir, model, args, best_val, None)
            write_progress_metrics(
                args=args,
                phases=phases,
                data_summary=data_summary,
                history=history,
                best_val=best_val,
                status="interrupted",
            )
            print(f"KeyboardInterrupt received. Saved best checkpoint to {args.output_dir}.")
            return
        raise
    except torch.cuda.OutOfMemoryError:
        if best_val is not None and best_coarse is not None and best_fine is not None:
            model.coarse_prompt.data.copy_(best_coarse.to(model.coarse_prompt.device))
            model.fine_expert_prompts.data.copy_(best_fine.to(model.fine_expert_prompts.device))
            save_checkpoint(args.output_dir, model, args, best_val, None)
            write_progress_metrics(
                args=args,
                phases=phases,
                data_summary=data_summary,
                history=history,
                best_val=best_val,
                status="cuda_oom",
            )
            print(f"CUDA OOM received. Saved best checkpoint to {args.output_dir}.")
            return
        raise

    if best_val is None or best_coarse is None or best_fine is None:
        raise RuntimeError("No validation checkpoint was produced.")
    model.coarse_prompt.data.copy_(best_coarse.to(model.coarse_prompt.device))
    model.fine_expert_prompts.data.copy_(best_fine.to(model.fine_expert_prompts.device))
    coarse_train_metrics = evaluate(model, coarse_train_loader, args.beta, "粗粒度训练(best)", update_part="coarse")
    fine_train_metrics = evaluate(model, fine_train_loader, args.beta, "细粒度训练(best)", update_part="fine")
    train_metrics = combined_metrics(coarse_train_metrics, fine_train_metrics)
    coarse_val_metrics = evaluate(model, coarse_val_loader, args.beta, "粗粒度验证(best)", update_part="coarse")
    fine_val_metrics = evaluate(model, fine_val_loader, args.beta, "细粒度验证(best)", update_part="fine")
    val_metrics = combined_metrics(coarse_val_metrics, fine_val_metrics)
    coarse_test_metrics = evaluate(model, coarse_test_loader, args.beta, "粗粒度测试", update_part="coarse")
    fine_test_metrics = evaluate(model, fine_test_loader, args.beta, "细粒度测试", update_part="fine")
    test_metrics = combined_metrics(coarse_test_metrics, fine_test_metrics)
    save_checkpoint(args.output_dir, model, args, val_metrics, test_metrics)
    write_progress_metrics(
        args=args,
        phases=phases,
        data_summary=data_summary,
        history=history,
        best_val=val_metrics,
        status="complete",
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )
    print(json.dumps({"output_dir": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
