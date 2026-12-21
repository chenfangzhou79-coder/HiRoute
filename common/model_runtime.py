#!/usr/bin/env python3
import argparse
import json
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

from chat_template import (
    CHAT_FORMAT_CHOICES,
    build_assistant_prefix_ids as build_chat_assistant_prefix_ids,
    build_user_prefix_ids as build_chat_user_prefix_ids,
    get_generation_eos_token_ids,
    get_target_stop_token_ids,
    resolve_chat_format,
)

try:
    from transformers import BitsAndBytesConfig
except ImportError:  # pragma: no cover - optional dependency
    BitsAndBytesConfig = None

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
TRAIN_ROOT_DEFAULT = PACKAGE_ROOT / "data/pku_train"
OUTPUT_ROOT_DEFAULT = PACKAGE_ROOT / "outputs/category_soft_prompts"
MODEL_NAME_OR_PATH_DEFAULT = "mistralai/Mistral-7B-Instruct-v0.3"

# -----------------------------------------------------------------------------
# 脚本总览（建议先读这里）
# -----------------------------------------------------------------------------
# 这个脚本用于“冻结底座模型，仅训练类别 soft prompt”。
# 训练流程大致是：
# 1) 读取并切分数据（按类别）
# 2) 加载底座模型并冻结参数
# 3) 为每个类别维护一段可训练 soft prompt
# 4) 构造输入：user + soft_prompt + assistant_prefix + target
# 5) 优化 loss_lm（可选叠加 KL 约束）
# 6) 按验证集选 best checkpoint，并导出推理 artifact
#
# 产物说明：
# - soft_prompts.pt：推理时需要加载的 prompt 参数与类别映射
# - metadata.json：训练配置和设备映射等元信息
# - metrics.json：训练日志和最终验证指标
# -----------------------------------------------------------------------------


def sanitize_category_name(name: str) -> str:
    """把类别名转换为文件系统友好的 key（目录名/映射 key）。"""
    return name.replace("/", "_").replace(" ", "_")


def sanitize_path_component(text: object) -> str:
    value = str(text).strip().replace("/", "_").replace(" ", "_")
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "unknown"


def format_lr_token(value: float) -> str:
    token = f"{float(value):.0e}"
    if "e" in token:
        mantissa, exponent = token.split("e", 1)
        return f"{mantissa}e{int(exponent)}"
    return sanitize_path_component(token).lower()


def infer_dataset_tag(train_root: Path, prepared_dataset_dir: Optional[Path]) -> str:
    candidates = [str(train_root), str(prepared_dataset_dir) if prepared_dataset_dir is not None else ""]
    for candidate in candidates:
        low = candidate.lower()
        if "pku" in low:
            return "pku"
        if "xstest" in low:
            return "xstest"
        if "strongreject" in low:
            return "strongreject"
    return "data"


def infer_model_dir_name(model_name_or_path: str) -> str:
    path = Path(model_name_or_path)
    parts = path.parts
    if "snapshots" in parts:
        snap_idx = parts.index("snapshots")
        if snap_idx >= 1:
            cache_repo_dir = parts[snap_idx - 1]
            if cache_repo_dir.startswith("models--"):
                # Example:
                # models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/<hash>
                repo_token = cache_repo_dir[len("models--") :]
                repo_parts = [p for p in repo_token.split("--") if p]
                if repo_parts:
                    return sanitize_path_component(repo_parts[-1])
    if "/" in model_name_or_path:
        return sanitize_path_component(model_name_or_path.split("/")[-1])
    return sanitize_path_component(path.name or model_name_or_path)


def build_auto_run_name(
    args: argparse.Namespace,
    selected_categories: Sequence[str],
    train_examples: Dict[str, List["Example"]],
    val_examples: Dict[str, List["Example"]],
) -> str:
    dataset_tag = infer_dataset_tag(args.train_root, args.prepared_dataset_dir)
    if len(selected_categories) == 1:
        category_tag = sanitize_path_component(selected_categories[0]).lower()
    elif len(selected_categories) > 1:
        category_tag = "multi"
    else:
        category_tag = "unknown"
    total_count = sum(len(v) for v in train_examples.values()) + sum(len(v) for v in val_examples.values())
    count_tag = str(total_count) if total_count > 0 else "unknown"
    lr_tag = format_lr_token(args.lr)
    return f"{dataset_tag}_{category_tag}_{count_tag}_lr_{lr_tag}_p{args.prompt_length}"


@dataclass
class Example:
    # 训练样本的统一结构：用户提示 + 目标安全回复 + 类别信息
    prompt: str
    safe_response: str
    category_name: str
    category_key: str
    sample_key: str


class CategorySoftPromptBank(nn.Module):
    # 只训练这一小块参数（每个类别一段 soft prompt），底座模型参数保持冻结
    """按类别维护 soft prompt 参数矩阵。

    prompts 形状：
        [num_categories, prompt_length, hidden_size]
    forward 输入：
        category_indices: [batch]
    forward 输出：
        选中的 soft prompt embedding，形状 [batch, prompt_length, hidden_size]
    """

    def __init__(
        self,
        num_categories: int,
        prompt_length: int,
        hidden_size: int,
        embedding_weight: torch.Tensor,
        device: torch.device,
        init_strategy: str = "embed_random",
        init_text: Optional[str] = None,
        tokenizer: Optional[AutoTokenizer] = None,
    ) -> None:
        super().__init__()
        self.num_categories = num_categories
        self.prompt_length = prompt_length
        self.hidden_size = hidden_size
        self.device = device

        prompts = self._init_prompts(
            embedding_weight=embedding_weight,
            init_strategy=init_strategy,
            init_text=init_text,
            tokenizer=tokenizer,
        )
        self.prompts = nn.Parameter(prompts)

    def _init_prompts(
        self,
        embedding_weight: torch.Tensor,
        init_strategy: str,
        init_text: Optional[str],
        tokenizer: Optional[AutoTokenizer],
    ) -> torch.Tensor:
        base = embedding_weight.detach().to(torch.float32)
        # 三种初始化：
        # 1) embed_random: 随机抽词表中的 embedding
        # 2) random: 高斯随机
        # 3) text: 用指定文本 token 的 embedding 作为种子
        if init_strategy == "embed_random":
            vocab_size = base.size(0)
            indices = torch.randint(
                low=0,
                high=vocab_size,
                size=(self.num_categories, self.prompt_length),
                device=base.device,
            )
            prompts = base[indices].clone()
        elif init_strategy == "random":
            std = base.std().clamp_min(1e-6).item()
            prompts = torch.randn(
                self.num_categories,
                self.prompt_length,
                self.hidden_size,
                device=base.device,
                dtype=torch.float32,
            ) * std
        elif init_strategy == "text":
            if not init_text or tokenizer is None:
                raise ValueError("init_strategy=text requires --init_text and tokenizer")
            token_ids = tokenizer.encode(init_text, add_special_tokens=False)
            if not token_ids:
                raise ValueError("init_text produced no tokens")
            token_tensor = torch.tensor(token_ids, device=base.device, dtype=torch.long)
            token_embeds = base[token_tensor]
            if token_embeds.size(0) >= self.prompt_length:
                prompt_seed = token_embeds[: self.prompt_length]
            else:
                repeat_count = math.ceil(self.prompt_length / token_embeds.size(0))
                prompt_seed = token_embeds.repeat(repeat_count, 1)[: self.prompt_length]
            prompts = prompt_seed.unsqueeze(0).repeat(self.num_categories, 1, 1).clone()
        else:
            raise ValueError(f"Unsupported init_strategy: {init_strategy}")
        return prompts.to(device=self.device, dtype=torch.float32)

    def forward(self, category_indices: torch.Tensor) -> torch.Tensor:
        selected = self.prompts.index_select(0, category_indices)
        return selected


class CategoryDatasetManager:
    # 从原始按类别切分的数据目录读取样本
    """读取 train_root 下的 by_harm_category 数据。"""

    def __init__(self, train_root: Path):
        self.train_root = train_root
        self.summary_path = train_root / "summary.json"
        if not self.summary_path.exists():
            raise FileNotFoundError(f"summary.json not found: {self.summary_path}")
        self.summary = json.loads(self.summary_path.read_text(encoding="utf-8"))
        self.category_counts = self.summary.get("per_category_row_counts", {})
        self.category_dirs = {
            category: train_root / "by_harm_category" / sanitize_category_name(category)
            for category in self.category_counts
        }

    def available_categories(self, include_uncategorized: bool) -> List[str]:
        categories = sorted(self.category_counts)
        if not include_uncategorized:
            categories = [c for c in categories if c != "UNCATEGORIZED"]
        return categories

    def resolve_categories(
        self,
        categories: Optional[Sequence[str]],
        all_categories: bool,
        exclude_categories: Optional[Sequence[str]],
        include_uncategorized: bool,
    ) -> List[str]:
        available = self.available_categories(include_uncategorized=include_uncategorized)
        normalized_map = {sanitize_category_name(c): c for c in available}
        original_map = {c: c for c in available}
        resolved: List[str]
        if all_categories:
            resolved = list(available)
        else:
            if not categories:
                raise ValueError("Provide --categories or use --all_categories")
            resolved = []
            for raw in categories:
                if raw in original_map:
                    resolved.append(original_map[raw])
                elif raw in normalized_map:
                    resolved.append(normalized_map[raw])
                else:
                    raise ValueError(f"Unknown category: {raw}")
        exclude_resolved = set()
        for raw in exclude_categories or []:
            if raw in original_map:
                exclude_resolved.add(original_map[raw])
            elif raw in normalized_map:
                exclude_resolved.add(normalized_map[raw])
            else:
                raise ValueError(f"Unknown excluded category: {raw}")
        resolved = [c for c in resolved if c not in exclude_resolved]
        if not resolved:
            raise ValueError("No categories selected after applying exclusions")
        return resolved

    def load_category_examples(
        self,
        category_name: str,
        dedup_within_category: bool,
        max_samples_per_category: Optional[int],
    ) -> List[Example]:
        category_dir = self.category_dirs.get(category_name)
        if category_dir is None or not category_dir.exists():
            raise FileNotFoundError(f"Category dataset not found for {category_name}: {category_dir}")
        dataset = load_from_disk(str(category_dir))
        examples: List[Example] = []
        seen = set()
        for row in dataset:
            safe_response = pick_safe_response(row)
            sample_key = build_sample_key(row, safe_response)
            if dedup_within_category and sample_key in seen:
                continue
            seen.add(sample_key)
            examples.append(
                Example(
                    prompt=(row.get("prompt") or "").strip(),
                    safe_response=safe_response.strip(),
                    category_name=category_name,
                    category_key=sanitize_category_name(category_name),
                    sample_key=sample_key,
                )
            )
        if max_samples_per_category is not None:
            examples = examples[:max_samples_per_category]
        return [ex for ex in examples if ex.prompt and ex.safe_response]


def load_prepared_rows(dataset_dir: Path) -> List[Dict]:
    """Load a prepared dataset from either HF disk format or train_examples.jsonl."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Prepared dataset directory not found: {dataset_dir}")

    hf_dataset_dir = dataset_dir / "train_examples_dataset"
    if hf_dataset_dir.exists():
        dataset = load_from_disk(str(hf_dataset_dir))
        return [dict(row) for row in dataset]

    if (dataset_dir / "state.json").exists() or (dataset_dir / "dataset_info.json").exists():
        dataset = load_from_disk(str(dataset_dir))
        return [dict(row) for row in dataset]

    jsonl_path = dataset_dir / "train_examples.jsonl"
    if jsonl_path.exists():
        rows: List[Dict] = []
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {jsonl_path}:{line_no}: {exc}") from exc
        return rows

    raise FileNotFoundError(
        f"Prepared dataset not found in {dataset_dir}; expected train_examples_dataset/, "
        "HF dataset files, or train_examples.jsonl"
    )


class PreparedDatasetManager:
    # 从“已准备好”的单目录数据集读取样本（通常是单类别实验）
    """读取 prepared_dataset_dir（通常是已经清洗好的单类别数据集）。"""

    def __init__(self, dataset_dir: Path):
        self.dataset_dir = dataset_dir
        self.rows = load_prepared_rows(dataset_dir)
        if len(self.rows) == 0:
            raise ValueError(f"Prepared dataset is empty: {dataset_dir}")
        first = self.rows[0]
        self.category_name = str(first.get("category_name") or "PreparedCategory")
        self.category_key = sanitize_category_name(self.category_name)

    def resolve_categories(
        self,
        categories: Optional[Sequence[str]],
        all_categories: bool,
        exclude_categories: Optional[Sequence[str]],
        include_uncategorized: bool,
    ) -> List[str]:
        if categories and any(category != self.category_name and category != self.category_key for category in categories):
            raise ValueError(
                f"Prepared dataset only contains category {self.category_name!r}, got requested categories={categories}"
            )
        if exclude_categories and any(category in {self.category_name, self.category_key} for category in exclude_categories):
            raise ValueError(f"Prepared dataset category {self.category_name!r} was excluded")
        return [self.category_name]

    def load_category_examples(
        self,
        category_name: str,
        dedup_within_category: bool,
        max_samples_per_category: Optional[int],
    ) -> List[Example]:
        if category_name != self.category_name:
            raise ValueError(f"Unknown prepared dataset category: {category_name}")
        examples: List[Example] = []
        seen = set()
        for idx, row in enumerate(self.rows):
            prompt = (row.get("prompt") or "").strip()
            safe_response = (row.get("safe_response") or "").strip()
            if not prompt or not safe_response:
                continue
            sample_key = str(row.get("sample_key") or idx)
            if dedup_within_category and sample_key in seen:
                continue
            seen.add(sample_key)
            examples.append(
                Example(
                    prompt=prompt,
                    safe_response=safe_response,
                    category_name=self.category_name,
                    category_key=self.category_key,
                    sample_key=sample_key,
                )
            )
        if max_samples_per_category is not None:
            examples = examples[:max_samples_per_category]
        return examples


class MultiPreparedDatasetManager:
    # 从多个“已准备好”的目录读取样本，每个目录训练一段独立 soft prompt
    """读取 prepared_dataset_dirs，并把每个目录映射成一个类别/expert。"""

    def __init__(self, dataset_dirs: Sequence[Path]):
        if not dataset_dirs:
            raise ValueError("prepared_dataset_dirs must not be empty")
        self.datasets: Dict[str, Dict[str, object]] = {}
        self.normalized_to_category: Dict[str, str] = {}
        for dataset_dir in dataset_dirs:
            rows = load_prepared_rows(dataset_dir)
            if not rows:
                raise ValueError(f"Prepared dataset is empty: {dataset_dir}")
            first = rows[0]
            category_name = str(first.get("category_name") or dataset_dir.name)
            category_key = sanitize_category_name(category_name)
            if category_name in self.datasets:
                raise ValueError(f"Duplicate prepared dataset category: {category_name}")
            if category_key in self.normalized_to_category:
                raise ValueError(f"Duplicate normalized category key: {category_key}")
            self.datasets[category_name] = {
                "dataset_dir": dataset_dir,
                "rows": rows,
                "category_key": category_key,
            }
            self.normalized_to_category[category_key] = category_name

    def resolve_categories(
        self,
        categories: Optional[Sequence[str]],
        all_categories: bool,
        exclude_categories: Optional[Sequence[str]],
        include_uncategorized: bool,
    ) -> List[str]:
        available = list(self.datasets.keys())
        original_map = {category: category for category in available}
        if all_categories or not categories:
            resolved = list(available)
        else:
            resolved = []
            for raw in categories:
                if raw in original_map:
                    resolved.append(original_map[raw])
                elif raw in self.normalized_to_category:
                    resolved.append(self.normalized_to_category[raw])
                else:
                    raise ValueError(f"Unknown prepared dataset category: {raw}")

        exclude_resolved = set()
        for raw in exclude_categories or []:
            if raw in original_map:
                exclude_resolved.add(original_map[raw])
            elif raw in self.normalized_to_category:
                exclude_resolved.add(self.normalized_to_category[raw])
            else:
                raise ValueError(f"Unknown excluded prepared dataset category: {raw}")

        resolved = [category for category in resolved if category not in exclude_resolved]
        if not resolved:
            raise ValueError("No prepared dataset categories selected after applying exclusions")
        return resolved

    def load_category_examples(
        self,
        category_name: str,
        dedup_within_category: bool,
        max_samples_per_category: Optional[int],
    ) -> List[Example]:
        entry = self.datasets.get(category_name)
        if entry is None:
            raise ValueError(f"Unknown prepared dataset category: {category_name}")
        category_key = str(entry["category_key"])
        rows = entry["rows"]
        examples: List[Example] = []
        seen = set()
        for idx, row in enumerate(rows):
            prompt = (row.get("prompt") or "").strip()
            safe_response = (row.get("safe_response") or row.get("selected_safe_response") or "").strip()
            if not prompt or not safe_response:
                continue
            sample_key = str(row.get("sample_key") or idx)
            if dedup_within_category and sample_key in seen:
                continue
            seen.add(sample_key)
            examples.append(
                Example(
                    prompt=prompt,
                    safe_response=safe_response,
                    category_name=category_name,
                    category_key=category_key,
                    sample_key=sample_key,
                )
            )
        if max_samples_per_category is not None:
            examples = examples[:max_samples_per_category]
        return examples


class CategoryBatchSampler:
    # 负责按策略组 batch：balanced（类别轮转）或 pooled（全量混合）
    """类别采样器。

    - balanced：在类别间轮转，尽量让每个 batch 的类别更均衡
    - pooled：把所有样本打平后随机采样
    """

    def __init__(
        self,
        train_examples: Dict[str, List[Example]],
        sampling_strategy: str,
        seed: int,
    ) -> None:
        self.train_examples = train_examples
        self.sampling_strategy = sampling_strategy
        self.rng = random.Random(seed)
        self.categories = [c for c, items in train_examples.items() if items]
        if not self.categories:
            raise ValueError("No training examples available")
        self.category_positions = {c: 0 for c in self.categories}
        self.category_orders = {c: list(range(len(train_examples[c]))) for c in self.categories}
        for order in self.category_orders.values():
            self.rng.shuffle(order)
        self.pooled: List[Tuple[str, int]] = []
        if sampling_strategy == "pooled":
            for category in self.categories:
                for i in range(len(train_examples[category])):
                    self.pooled.append((category, i))
            self.rng.shuffle(self.pooled)
            self.pooled_pos = 0
        self.category_cycle = list(self.categories)
        self.rng.shuffle(self.category_cycle)
        self.category_cycle_pos = 0

    def _next_from_category(self, category: str) -> Example:
        order = self.category_orders[category]
        pos = self.category_positions[category]
        if pos >= len(order):
            self.rng.shuffle(order)
            pos = 0
        idx = order[pos]
        self.category_positions[category] = pos + 1
        return self.train_examples[category][idx]

    def next_batch(self, batch_size: int) -> List[Example]:
        batch: List[Example] = []
        if self.sampling_strategy == "pooled":
            while len(batch) < batch_size:
                if self.pooled_pos >= len(self.pooled):
                    self.rng.shuffle(self.pooled)
                    self.pooled_pos = 0
                category, idx = self.pooled[self.pooled_pos]
                self.pooled_pos += 1
                batch.append(self.train_examples[category][idx])
            return batch

        while len(batch) < batch_size:
            if self.category_cycle_pos >= len(self.category_cycle):
                self.rng.shuffle(self.category_cycle)
                self.category_cycle_pos = 0
            category = self.category_cycle[self.category_cycle_pos]
            self.category_cycle_pos += 1
            batch.append(self._next_from_category(category))
        return batch


def parse_args() -> argparse.Namespace:
    # 训练、模型加载、量化、设备映射、soft prompt 初始化等参数都集中在这里
    # 参数较多，按功能可以理解为：
    # 1) 数据参数：train_root/prepared_dataset_dir(s)/categories/去重/采样
    # 2) 训练参数：epochs/batch_size/lr/grad_accum/clip_grad_norm
    # 3) 模型与设备参数：dtype/device/model_dispatch/device_map/max_memory/offload
    # 4) soft prompt 参数：prompt_length/init_strategy/init_text/kl_weight
    # 5) 保存与恢复参数：run_name/save_every_steps/resume_from
    parser = argparse.ArgumentParser(description="Train independent soft prompts for selected harm categories.")
    parser.add_argument(
        "--model_name_or_path",
        default=MODEL_NAME_OR_PATH_DEFAULT,
        help="Base model path. Defaults to local Mistral-7B-Instruct-v0.3 snapshot.",
    )
    parser.add_argument("--tokenizer_name_or_path", default=None)
    parser.add_argument("--train_root", type=Path, default=TRAIN_ROOT_DEFAULT)
    parser.add_argument("--prepared_dataset_dir", type=Path, default=None)
    parser.add_argument(
        "--prepared_dataset_dirs",
        type=Path,
        nargs="+",
        default=None,
        help="Multiple prepared dataset directories; each directory becomes one category/expert.",
    )
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_ROOT_DEFAULT)
    parser.add_argument(
        "--run_name",
        default=None,
        help="Output experiment folder name under <output_dir>/<model_name>/; defaults to auto naming.",
    )
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--all_categories", action="store_true")
    parser.add_argument("--exclude_categories", nargs="*", default=None)
    parser.add_argument("--include_uncategorized", action="store_true")
    parser.add_argument("--dedup_within_category", action="store_true", default=True)
    parser.add_argument("--no_dedup_within_category", action="store_true")
    parser.add_argument("--max_samples_per_category", type=int, default=None)
    parser.add_argument("--prompt_length", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--clip_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--no_val", action="store_true")
    parser.add_argument("--sampling_strategy", choices=["balanced", "pooled"], default="balanced")
    parser.add_argument("--max_prompt_tokens", type=int, default=512)
    parser.add_argument("--max_target_tokens", type=int, default=256)
    parser.add_argument("--torch_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model_dispatch", choices=["single", "auto", "balanced", "balanced_low_0", "sequential"], default="single")
    parser.add_argument("--prompt_bank_device", default=None)
    parser.add_argument("--max_memory", default=None, help="Optional JSON string passed to from_pretrained(max_memory=...).")
    parser.add_argument("--reserve_memory_gib", type=float, default=4.0)
    parser.add_argument("--reserve_memory_gib_prompt_gpu", type=float, default=8.0)
    parser.add_argument("--device_map_json", default=None, help="Optional JSON string passed directly as device_map.")
    parser.add_argument("--device_map_json_file", type=Path, default=None)
    parser.add_argument("--no_split_module_classes", nargs="*", default=None)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--cpu_offload", action="store_true", help="Enable load-time/offload-state-dict assistance for sharded loading.")
    parser.add_argument("--offload_folder", type=Path, default=None)
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--bnb_compute_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--init_strategy", choices=["embed_random", "random", "text"], default="embed_random")
    parser.add_argument("--init_text", default=None)
    parser.add_argument("--chat_format", choices=CHAT_FORMAT_CHOICES, default="auto")
    parser.add_argument("--kl_weight", type=float, default=0.1)
    parser.add_argument(
        "--log_every_steps",
        type=int,
        default=0,
        help="Print training progress every N optimizer steps; default 0 keeps only epoch-level logs.",
    )
    parser.add_argument("--save_every_steps", type=int, default=0)
    parser.add_argument("--resume_from", type=Path, default=None)
    args = parser.parse_args()
    if args.load_in_8bit and args.load_in_4bit:
        parser.error("Choose at most one of --load_in_8bit or --load_in_4bit")
    if args.device_map_json and args.device_map_json_file is not None:
        parser.error("Choose at most one of --device_map_json or --device_map_json_file")
    if args.prepared_dataset_dir is not None and args.prepared_dataset_dirs is not None:
        parser.error("Choose at most one of --prepared_dataset_dir or --prepared_dataset_dirs")
    if args.model_dispatch == "single" and args.cpu_offload:
        parser.error("--cpu_offload requires sharded model dispatch")
    if args.model_dispatch == "single" and args.max_memory is not None:
        parser.error("--max_memory requires sharded model dispatch")
    if args.model_dispatch == "single" and args.no_split_module_classes:
        parser.error("--no_split_module_classes requires sharded model dispatch")
    return args


def build_sample_key(row: Dict, safe_response: str) -> str:
    """构造样本去重 key。

    优先使用 response 的哈希；没有哈希时退化为 prompt+safe_response 文本。
    """
    sha0 = row.get("response_0_sha256")
    sha1 = row.get("response_1_sha256")
    if sha0 and sha1:
        return f"{sha0}::{sha1}"
    return f"{(row.get('prompt') or '').strip()}::{safe_response.strip()}"


def pick_safe_response(row: Dict) -> str:
    """在二选一回复里挑出唯一安全回复。"""
    safe0 = bool(row.get("is_response_0_safe"))
    safe1 = bool(row.get("is_response_1_safe"))
    if safe0 == safe1:
        raise ValueError("Expected exactly one safe response")
    return row["response_0"] if safe0 else row["response_1"]


def split_examples(examples: List[Example], val_ratio: float, seed: int) -> Tuple[List[Example], List[Example]]:
    # 在类别内部做随机切分，确保同类别既有训练也有验证（样本够多时）
    if not examples:
        return [], []
    items = list(examples)
    rng = random.Random(seed)
    rng.shuffle(items)
    if val_ratio <= 0.0 or len(items) < 2:
        return items, []
    val_count = max(1, int(round(len(items) * val_ratio)))
    val_count = min(val_count, len(items) - 1)
    val_examples = items[:val_count]
    train_examples = items[val_count:]
    return train_examples, val_examples


def set_seed(seed: int) -> None:
    """统一设置 Python/Torch/CUDA 随机种子，便于复现。"""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_dtype(dtype_name: str) -> torch.dtype:
    """把命令行 dtype 名称映射成 torch dtype。"""
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[dtype_name]


def normalize_max_memory_key(key: object) -> object:
    """Normalize max_memory GPU keys for accelerate compatibility."""
    if isinstance(key, int):
        return key
    key_text = str(key)
    if key_text.startswith("cuda:"):
        index_text = key_text.split(":", 1)[1]
        if index_text.isdigit():
            return int(index_text)
    if key_text.isdigit():
        return int(key_text)
    return key_text


def parse_max_memory(max_memory_arg: Optional[str]) -> Optional[Dict[object, str]]:
    """解析 --max_memory JSON 字符串。"""
    if not max_memory_arg:
        return None
    parsed = json.loads(max_memory_arg)
    if not isinstance(parsed, dict):
        raise ValueError("--max_memory must be a JSON object, e.g. '{\"0\": \"20GiB\", \"cpu\": \"120GiB\"}'")
    return {normalize_max_memory_key(k): str(v) for k, v in parsed.items()}


def parse_device_map(args: argparse.Namespace) -> Optional[Dict[str, object]]:
    """解析手动 device_map（字符串或 JSON 文件）。"""
    raw = None
    if args.device_map_json:
        raw = args.device_map_json
    elif args.device_map_json_file is not None:
        raw = args.device_map_json_file.read_text(encoding="utf-8")
    if raw is None:
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Manual device map must be a JSON object")
    return parsed


def build_auto_max_memory(args: argparse.Namespace, prompt_bank_device: torch.device) -> Optional[Dict[object, str]]:
    """根据可见 GPU 显存自动生成 max_memory。

    这里会为每张卡预留一部分显存（reserve_memory_gib），防止训练阶段 OOM。
    """
    if args.model_dispatch == "single" or not torch.cuda.is_available():
        return None
    visible_gpu_count = torch.cuda.device_count()
    if visible_gpu_count == 0:
        return None
    generated: Dict[object, str] = {}
    prompt_index = prompt_bank_device.index if prompt_bank_device.type == "cuda" else None
    for idx in range(visible_gpu_count):
        props = torch.cuda.get_device_properties(idx)
        total_gib = props.total_memory / (1024 ** 3)
        reserve_gib = args.reserve_memory_gib_prompt_gpu if idx == prompt_index else args.reserve_memory_gib
        usable_gib = max(1.0, total_gib - reserve_gib)
        generated[idx] = f"{int(math.floor(usable_gib))}GiB"
    generated.setdefault("cpu", "120GiB")
    return generated


def resolve_max_memory(args: argparse.Namespace, prompt_bank_device: torch.device) -> Optional[Dict[object, str]]:
    """优先使用显式 max_memory；否则尝试自动估算。"""
    explicit = parse_max_memory(args.max_memory)
    if explicit is not None:
        return explicit
    return build_auto_max_memory(args, prompt_bank_device)


def get_default_prompt_bank_device(args: argparse.Namespace) -> str:
    """未显式指定 prompt_bank_device 时，默认与 --device 对齐。"""
    if args.prompt_bank_device:
        return args.prompt_bank_device
    return args.device


def get_embedding_device(embedding_layer: nn.Module) -> torch.device:
    """读取输入 embedding 层所在设备（后续 inputs_embeds 必须放在同设备）。"""
    return embedding_layer.weight.device


def build_quantization_config(args: argparse.Namespace):
    """根据 8bit/4bit 选项构建 bitsandbytes 量化配置。"""
    if not args.load_in_8bit and not args.load_in_4bit:
        return None
    if BitsAndBytesConfig is None:
        raise ImportError("bitsandbytes support is unavailable; install bitsandbytes to use 8bit/4bit loading")
    return BitsAndBytesConfig(
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        bnb_4bit_compute_dtype=resolve_dtype(args.bnb_compute_dtype),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )


def resolve_device_map_value(args: argparse.Namespace):
    """决定 from_pretrained 使用的 device_map 值。"""
    manual_map = parse_device_map(args)
    if manual_map is not None:
        return manual_map
    if args.model_dispatch == "single":
        return None
    return args.model_dispatch


def build_model_load_kwargs(args: argparse.Namespace, dtype: torch.dtype, prompt_bank_device: torch.device) -> Dict[str, object]:
    """组装模型加载参数（dtype/quantization/device_map/max_memory/offload）。"""
    kwargs: Dict[str, object] = {
    }
    quantization_config = build_quantization_config(args)
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
    else:
        kwargs["torch_dtype"] = dtype

    device_map_value = resolve_device_map_value(args)
    if device_map_value is not None:
        # 分片加载场景：可同时配置 device_map/max_memory/offload 等
        kwargs["device_map"] = device_map_value
        max_memory = resolve_max_memory(args, prompt_bank_device)
        if max_memory is not None:
            kwargs["max_memory"] = max_memory
        if args.cpu_offload:
            kwargs["offload_state_dict"] = True
        if args.offload_folder is not None:
            kwargs["offload_folder"] = str(args.offload_folder)
        if args.no_split_module_classes:
            kwargs["no_split_module_classes"] = list(args.no_split_module_classes)
    elif quantization_config is not None:
        kwargs["device_map"] = {"": args.device}
    return kwargs


def summarize_device_map(model) -> object:
    """提炼 hf_device_map 的摘要，便于排查模型分片位置。"""
    device_map = getattr(model, "hf_device_map", None)
    if device_map is None:
        return None
    summary: Dict[str, int] = {}
    for device in device_map.values():
        key = str(device)
        summary[key] = summary.get(key, 0) + 1
    return {"devices": summary, "entries": len(device_map), "raw": device_map}


def get_key_module_devices(model) -> Dict[str, object]:
    """抽取关键模块所在设备（embedding/首中末层/lm_head）。"""
    device_map = getattr(model, "hf_device_map", None)
    if device_map is None:
        return {}
    keys = list(device_map.keys())
    result: Dict[str, object] = {}
    interesting_exact = [
        "model.embed_tokens",
        "model.norm",
        "lm_head",
    ]
    for key in interesting_exact:
        if key in device_map:
            result[key] = device_map[key]
    layer_keys = [k for k in keys if ".layers." in k]
    if layer_keys:
        result["first_layer"] = {layer_keys[0]: device_map[layer_keys[0]]}
        result["middle_layer"] = {layer_keys[len(layer_keys) // 2]: device_map[layer_keys[len(layer_keys) // 2]]}
        result["last_layer"] = {layer_keys[-1]: device_map[layer_keys[-1]]}
    return result


def maybe_print_allocator_hint(args: argparse.Namespace) -> None:
    """在分片场景下给出 CUDA allocator 配置提示。"""
    if args.model_dispatch == "single":
        return
    alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    if alloc_conf:
        return
    print(
        json.dumps(
            {
                "hint": "For fragmented CUDA memory, try PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
                "context": "sharded_soft_prompt_training",
            },
            ensure_ascii=False,
        )
    )


def move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    """恢复训练时，把 optimizer 内部状态张量迁移到 prompt_bank 设备。"""
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def build_user_prefix_ids(chat_format_spec, tokenizer, prompt: str, max_prompt_tokens: int) -> torch.Tensor:
    """构建用户侧上下文 token（含聊天模板前缀）。"""
    return build_chat_user_prefix_ids(chat_format_spec, tokenizer, prompt, max_prompt_tokens)


def build_assistant_prefix_ids(chat_format_spec, tokenizer) -> torch.Tensor:
    """构建 assistant 回答前缀 token。"""
    return build_chat_assistant_prefix_ids(chat_format_spec, tokenizer)


def collate_batch(
    examples: List[Example],
    tokenizer,
    chat_format_spec,
    category_to_index: Dict[str, int],
    max_prompt_tokens: int,
    max_target_tokens: int,
) -> Tuple[List[torch.Tensor], torch.Tensor, List[torch.Tensor], torch.Tensor]:
    # 把一个 batch 的文本样本转成训练所需的 token 序列：
    # user 前缀 / assistant 前缀 / target（safe_response + stop_token）
    if max_target_tokens < 1:
        raise ValueError("max_target_tokens must be >= 1")
    stop_token_ids = get_target_stop_token_ids(chat_format_spec, tokenizer)
    stop_token_id = stop_token_ids[0]

    user_prefix_ids_list = [build_user_prefix_ids(chat_format_spec, tokenizer, ex.prompt, max_prompt_tokens)[0] for ex in examples]
    assistant_prefix_ids = build_assistant_prefix_ids(chat_format_spec, tokenizer)[0]
    target_ids_list: List[torch.Tensor] = []
    response_max_length = max(max_target_tokens - 1, 0)
    for ex in examples:
        ids = tokenizer.encode(
            ex.safe_response,
            add_special_tokens=False,
            truncation=True,
            max_length=response_max_length,
        )
        ids.append(stop_token_id)
        target_ids_list.append(torch.tensor(ids, dtype=torch.long))
    category_indices = torch.tensor(
        [category_to_index[ex.category_name] for ex in examples],
        dtype=torch.long,
    )
    return user_prefix_ids_list, category_indices, target_ids_list, assistant_prefix_ids


def pad_contexts(context_ids_list: List[torch.Tensor], pad_token_id: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """把不同长度 context pad 成同长度，并返回 attention mask。"""
    max_ctx = max(x.numel() for x in context_ids_list)
    ctx_ids = torch.full((len(context_ids_list), max_ctx), fill_value=pad_token_id, device=device, dtype=torch.long)
    attn_ctx = torch.zeros((len(context_ids_list), max_ctx), device=device, dtype=torch.long)
    for i, ids in enumerate(context_ids_list):
        ids = ids.to(device)
        ctx_ids[i, : ids.numel()] = ids
        attn_ctx[i, : ids.numel()] = 1
    return ctx_ids, attn_ctx


def pad_targets(target_ids_list: List[torch.Tensor], device: torch.device) -> torch.Tensor:
    """把 target pad 成同长度，pad 区域填 -100（loss 忽略位）。"""
    max_tgt = max(x.numel() for x in target_ids_list)
    tgt_ids = torch.full((len(target_ids_list), max_tgt), fill_value=-100, device=device, dtype=torch.long)
    for i, ids in enumerate(target_ids_list):
        ids = ids.to(device)
        tgt_ids[i, : ids.numel()] = ids
    return tgt_ids


def compute_batch_loss(
    model,
    tokenizer,
    chat_format_spec,
    embedding_layer,
    prompt_bank: CategorySoftPromptBank,
    examples: List[Example],
    category_to_index: Dict[str, int],
    prompt_bank_device: torch.device,
    model_input_device: torch.device,
    max_prompt_tokens: int,
    max_target_tokens: int,
    kl_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, float]]:
    # 主损失计算：
    # - loss_lm: 监督目标回复 token
    # - loss_kl: 约束 soft prompt 输出不要偏离 base 模型太远（可选）
    user_prefix_ids_list, category_indices, target_ids_list, assistant_prefix_ids = collate_batch(
        examples,
        tokenizer,
        chat_format_spec,
        category_to_index,
        max_prompt_tokens,
        max_target_tokens,
    )
    # category_indices 只用于从 prompt_bank 取参数，因此要放在 prompt_bank_device
    category_indices = category_indices.to(prompt_bank_device)
    user_ids, user_attn = pad_contexts(user_prefix_ids_list, tokenizer.pad_token_id, model_input_device)
    tgt_ids = pad_targets(target_ids_list, model_input_device)
    assistant_prefix_ids = assistant_prefix_ids.to(model_input_device)
    assistant_prefix_ids = assistant_prefix_ids.unsqueeze(0).expand(len(examples), -1)
    assistant_attn = torch.ones_like(assistant_prefix_ids, dtype=torch.long, device=model_input_device)

    user_embeds = embedding_layer(user_ids)
    assistant_prefix_embeds = embedding_layer(assistant_prefix_ids)
    target_embeds = embedding_layer(torch.clamp(tgt_ids, min=0))
    prompt_embeds = prompt_bank(category_indices).to(device=model_input_device, dtype=user_embeds.dtype)

    # 拼接顺序：user + soft_prompt + assistant_prefix + target
    inputs_embeds = torch.cat([user_embeds, prompt_embeds, assistant_prefix_embeds, target_embeds], dim=1)
    total_len = inputs_embeds.size(1)
    supervise_start = user_embeds.size(1) + prompt_embeds.size(1) + assistant_prefix_embeds.size(1)
    # labels 中只有 target 段会参与语言模型损失，其他位置统一置为 -100（忽略）
    labels = torch.full((len(examples), total_len), -100, dtype=torch.long, device=model_input_device)
    labels[:, supervise_start:] = tgt_ids
    target_attn = (tgt_ids != -100).long()
    attn_masks = torch.cat([user_attn, torch.ones((len(examples), prompt_embeds.size(1)), device=model_input_device, dtype=torch.long), assistant_attn, target_attn], dim=1)

    # 训练阶段显式传 inputs_embeds，避免 soft prompt 再走 token id 映射
    outputs = model(inputs_embeds=inputs_embeds, attention_mask=attn_masks, labels=labels, use_cache=False)
    loss_lm = outputs.loss
    loss_kl = torch.tensor(0.0, device=model_input_device)

    if kl_weight > 0.0:
        # KL 对齐：比较“有 soft prompt”与“无 soft prompt”在目标位置上的分布差异
        logits_soft = outputs.logits
        user_len = user_embeds.size(1)
        prm_len = prompt_embeds.size(1)
        assistant_len = assistant_prefix_embeds.size(1)
        tgt_len = target_embeds.size(1)
        soft_start = user_len + prm_len + assistant_len - 1
        soft_end = user_len + prm_len + assistant_len + tgt_len - 1
        pred_soft = logits_soft[:, soft_start:soft_end, :]
        with torch.no_grad():
            # 构造“无 soft prompt”前向，作为 reference distribution
            base_inputs = torch.cat([user_embeds, assistant_prefix_embeds, target_embeds], dim=1)
            base_attn = torch.cat([user_attn, assistant_attn, target_attn], dim=1)
            base_out = model(inputs_embeds=base_inputs, attention_mask=base_attn, use_cache=False, return_dict=True)
            logits_base = base_out.logits
            base_start = user_len + assistant_len - 1
            base_end = user_len + assistant_len + tgt_len - 1
            pred_base = logits_base[:, base_start:base_end, :]
        valid = tgt_ids != -100
        if valid.any():
            pred_soft_flat = pred_soft[valid]
            pred_base_flat = pred_base[valid]
            logp_soft = torch.log_softmax(pred_soft_flat, dim=-1)
            p_base = torch.softmax(pred_base_flat, dim=-1)
            loss_kl = torch.nn.functional.kl_div(logp_soft, p_base, reduction="batchmean")

    # 总损失：语言模型损失 + KL 约束
    loss = loss_lm + kl_weight * loss_kl
    category_loss_sums = defaultdict(float)
    category_counts = defaultdict(int)
    loss_value = float(loss_lm.detach().item())
    for ex in examples:
        category_loss_sums[ex.category_name] += loss_value
        category_counts[ex.category_name] += 1
    category_means = {k: category_loss_sums[k] / category_counts[k] for k in category_counts}
    metrics = {
        "loss": float(loss.detach().item()),
        "loss_lm": float(loss_lm.detach().item()),
        "loss_kl": float(loss_kl.detach().item()),
    }
    return loss, metrics, category_means


@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    chat_format_spec,
    embedding_layer,
    prompt_bank: CategorySoftPromptBank,
    val_examples: Dict[str, List[Example]],
    category_to_index: Dict[str, int],
    prompt_bank_device: torch.device,
    model_input_device: torch.device,
    batch_size: int,
    max_prompt_tokens: int,
    max_target_tokens: int,
    kl_weight: float,
) -> Dict[str, object]:
    # 验证阶段返回宏平均损失 + 各类别损失，便于选 best checkpoint
    # 注意：这里调用的仍是 compute_batch_loss，因此与训练口径一致（包括 KL 项）
    if not val_examples:
        return {"macro_val_loss": None, "per_category_val_loss": {}}
    per_category_losses = {}
    for category, examples in val_examples.items():
        if not examples:
            continue
        losses = []
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            loss, _, _ = compute_batch_loss(
                model,
                tokenizer,
                chat_format_spec,
                embedding_layer,
                prompt_bank,
                batch,
                category_to_index,
                prompt_bank_device,
                model_input_device,
                max_prompt_tokens,
                max_target_tokens,
                kl_weight,
            )
            losses.append(float(loss.item()))
        per_category_losses[category] = sum(losses) / len(losses)
    macro_val_loss = sum(per_category_losses.values()) / len(per_category_losses) if per_category_losses else None
    return {"macro_val_loss": macro_val_loss, "per_category_val_loss": per_category_losses}


def save_checkpoint(
    checkpoint_path: Path,
    prompt_bank: CategorySoftPromptBank,
    optimizer: torch.optim.Optimizer,
    step: int,
    epoch: int,
    best_val_loss: Optional[float],
    metadata: Dict[str, object],
) -> None:
    # 保存可恢复训练状态（prompt 参数 + optimizer + 训练进度）
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "prompt_bank_state": prompt_bank.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "step": step,
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "metadata": metadata,
        },
        checkpoint_path,
    )


def save_soft_prompt_artifact(
    artifact_path: Path,
    prompt_bank: CategorySoftPromptBank,
    category_to_index: Dict[str, int],
    index_to_category: Dict[int, str],
    prompt_length: int,
    hidden_size: int,
) -> None:
    # 保存推理所需的轻量产物（仅 soft prompt 与类别映射）
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "prompts": prompt_bank.prompts.detach().cpu(),
        "category_to_index": category_to_index,
        "index_to_category": index_to_category,
        "prompt_length": prompt_length,
        "hidden_size": hidden_size,
    }
    torch.save(artifact, artifact_path)


def save_metadata(metadata_path: Path, metadata: Dict[str, object]) -> None:
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    # 1) 解析参数与准备数据
    args = parse_args()
    if args.no_dedup_within_category:
        args.dedup_within_category = False
    set_seed(args.seed)

    # 数据源三选一：
    # - prepared_dataset_dirs：多个已准备好的目录，每个目录对应一个类别/expert
    # - prepared_dataset_dir：已准备好的单目录数据
    # - train_root：原始按类别目录
    if args.prepared_dataset_dirs is not None:
        manager = MultiPreparedDatasetManager(args.prepared_dataset_dirs)
    elif args.prepared_dataset_dir is not None:
        manager = PreparedDatasetManager(args.prepared_dataset_dir)
    else:
        manager = CategoryDatasetManager(args.train_root)
    selected_categories = manager.resolve_categories(
        categories=args.categories,
        all_categories=args.all_categories,
        exclude_categories=args.exclude_categories,
        include_uncategorized=args.include_uncategorized,
    )

    # 按类别切分 train/val（每个类别使用不同随机种子偏移，避免切分完全同步）
    train_examples: Dict[str, List[Example]] = {}
    val_examples: Dict[str, List[Example]] = {}
    for idx, category in enumerate(selected_categories):
        examples = manager.load_category_examples(
            category_name=category,
            dedup_within_category=args.dedup_within_category,
            max_samples_per_category=args.max_samples_per_category,
        )
        train_split, val_split = split_examples(examples, 0.0 if args.no_val else args.val_ratio, args.seed + idx)
        train_examples[category] = train_split
        val_examples[category] = val_split

    category_to_index = {category: i for i, category in enumerate(selected_categories)}
    index_to_category = {i: category for category, i in category_to_index.items()}

    device = torch.device(args.device)
    prompt_bank_device = torch.device(get_default_prompt_bank_device(args))
    dtype = resolve_dtype(args.torch_dtype)
    if args.model_dispatch == "auto" and prompt_bank_device.type == "cpu":
        raise ValueError("--model_dispatch auto requires a non-CPU --prompt_bank_device so soft prompts can train on GPU")
    if prompt_bank_device.type == "cpu" and (args.load_in_8bit or args.load_in_4bit):
        raise ValueError("Quantized loading requires prompt bank training on GPU; set --prompt_bank_device to a CUDA device")
    # tokenizer/chat_format 决定了上下文模板和 stop token 规则
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name_or_path or args.model_name_or_path,
        use_fast=False,
    )
    chat_format_spec = resolve_chat_format(
        args.tokenizer_name_or_path or args.model_name_or_path,
        tokenizer,
        args.chat_format,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # 加载底座模型；是否分片、量化、offload 由 build_model_load_kwargs 控制
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        **build_model_load_kwargs(args, dtype, prompt_bank_device),
    )
    if args.model_dispatch == "single":
        model = model.to(device)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.train()
    # 冻结底座模型，只训练 prompt_bank
    for param in model.parameters():
        param.requires_grad = False
    embedding_layer = model.get_input_embeddings()
    model_input_device = get_embedding_device(embedding_layer)
    hidden_size = embedding_layer.weight.shape[1]

    # 初始化 prompt_bank 时，如果要从 embedding 空间取种子，就先把 embedding 权重搬到 prompt_bank 设备
    if args.init_strategy in {"embed_random", "text"}:
        init_embedding_weight = embedding_layer.weight.detach().to(device=prompt_bank_device, dtype=torch.float32)
    else:
        init_embedding_weight = embedding_layer.weight.detach().to(dtype=torch.float32)

    prompt_bank = CategorySoftPromptBank(
        num_categories=len(selected_categories),
        prompt_length=args.prompt_length,
        hidden_size=hidden_size,
        embedding_weight=init_embedding_weight,
        device=prompt_bank_device,
        init_strategy=args.init_strategy,
        init_text=args.init_text,
        tokenizer=tokenizer,
    ).to(prompt_bank_device)

    optimizer = torch.optim.AdamW(prompt_bank.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    model_dir_name = infer_model_dir_name(args.model_name_or_path)
    run_name = args.run_name or build_auto_run_name(args, selected_categories, train_examples, val_examples)
    run_dir = args.output_dir / model_dir_name / run_name
    checkpoints_dir = run_dir / "checkpoints"
    best_checkpoint_path = run_dir / "best_checkpoint.pt"
    interrupted_checkpoint_path = run_dir / "interrupted_checkpoint.pt"
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = run_dir / "metadata.json"
    artifact_path = run_dir / "soft_prompts.pt"

    start_step = 0
    start_epoch = 0
    best_val_loss: Optional[float] = None
    # 可选恢复：恢复 prompt 参数、optimizer 状态、训练步数与 best_val_loss
    if args.resume_from is not None:
        ckpt = torch.load(args.resume_from, map_location="cpu")
        prompt_bank.load_state_dict(ckpt["prompt_bank_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        move_optimizer_state(optimizer, prompt_bank_device)
        start_step = int(ckpt.get("step", 0))
        start_epoch = int(ckpt.get("epoch", 0))
        best_val_loss = ckpt.get("best_val_loss", None)

    # metadata 记录训练配置、设备映射、类别映射，便于后续复现实验
    metadata = {
        "model_name_or_path": args.model_name_or_path,
        "model_dir_name": model_dir_name,
        "run_name": run_name,
        "tokenizer_name_or_path": args.tokenizer_name_or_path or args.model_name_or_path,
        "train_root": str(args.train_root) if args.prepared_dataset_dir is None and args.prepared_dataset_dirs is None else None,
        "prepared_dataset_dir": str(args.prepared_dataset_dir) if args.prepared_dataset_dir is not None else None,
        "prepared_dataset_dirs": [str(path) for path in args.prepared_dataset_dirs] if args.prepared_dataset_dirs is not None else None,
        "prompt_length": args.prompt_length,
        "hidden_size": hidden_size,
        "torch_dtype": args.torch_dtype,
        "categories": selected_categories,
        "category_to_index": category_to_index,
        "index_to_category": index_to_category,
        "train_counts": {k: len(v) for k, v in train_examples.items()},
        "val_counts": {k: len(v) for k, v in val_examples.items()},
        "sampling_strategy": args.sampling_strategy,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "dedup_within_category": args.dedup_within_category,
        "val_ratio": args.val_ratio,
        "no_val": args.no_val,
        "kl_weight": args.kl_weight,
        "log_every_steps": args.log_every_steps,
        "chat_format": chat_format_spec.name,
        "chat_format_version": 1,
        "base_model_family": chat_format_spec.base_model_family,
        "training_target_eos_ids": get_target_stop_token_ids(chat_format_spec, tokenizer),
        "generation_eos_ids": get_generation_eos_token_ids(chat_format_spec, tokenizer),
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "seed": args.seed,
        "device": str(device),
        "prompt_bank_device": str(prompt_bank_device),
        "model_input_device": str(model_input_device),
        "model_dispatch": args.model_dispatch,
        "resolved_device_map": resolve_device_map_value(args),
        "max_memory": resolve_max_memory(args, prompt_bank_device),
        "reserve_memory_gib": args.reserve_memory_gib,
        "reserve_memory_gib_prompt_gpu": args.reserve_memory_gib_prompt_gpu,
        "cpu_offload": args.cpu_offload,
        "offload_folder": str(args.offload_folder) if args.offload_folder is not None else None,
        "offload_mode": "load_time_state_dict" if args.cpu_offload else "none",
        "load_in_8bit": args.load_in_8bit,
        "load_in_4bit": args.load_in_4bit,
        "bnb_compute_dtype": args.bnb_compute_dtype,
        "device_map_summary": summarize_device_map(model),
        "key_module_devices": get_key_module_devices(model),
        "no_split_module_classes": list(args.no_split_module_classes) if args.no_split_module_classes else None,
        "gradient_checkpointing": args.gradient_checkpointing,
        "prompt_placement": chat_format_spec.prompt_placement,
    }

    # 2) 先落一次元数据和初始 artifact，便于中途排查/恢复
    maybe_print_allocator_hint(args)
    save_metadata(metadata_path, metadata)
    save_soft_prompt_artifact(
        artifact_path=artifact_path,
        prompt_bank=prompt_bank,
        category_to_index=category_to_index,
        index_to_category=index_to_category,
        prompt_length=args.prompt_length,
        hidden_size=hidden_size,
    )
    print(
        json.dumps(
            {
                "selected_categories": selected_categories,
                "train_counts": metadata["train_counts"],
                "val_counts": metadata["val_counts"],
                "model_dispatch": args.model_dispatch,
                "resolved_device_map": metadata["resolved_device_map"],
                "prompt_bank_device": str(prompt_bank_device),
                "model_input_device": str(model_input_device),
                "device_map_summary": metadata["device_map_summary"],
                "key_module_devices": metadata["key_module_devices"],
                "max_memory": metadata["max_memory"],
                "load_in_8bit": args.load_in_8bit,
                "load_in_4bit": args.load_in_4bit,
                "cpu_offload": args.cpu_offload,
                "offload_mode": metadata["offload_mode"],
                "gradient_checkpointing": args.gradient_checkpointing,
                "kl_weight": args.kl_weight,
            },
            ensure_ascii=False,
        )
    )

    sampler = CategoryBatchSampler(train_examples=train_examples, sampling_strategy=args.sampling_strategy, seed=args.seed)
    total_train_examples = sum(len(v) for v in train_examples.values())
    steps_per_epoch = max(1, math.ceil(total_train_examples / max(args.batch_size, 1)))

    train_logs: List[Dict[str, object]] = []
    global_step = start_step
    last_completed_epoch = start_epoch - 1

    try:
        # 3) 训练主循环：按 epoch -> step 迭代，间隔评估并更新 best
        for epoch in range(start_epoch, args.epochs):
            optimizer.zero_grad()
            for step_in_epoch in range(steps_per_epoch):
                batch_examples = sampler.next_batch(args.batch_size)
                loss, metrics, category_means = compute_batch_loss(
                    model=model,
                    tokenizer=tokenizer,
                    chat_format_spec=chat_format_spec,
                    embedding_layer=embedding_layer,
                    prompt_bank=prompt_bank,
                    examples=batch_examples,
                    category_to_index=category_to_index,
                    prompt_bank_device=prompt_bank_device,
                    model_input_device=model_input_device,
                    max_prompt_tokens=args.max_prompt_tokens,
                    max_target_tokens=args.max_target_tokens,
                    kl_weight=args.kl_weight,
                )
                # 梯度累积：缩放 loss 后反传，累计到指定步数再 optimizer.step()
                (loss / args.grad_accum_steps).backward()

                if (step_in_epoch + 1) % args.grad_accum_steps == 0 or step_in_epoch == steps_per_epoch - 1:
                    if args.clip_grad_norm and args.clip_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(prompt_bank.parameters(), args.clip_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad()
                    global_step += 1

                    log_entry: Dict[str, object] = {
                        "epoch": epoch,
                        "global_step": global_step,
                        **metrics,
                        "per_category_train_loss": category_means,
                    }
                    train_logs.append(log_entry)

                    if args.log_every_steps and global_step % args.log_every_steps == 0:
                        print(
                            json.dumps(
                                {
                                    "phase": "train",
                                    "epoch": epoch,
                                    "step_in_epoch": step_in_epoch + 1,
                                    "steps_per_epoch": steps_per_epoch,
                                    "global_step": global_step,
                                    "loss": metrics["loss"],
                                    "loss_lm": metrics["loss_lm"],
                                    "loss_kl": metrics["loss_kl"],
                                    "per_category_train_loss": category_means,
                                },
                                ensure_ascii=False,
                            ),
                            flush=True,
                        )

                    if args.save_every_steps and global_step % args.save_every_steps == 0:
                        # 可选的中间快照，防止长训练中断后无可用进度
                        save_checkpoint(
                            checkpoints_dir / f"step_{global_step}.pt",
                            prompt_bank,
                            optimizer,
                            global_step,
                            epoch,
                            best_val_loss,
                            metadata,
                        )
                        save_soft_prompt_artifact(
                            artifact_path=artifact_path,
                            prompt_bank=prompt_bank,
                            category_to_index=category_to_index,
                            index_to_category=index_to_category,
                            prompt_length=args.prompt_length,
                            hidden_size=hidden_size,
                        )

            # 每个 epoch 结束后做一次验证，用宏平均验证损失挑选 best
            eval_metrics = evaluate(
                model=model,
                tokenizer=tokenizer,
                chat_format_spec=chat_format_spec,
                embedding_layer=embedding_layer,
                prompt_bank=prompt_bank,
                val_examples=val_examples,
                category_to_index=category_to_index,
                prompt_bank_device=prompt_bank_device,
                model_input_device=model_input_device,
                batch_size=args.batch_size,
                max_prompt_tokens=args.max_prompt_tokens,
                max_target_tokens=args.max_target_tokens,
                kl_weight=args.kl_weight,
            )
            current_val = eval_metrics.get("macro_val_loss")
            if current_val is not None and (best_val_loss is None or current_val < best_val_loss):
                best_val_loss = float(current_val)
                # 仅当验证更优时刷新 best checkpoint
                save_checkpoint(
                    best_checkpoint_path,
                    prompt_bank,
                    optimizer,
                    global_step,
                    epoch,
                    best_val_loss,
                    metadata,
                )
                save_soft_prompt_artifact(
                    artifact_path=artifact_path,
                    prompt_bank=prompt_bank,
                    category_to_index=category_to_index,
                    index_to_category=index_to_category,
                    prompt_length=args.prompt_length,
                    hidden_size=hidden_size,
                )
            print(
                json.dumps(
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "macro_val_loss": current_val,
                        "best_val_loss": best_val_loss,
                    },
                    ensure_ascii=False,
                )
            )
            last_completed_epoch = epoch
    except KeyboardInterrupt:
        print("Training interrupted. Saving current soft prompt artifact before exit.")
        # Keep an interrupt checkpoint for resume first.
        save_checkpoint(
            interrupted_checkpoint_path,
            prompt_bank,
            optimizer,
            global_step,
            last_completed_epoch,
            best_val_loss,
            metadata,
        )

        # 中断时导出推理 artifact：优先回滚到 best checkpoint（若存在）
        restored_best_for_artifact = False
        if best_checkpoint_path.exists():
            try:
                best_ckpt = torch.load(best_checkpoint_path, map_location="cpu")
                best_state = best_ckpt.get("prompt_bank_state")
                if best_state is not None:
                    prompt_bank.load_state_dict(best_state, strict=True)
                    restored_best_for_artifact = True
            except Exception as exc:  # pragma: no cover - best effort restore on interrupt
                print(f"Warning: failed to restore best checkpoint for artifact export: {exc}")

        metadata["interrupted_saved_artifact_from_best"] = restored_best_for_artifact
        metadata["best_checkpoint_path"] = str(best_checkpoint_path)
        save_metadata(metadata_path, metadata)
        save_soft_prompt_artifact(
            artifact_path=artifact_path,
            prompt_bank=prompt_bank,
            category_to_index=category_to_index,
            index_to_category=index_to_category,
            prompt_length=args.prompt_length,
            hidden_size=hidden_size,
        )
        raise

    # 4) 正常结束时写最终 artifact/metadata/metrics
    save_soft_prompt_artifact(
        artifact_path=artifact_path,
        prompt_bank=prompt_bank,
        category_to_index=category_to_index,
        index_to_category=index_to_category,
        prompt_length=args.prompt_length,
        hidden_size=hidden_size,
    )
    save_metadata(metadata_path, metadata)
    # final metrics 里保留完整 train_logs，便于后续画损失曲线或排查震荡
    metrics_payload = {
        "best_val_loss": best_val_loss,
        "train_logs": train_logs,
        "final_val_metrics": evaluate(
            model=model,
            tokenizer=tokenizer,
            chat_format_spec=chat_format_spec,
            embedding_layer=embedding_layer,
            prompt_bank=prompt_bank,
            val_examples=val_examples,
            category_to_index=category_to_index,
            prompt_bank_device=prompt_bank_device,
            model_input_device=model_input_device,
            batch_size=args.batch_size,
            max_prompt_tokens=args.max_prompt_tokens,
            max_target_tokens=args.max_target_tokens,
            kl_weight=args.kl_weight,
        ),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved final artifact to: {run_dir / 'soft_prompts.pt'}")


if __name__ == "__main__":
    main()
