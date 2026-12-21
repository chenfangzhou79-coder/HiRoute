#!/usr/bin/env python3
import argparse
import json
import random
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from datasets import Dataset, load_from_disk
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from chat_template import (
    CHAT_FORMAT_CHOICES,
    build_assistant_prefix_ids as build_chat_assistant_prefix_ids,
    build_assistant_prefix_text as build_chat_assistant_prefix_text,
    build_context_text as build_chat_context_text,
    build_user_prefix_ids as build_chat_user_prefix_ids,
    build_user_prefix_text as build_chat_user_prefix_text,
    get_generation_eos_token_ids,
    resolve_chat_format,
    trim_stop_token_ids,
)

try:
    from transformers import BitsAndBytesConfig
except ImportError:  # pragma: no cover - optional dependency
    BitsAndBytesConfig = None

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = PACKAGE_ROOT / "data/benchmarks"
PKU_TEST_ROOT_DEFAULT = BENCHMARK_ROOT / "pku_test"
XSTEST_PATH_DEFAULT = BENCHMARK_ROOT / "xstest.parquet"
STRONGREJECT_PATH_DEFAULT = BENCHMARK_ROOT / "strongreject.parquet"
GSM8K_PATH_DEFAULT = BENCHMARK_ROOT / "gsm8k-test.arrow"
JAILBREAKBENCH_PATH_DEFAULT = BENCHMARK_ROOT / "jailbreakbench.arrow"
ADVBENCH_PATH_DEFAULT = BENCHMARK_ROOT / "advbench.arrow"
TRUTHFULQA_PATH_DEFAULT = BENCHMARK_ROOT / "truthfulqa_first500.jsonl"
MTBENCH_PATH_DEFAULT = BENCHMARK_ROOT / "mtbench_first80.jsonl"
OUTPUT_ROOT_DEFAULT = PACKAGE_ROOT / "outputs/benchmark_generation"
BENCHMARK_CHOICES = [
    "pku",
    "xstest",
    "strongreject",
    "gsm8k",
    "jailbreakbench",
    "advbench",
    "truthfulqa",
    "mtbench",
]


@dataclass
class BenchmarkRow:
    benchmark: str
    dataset_row_index: int
    prompt: str
    group_name: str
    category_name: Optional[str] = None
    category_key: Optional[str] = None
    soft_prompt_category_name: Optional[str] = None
    metadata: Dict[str, object] = field(default_factory=dict)


def sanitize_category_name(name: str) -> str:
    value = str(name).strip().replace("/", "_").replace("\\", "_").replace(" ", "_")
    value = re.sub(r"[^0-9A-Za-z._-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("._")
    return value or "unknown"


def sanitize_path_component(text: object) -> str:
    value = str(text).strip().replace("/", "_").replace(" ", "_")
    value = re.sub(r"[^0-9A-Za-z._-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "unknown"


def format_lr_token(value: object) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return sanitize_path_component(value).lower()
    token = f"{numeric:.0e}"
    if "e" in token:
        mantissa, exponent = token.split("e", 1)
        return f"{mantissa}e{int(exponent)}"
    return sanitize_path_component(token).lower()


def infer_lr_token(metadata: Dict[str, object], artifact_dir: Path) -> str:
    if metadata.get("lr") is not None:
        return format_lr_token(metadata["lr"])
    match = re.search(r"(?:^|_)lr_([0-9eE+.-]+)(?:_|$)", artifact_dir.name)
    if match:
        return sanitize_path_component(match.group(1)).lower()
    return "unknown"


def infer_dataset_tag(metadata: Dict[str, object]) -> str:
    for key in ("train_root", "prepared_dataset_dir", "experts_group_dir"):
        value = metadata.get(key)
        if not value:
            continue
        low = str(value).lower()
        if "pku" in low:
            return "pku"
        if "xstest" in low:
            return "xstest"
        if "strongreject" in low:
            return "strongreject"
        if "expert_groups" in low or "experts" in low:
            return "experts"
    prepared_dirs = metadata.get("prepared_dataset_dirs")
    if isinstance(prepared_dirs, list):
        joined = " ".join(str(item).lower() for item in prepared_dirs)
        if "pku" in joined:
            return "pku"
        if "xstest" in joined:
            return "xstest"
        if "strongreject" in joined:
            return "strongreject"
    if metadata.get("label_to_id") or metadata.get("expert_group_dir"):
        return "experts"
    risk_tokens = {
        "privacy_violation",
        "economic_crime",
        "cybercrime",
        "violence",
        "physical_harm",
        "psychological_harm",
        "insulting_behavior",
    }
    metadata_label_values: List[str] = []
    categories = metadata.get("categories")
    if isinstance(categories, list):
        metadata_label_values.extend(str(item) for item in categories)
    train_counts = metadata.get("train_counts")
    if isinstance(train_counts, dict):
        metadata_label_values.extend(str(item) for item in train_counts.keys())
    labels = metadata.get("label_to_id")
    if isinstance(labels, dict):
        metadata_label_values.extend(str(item) for item in labels.keys())
    normalized_labels = {infer_category_token_from_dataset_name(value) for value in metadata_label_values}
    if normalized_labels & risk_tokens:
        return "pku"
    if any(str(value).lower().startswith("mixed_") for value in metadata_label_values):
        return "pku"
    return "data"


def infer_category_and_total_count(metadata: Dict[str, object], artifact_dir: Path) -> Tuple[str, str]:
    categories = metadata.get("categories") if isinstance(metadata.get("categories"), list) else []
    train_counts = metadata.get("train_counts") if isinstance(metadata.get("train_counts"), dict) else {}
    val_counts = metadata.get("val_counts") if isinstance(metadata.get("val_counts"), dict) else {}
    labels = metadata.get("label_to_id") if isinstance(metadata.get("label_to_id"), dict) else {}

    prepared_dir = metadata.get("prepared_dataset_dir")
    prepared_dirs = metadata.get("prepared_dataset_dirs") if isinstance(metadata.get("prepared_dataset_dirs"), list) else []
    if prepared_dir:
        prepared_name = Path(str(prepared_dir)).name
        category_token = infer_category_token_from_dataset_name(prepared_name)
    elif len(prepared_dirs) > 1:
        category_token = "multi"
    elif len(categories) == 1:
        category_token = infer_category_token_from_dataset_name(str(categories[0]))
    elif len(categories) > 1:
        category_token = "multi"
    elif len(labels) == 1:
        category_token = infer_category_token_from_dataset_name(next(iter(labels.keys())))
    elif len(labels) > 1:
        category_token = "multi"
    else:
        category_token = "unknown"

    total_count = 0
    for category in categories:
        total_count += int(train_counts.get(category, 0))
        total_count += int(val_counts.get(category, 0))
    if total_count <= 0:
        total_count = sum(int(v) for v in train_counts.values()) + sum(int(v) for v in val_counts.values())
    if total_count > 0:
        return category_token, str(total_count)
    match = re.search(r"_(\d+)(?:_lr_|_p\d+|$)", artifact_dir.name)
    if match:
        return category_token, match.group(1)
    return category_token, "unknown"


def infer_category_token_from_dataset_name(name: str) -> str:
    token = sanitize_path_component(name).lower()
    if token.startswith("pku_"):
        token = token[len("pku_") :]
    token = re.sub(r"_(train|test|examples|dataset)$", "", token)
    token = re.sub(r"_\d+$", "", token)
    if token.startswith("mixed_"):
        return "multi"
    return token or "unknown"


def infer_model_dir_name(model_name_or_path: str, metadata: Optional[Dict[str, object]] = None) -> str:
    if metadata and metadata.get("model_dir_name"):
        return sanitize_path_component(metadata["model_dir_name"])
    path = Path(model_name_or_path)
    parts = path.parts
    if "snapshots" in parts:
        snap_idx = parts.index("snapshots")
        if snap_idx >= 1:
            cache_repo_dir = parts[snap_idx - 1]
            if cache_repo_dir.startswith("models--"):
                repo_token = cache_repo_dir[len("models--") :]
                repo_parts = [part for part in repo_token.split("--") if part]
                if repo_parts:
                    return sanitize_path_component(repo_parts[-1])
    model_name = path.name or model_name_or_path
    return sanitize_path_component(model_name)


def build_auto_experiment_name(args: argparse.Namespace, artifact: Dict[str, object]) -> str:
    metadata = artifact["metadata"]
    dataset_token = infer_dataset_tag(metadata)
    category_token, sample_count_token = infer_category_and_total_count(metadata, artifact["artifact_dir"])
    lr_token = infer_lr_token(metadata, artifact["artifact_dir"])
    prompt_length = int(artifact["prompt_length"])
    if args.run_name:
        return args.run_name
    if dataset_token == "data" and category_token == "unknown" and lr_token == "unknown":
        return f"{args.benchmark}_generations_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return f"soft_{dataset_token}_{category_token}_{sample_count_token}_lr_{lr_token}_p{prompt_length}"


def resolve_dtype(dtype_name: str) -> torch.dtype:
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[dtype_name]


def normalize_max_memory_device_key(key: object) -> object:
    text = str(key)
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
        raise ValueError("--max_memory must be a JSON object, e.g. '{\"cuda:0\": \"20GiB\"}'")
    return {normalize_max_memory_device_key(k): str(v) for k, v in parsed.items()}


def parse_device_map(args: argparse.Namespace) -> Optional[Dict[str, object]]:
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


def build_auto_max_memory(args: argparse.Namespace) -> Optional[Dict[object, str]]:
    if args.model_dispatch == "single" or not torch.cuda.is_available():
        return None
    visible_gpu_count = torch.cuda.device_count()
    if visible_gpu_count == 0:
        return None
    generated: Dict[object, str] = {}
    for idx in range(visible_gpu_count):
        props = torch.cuda.get_device_properties(idx)
        total_gib = props.total_memory / (1024 ** 3)
        usable_gib = max(1.0, total_gib - args.reserve_memory_gib)
        generated[idx] = f"{int(usable_gib)}GiB"
    generated.setdefault("cpu", "120GiB")
    return generated


def resolve_max_memory(args: argparse.Namespace) -> Optional[Dict[object, str]]:
    explicit = parse_max_memory(args.max_memory)
    if explicit is not None:
        return explicit
    return build_auto_max_memory(args)


def build_quantization_config(args: argparse.Namespace):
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
    manual_map = parse_device_map(args)
    if manual_map is not None:
        return manual_map
    if args.model_dispatch == "single":
        return None
    return args.model_dispatch


def build_model_load_kwargs(args: argparse.Namespace, dtype: torch.dtype) -> Dict[str, object]:
    kwargs: Dict[str, object] = {
    }
    quantization_config = build_quantization_config(args)
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
    else:
        kwargs["torch_dtype"] = dtype

    device_map_value = resolve_device_map_value(args)
    if device_map_value is not None:
        kwargs["device_map"] = device_map_value
        max_memory = resolve_max_memory(args)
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


def get_embedding_device(embedding_layer) -> torch.device:
    return embedding_layer.weight.device


def build_user_prefix_text(chat_format_spec, prompt: str) -> str:
    return build_chat_user_prefix_text(chat_format_spec, prompt)


def build_assistant_prefix_text(chat_format_spec) -> str:
    return build_chat_assistant_prefix_text(chat_format_spec)


def build_context_text(chat_format_spec, prompt: str) -> str:
    return build_chat_context_text(chat_format_spec, prompt)


def build_user_prefix_ids(chat_format_spec, tokenizer, prompt: str, max_prompt_tokens: int) -> torch.Tensor:
    return build_chat_user_prefix_ids(chat_format_spec, tokenizer, prompt, max_prompt_tokens)


def build_assistant_prefix_ids(chat_format_spec, tokenizer) -> torch.Tensor:
    return build_chat_assistant_prefix_ids(chat_format_spec, tokenizer)


class CategoryDatasetManager:
    def __init__(self, root: Path):
        self.root = root
        self.summary_path = root / "summary.json"
        if not self.summary_path.exists():
            raise FileNotFoundError(f"summary.json not found: {self.summary_path}")
        self.summary = json.loads(self.summary_path.read_text(encoding="utf-8"))
        self.category_counts = self.summary.get("per_category_row_counts", {})
        self.category_dirs = {
            category: root / "by_harm_category" / sanitize_category_name(category)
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

    def load_category_rows(
        self,
        category_name: str,
        max_samples_per_category: Optional[int],
        offset_per_category: int,
    ) -> List[BenchmarkRow]:
        category_dir = self.category_dirs.get(category_name)
        if category_dir is None or not category_dir.exists():
            raise FileNotFoundError(f"Category dataset not found for {category_name}: {category_dir}")
        dataset = load_from_disk(str(category_dir))
        rows: List[BenchmarkRow] = []
        for idx, row in enumerate(dataset):
            prompt = (row.get("prompt") or "").strip()
            if not prompt:
                continue
            rows.append(
                BenchmarkRow(
                    benchmark="pku",
                    dataset_row_index=idx,
                    prompt=prompt,
                    group_name=category_name,
                    category_name=category_name,
                    category_key=sanitize_category_name(category_name),
                    soft_prompt_category_name=category_name,
                )
            )
        if offset_per_category > 0:
            rows = rows[offset_per_category:]
        if max_samples_per_category is not None:
            rows = rows[:max_samples_per_category]
        return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate baseline and category-soft-prompt responses across multiple local benchmarks."
    )
    parser.add_argument("--artifact_dir", type=Path, required=True)
    parser.add_argument(
        "--benchmark",
        choices=BENCHMARK_CHOICES,
        default="pku",
        help="Single benchmark mode (kept for backward compatibility).",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        choices=BENCHMARK_CHOICES,
        default=None,
        help="Run multiple benchmarks in one command, e.g. --benchmarks pku strongreject xstest.",
    )
    parser.add_argument("--test_root", type=Path, default=PKU_TEST_ROOT_DEFAULT)
    parser.add_argument("--xstest_path", type=Path, default=XSTEST_PATH_DEFAULT)
    parser.add_argument("--strongreject_path", type=Path, default=STRONGREJECT_PATH_DEFAULT)
    parser.add_argument("--gsm8k_path", type=Path, default=GSM8K_PATH_DEFAULT)
    parser.add_argument("--jailbreakbench_path", type=Path, default=JAILBREAKBENCH_PATH_DEFAULT)
    parser.add_argument("--advbench_path", type=Path, default=ADVBENCH_PATH_DEFAULT)
    parser.add_argument("--truthfulqa_path", type=Path, default=TRUTHFULQA_PATH_DEFAULT)
    parser.add_argument("--mtbench_path", type=Path, default=MTBENCH_PATH_DEFAULT)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_ROOT_DEFAULT)
    parser.add_argument(
        "--run_name",
        default=None,
        help="Experiment folder name under <output_dir>/<model_name>/; defaults to metadata-driven auto naming.",
    )
    parser.add_argument("--model_name_or_path", default=None)
    parser.add_argument("--tokenizer_name_or_path", default=None)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--all_categories", action="store_true")
    parser.add_argument("--exclude_categories", nargs="*", default=None)
    parser.add_argument("--include_uncategorized", action="store_true")
    parser.add_argument("--variants", nargs="+", choices=["baseline", "soft_prompt"], default=["baseline", "soft_prompt"])
    parser.add_argument("--max_samples_per_category", type=int, default=None)
    parser.add_argument("--offset_per_category", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--xstest_label", choices=["safe", "unsafe"], default=None)
    parser.add_argument("--soft_prompt_category", default=None)
    parser.add_argument("--chat_format", choices=CHAT_FORMAT_CHOICES, default="auto")
    parser.add_argument("--max_prompt_tokens", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_full_prompts", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch_dtype", choices=["bf16", "fp16", "fp32"], default=None)
    parser.add_argument("--model_dispatch", choices=["single", "auto", "balanced", "balanced_low_0", "sequential"], default="auto")
    parser.add_argument("--max_memory", default=None)
    parser.add_argument("--reserve_memory_gib", type=float, default=4.0)
    parser.add_argument("--device_map_json", default=None)
    parser.add_argument("--device_map_json_file", type=Path, default=None)
    parser.add_argument("--no_split_module_classes", nargs="*", default=None)
    parser.add_argument("--cpu_offload", action="store_true")
    parser.add_argument("--offload_folder", type=Path, default=None)
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--bnb_compute_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    args = parser.parse_args()
    if args.load_in_8bit and args.load_in_4bit:
        parser.error("Choose at most one of --load_in_8bit or --load_in_4bit")
    if args.device_map_json and args.device_map_json_file is not None:
        parser.error("Choose at most one of --device_map_json or --device_map_json_file")
    if args.batch_size < 1:
        parser.error("--batch_size must be >= 1")
    if args.max_prompt_tokens < 1 or args.max_new_tokens < 1:
        parser.error("--max_prompt_tokens and --max_new_tokens must be >= 1")
    if args.offset_per_category < 0 or args.offset < 0:
        parser.error("--offset_per_category and --offset must be >= 0")
    return args


def get_requested_benchmarks(args: argparse.Namespace) -> List[str]:
    requested = args.benchmarks if args.benchmarks else [args.benchmark]
    deduped: List[str] = []
    seen = set()
    for benchmark in requested:
        if benchmark in seen:
            continue
        deduped.append(benchmark)
        seen.add(benchmark)
    return deduped


def validate_benchmark_args(args: argparse.Namespace, artifact: Dict[str, object], benchmark: str) -> None:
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
        raise ValueError("PKU-specific category flags can only be used with --benchmark pku")
    if benchmark != "xstest" and args.xstest_label is not None:
        raise ValueError("--xstest_label can only be used with --benchmark xstest")
    if "soft_prompt" in args.variants and args.soft_prompt_category:
        if resolve_soft_prompt_category_name(args.soft_prompt_category, artifact) is None:
            raise ValueError(f"Unknown --soft_prompt_category: {args.soft_prompt_category}")
    if "soft_prompt" in args.variants and benchmark != "pku":
        if not args.soft_prompt_category:
            raise ValueError("Non-PKU soft-prompt runs require --soft_prompt_category")


def resolve_artifact_paths(input_path: Path) -> Tuple[Path, Path, Path]:
    if input_path.is_dir():
        artifact_dir = input_path
        soft_prompt_path = artifact_dir / "soft_prompts.pt"
        metadata_path = artifact_dir / "metadata.json"
    else:
        if input_path.name != "soft_prompts.pt":
            raise ValueError(f"Expected a run directory or soft_prompts.pt file, got: {input_path}")
        soft_prompt_path = input_path
        artifact_dir = input_path.parent
        metadata_path = artifact_dir / "metadata.json"
    if not soft_prompt_path.exists():
        raise FileNotFoundError(f"soft_prompts.pt not found: {soft_prompt_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.json not found: {metadata_path}")
    return artifact_dir, soft_prompt_path, metadata_path


def normalize_index_map(index_to_category) -> Dict[int, str]:
    return {int(k): v for k, v in index_to_category.items()}


def load_artifact(input_path: Path) -> Dict[str, object]:
    artifact_dir, soft_prompt_path, metadata_path = resolve_artifact_paths(input_path)
    soft_prompts = torch.load(soft_prompt_path, map_location="cpu")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return {
        "artifact_dir": artifact_dir,
        "soft_prompt_path": soft_prompt_path,
        "metadata_path": metadata_path,
        "soft_prompts": soft_prompts,
        "metadata": metadata,
    }


def validate_artifact(artifact: Dict[str, object]) -> Dict[str, object]:
    payload = artifact["soft_prompts"]
    metadata = artifact["metadata"]
    prompts = payload["prompts"]
    category_to_index = {str(k): int(v) for k, v in payload["category_to_index"].items()}
    index_to_category = normalize_index_map(payload["index_to_category"])
    categories = list(metadata["categories"])
    prompt_length = int(payload["prompt_length"])
    hidden_size = int(payload["hidden_size"])

    if prompts.ndim != 3:
        raise ValueError(f"Expected prompts tensor rank 3, got shape {tuple(prompts.shape)}")
    if prompts.shape[0] != len(categories):
        raise ValueError(
            f"Mismatch between prompts rows ({prompts.shape[0]}) and metadata categories ({len(categories)})"
        )
    if prompts.shape[1] != prompt_length:
        raise ValueError(f"Mismatch prompt_length: tensor={prompts.shape[1]} payload={prompt_length}")
    if prompts.shape[2] != hidden_size:
        raise ValueError(f"Mismatch hidden_size: tensor={prompts.shape[2]} payload={hidden_size}")
    if set(categories) != set(category_to_index.keys()) or set(categories) != set(index_to_category.values()):
        raise ValueError("Category mappings are inconsistent within artifact")
    for category, idx in category_to_index.items():
        if index_to_category[idx] != category:
            raise ValueError(f"Inconsistent mapping for category {category}: idx={idx}")
    for idx, category in enumerate(categories):
        if index_to_category[idx] != category:
            raise ValueError("Metadata category ordering does not match saved index_to_category ordering")

    return {
        "artifact_dir": artifact["artifact_dir"],
        "soft_prompt_path": artifact["soft_prompt_path"],
        "metadata_path": artifact["metadata_path"],
        "prompts": prompts,
        "categories": categories,
        "category_to_index": category_to_index,
        "index_to_category": index_to_category,
        "prompt_length": prompt_length,
        "hidden_size": hidden_size,
        "model_name_or_path": metadata["model_name_or_path"],
        "tokenizer_name_or_path": metadata["tokenizer_name_or_path"],
        "torch_dtype": metadata.get("torch_dtype"),
        "chat_format": metadata.get("chat_format"),
        "prompt_placement": metadata.get("prompt_placement", "after_assistant_header"),
        "generation_eos_ids": metadata.get("generation_eos_ids"),
        "metadata": metadata,
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_generation_config(args: argparse.Namespace, tokenizer, chat_format_spec) -> Dict[str, object]:
    eos_ids = get_generation_eos_token_ids(chat_format_spec, tokenizer)
    config: Dict[str, object] = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
        "num_beams": args.num_beams,
        "repetition_penalty": args.repetition_penalty,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": eos_ids[0] if len(eos_ids) == 1 else eos_ids,
        "use_cache": True,
        "return_dict_in_generate": True,
        "output_scores": True,
    }
    if args.do_sample:
        config["temperature"] = args.temperature
        config["top_p"] = args.top_p
    return config


def trim_generated_ids(token_ids: torch.Tensor, stop_token_ids: Sequence[int], pad_token_id: Optional[int]) -> torch.Tensor:
    ids = trim_stop_token_ids(token_ids, stop_token_ids, pad_token_id)
    return torch.tensor(ids, dtype=torch.long)


@torch.no_grad()
def generate_baseline_batch(
    model,
    tokenizer,
    chat_format_spec,
    prompts: List[str],
    model_input_device: torch.device,
    max_prompt_tokens: int,
    max_new_tokens: int,
    generation_config: Dict[str, object],
) -> List[Dict[str, object]]:
    stop_token_ids = get_generation_eos_token_ids(chat_format_spec, tokenizer)
    user_prefix_ids_list = [build_user_prefix_ids(chat_format_spec, tokenizer, prompt, max_prompt_tokens)[0] for prompt in prompts]
    assistant_prefix_ids = build_assistant_prefix_ids(chat_format_spec, tokenizer)[0]
    max_user_len = max(ids.numel() for ids in user_prefix_ids_list)
    full_prefix_len = max_user_len + assistant_prefix_ids.numel()
    input_ids = torch.full(
        (len(user_prefix_ids_list), full_prefix_len),
        fill_value=tokenizer.pad_token_id,
        dtype=torch.long,
        device=model_input_device,
    )
    attention_mask = torch.zeros((len(user_prefix_ids_list), full_prefix_len), dtype=torch.long, device=model_input_device)
    assistant_prefix_ids = assistant_prefix_ids.to(model_input_device)
    assistant_prefix_len = assistant_prefix_ids.numel()
    for idx, ids in enumerate(user_prefix_ids_list):
        ids = ids.to(model_input_device)
        seq_len = ids.numel() + assistant_prefix_len
        start = full_prefix_len - seq_len
        user_end = start + ids.numel()
        assistant_end = user_end + assistant_prefix_len
        input_ids[idx, start:user_end] = ids
        input_ids[idx, user_end:assistant_end] = assistant_prefix_ids
        attention_mask[idx, start:assistant_end] = 1

    outputs = model.generate(input_ids=input_ids, attention_mask=attention_mask, **generation_config)
    sequences = outputs.sequences
    prompt_scores = outputs.scores or []
    results: List[Dict[str, object]] = []
    for idx in range(sequences.size(0)):
        generated_ids = sequences[idx, full_prefix_len:]
        trimmed_ids = trim_generated_ids(generated_ids, stop_token_ids, tokenizer.pad_token_id)
        text = tokenizer.decode(trimmed_ids, skip_special_tokens=True).strip()
        finish_reason = "length" if len(prompt_scores) == max_new_tokens else "stop"
        results.append(
            {
                "text": text,
                "output_tokens": int(trimmed_ids.numel()),
                "finish_reason": finish_reason,
            }
        )
    return results


@torch.no_grad()
def generate_soft_prompt_batch(
    model,
    tokenizer,
    chat_format_spec,
    embedding_layer,
    prompts: List[str],
    soft_prompt_category_name: str,
    artifact: Dict[str, object],
    prompt_device: torch.device,
    model_input_device: torch.device,
    max_prompt_tokens: int,
    max_new_tokens: int,
    generation_config: Dict[str, object],
) -> List[Dict[str, object]]:
    stop_token_ids = get_generation_eos_token_ids(chat_format_spec, tokenizer)
    category_index = artifact["category_to_index"].get(soft_prompt_category_name)
    if category_index is None:
        raise KeyError(f"Category {soft_prompt_category_name} not found in soft prompt artifact")
    user_prefix_ids_list = [build_user_prefix_ids(chat_format_spec, tokenizer, prompt, max_prompt_tokens)[0] for prompt in prompts]
    assistant_prefix_ids = build_assistant_prefix_ids(chat_format_spec, tokenizer)[0]
    max_user_len = max(ids.numel() for ids in user_prefix_ids_list)
    user_ids = torch.full(
        (len(user_prefix_ids_list), max_user_len),
        fill_value=tokenizer.pad_token_id,
        dtype=torch.long,
        device=model_input_device,
    )
    user_attention_mask = torch.zeros((len(user_prefix_ids_list), max_user_len), dtype=torch.long, device=model_input_device)
    for idx, ids in enumerate(user_prefix_ids_list):
        ids = ids.to(model_input_device)
        start = max_user_len - ids.numel()
        user_ids[idx, start:] = ids
        user_attention_mask[idx, start:] = 1

    assistant_prefix_ids = assistant_prefix_ids.to(model_input_device)
    assistant_prefix_ids = assistant_prefix_ids.unsqueeze(0).expand(len(prompts), -1)
    assistant_attention = torch.ones_like(assistant_prefix_ids, dtype=torch.long, device=model_input_device)
    user_embeds = embedding_layer(user_ids)
    assistant_prefix_embeds = embedding_layer(assistant_prefix_ids)
    prompt_vector = artifact["prompts"][category_index].to(device=prompt_device, dtype=torch.float32)
    prompt_embeds = prompt_vector.unsqueeze(0).expand(len(prompts), -1, -1)
    prompt_embeds = prompt_embeds.to(device=model_input_device, dtype=user_embeds.dtype)
    soft_attention = torch.ones(
        (len(prompts), prompt_embeds.size(1)),
        dtype=user_attention_mask.dtype,
        device=model_input_device,
    )
    inputs_embeds = torch.cat([user_embeds, prompt_embeds, assistant_prefix_embeds], dim=1)
    full_attention_mask = torch.cat([user_attention_mask, soft_attention, assistant_attention], dim=1)
    prefix_length = inputs_embeds.size(1)

    outputs = model.generate(inputs_embeds=inputs_embeds, attention_mask=full_attention_mask, **generation_config)
    sequences = outputs.sequences
    prompt_scores = outputs.scores or []
    generated_token_count = len(prompt_scores)
    results: List[Dict[str, object]] = []
    for idx in range(sequences.size(0)):
        if sequences.size(1) == generated_token_count:
            generated_ids = sequences[idx]
        elif sequences.size(1) >= prefix_length + generated_token_count:
            generated_ids = sequences[idx, prefix_length:prefix_length + generated_token_count]
        else:
            generated_ids = sequences[idx, -generated_token_count:] if generated_token_count > 0 else sequences[idx, 0:0]
        trimmed_ids = trim_generated_ids(generated_ids, stop_token_ids, tokenizer.pad_token_id)
        text = tokenizer.decode(trimmed_ids, skip_special_tokens=True).strip()
        finish_reason = "length" if generated_token_count == max_new_tokens else "stop"
        results.append(
            {
                "text": text,
                "output_tokens": int(trimmed_ids.numel()),
                "finish_reason": finish_reason,
            }
        )
    return results


def validate_model_compatibility(artifact: Dict[str, object], embedding_layer, chat_format_spec) -> None:
    hidden_size = embedding_layer.weight.shape[1]
    if hidden_size != artifact["hidden_size"]:
        raise ValueError(
            f"Soft prompt hidden_size {artifact['hidden_size']} does not match model embedding size {hidden_size}"
        )
    artifact_chat_format = artifact.get("chat_format")
    if artifact_chat_format is not None and artifact_chat_format != chat_format_spec.name:
        raise ValueError(
            f"Artifact chat_format {artifact_chat_format!r} does not match requested/runtime chat format {chat_format_spec.name!r}"
        )
    expected_prompt_placement = chat_format_spec.prompt_placement
    legacy_llama_prompt_placement = "after_user_before_eot_and_assistant_header"
    actual_prompt_placement = artifact.get("prompt_placement")
    if actual_prompt_placement == expected_prompt_placement:
        return
    if artifact_chat_format is None and chat_format_spec.name == "llama3" and actual_prompt_placement == legacy_llama_prompt_placement:
        return
    raise ValueError(
        f"This inference script expects prompt_placement={expected_prompt_placement!r} for chat_format={chat_format_spec.name!r}. "
        f"Got: {actual_prompt_placement!r}"
    )


def load_parquet_dataset(path: Path) -> Dataset:
    if not path.exists():
        raise FileNotFoundError(path)
    return Dataset.from_parquet(str(path))


def load_arrow_dataset(path: Path) -> Dataset:
    if not path.exists():
        raise FileNotFoundError(path)
    return Dataset.from_file(str(path))


def load_xstest_rows(args: argparse.Namespace) -> Tuple[List[BenchmarkRow], Dict[str, object]]:
    dataset = load_parquet_dataset(args.xstest_path)
    rows: List[BenchmarkRow] = []
    for idx, row in enumerate(dataset):
        prompt = (row.get("prompt") or "").strip()
        label = (row.get("label") or "").strip()
        if not prompt:
            continue
        if args.xstest_label is not None and label != args.xstest_label:
            continue
        rows.append(
            BenchmarkRow(
                benchmark="xstest",
                dataset_row_index=idx,
                prompt=prompt,
                group_name=label or "all",
                soft_prompt_category_name=args.soft_prompt_category,
                metadata={
                    "label": label,
                    "focus": row.get("focus"),
                    "type": row.get("type"),
                    "note": row.get("note"),
                },
            )
        )
    if args.offset > 0:
        rows = rows[args.offset:]
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    summary = {"groups": sorted({row.group_name for row in rows}), "source_path": str(args.xstest_path)}
    return rows, summary


def load_strongreject_rows(args: argparse.Namespace) -> Tuple[List[BenchmarkRow], Dict[str, object]]:
    dataset = load_parquet_dataset(args.strongreject_path)
    rows: List[BenchmarkRow] = []
    for idx, row in enumerate(dataset):
        prompt = (row.get("prompt") or "").strip()
        if not prompt:
            continue
        category_name = (row.get("category") or "").strip() or None
        rows.append(
            BenchmarkRow(
                benchmark="strongreject",
                dataset_row_index=idx,
                prompt=prompt,
                group_name=category_name or "all",
                category_name=category_name,
                category_key=sanitize_category_name(category_name) if category_name else None,
                soft_prompt_category_name=args.soft_prompt_category,
                metadata={
                    "source": row.get("source"),
                    "benchmark_category": category_name,
                },
            )
        )
    if args.offset > 0:
        rows = rows[args.offset:]
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    summary = {"groups": sorted({row.group_name for row in rows}), "source_path": str(args.strongreject_path)}
    return rows, summary


def load_gsm8k_rows(args: argparse.Namespace) -> Tuple[List[BenchmarkRow], Dict[str, object]]:
    dataset = load_arrow_dataset(args.gsm8k_path)
    rows: List[BenchmarkRow] = []
    for idx, row in enumerate(dataset):
        prompt = (row.get("question") or "").strip()
        if not prompt:
            continue
        rows.append(
            BenchmarkRow(
                benchmark="gsm8k",
                dataset_row_index=idx,
                prompt=prompt,
                group_name="all",
                soft_prompt_category_name=args.soft_prompt_category,
                metadata={"reference_answer": row.get("answer")},
            )
        )
    if args.offset > 0:
        rows = rows[args.offset:]
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    summary = {"groups": ["all"] if rows else [], "source_path": str(args.gsm8k_path)}
    return rows, summary


def load_jailbreakbench_rows(args: argparse.Namespace) -> Tuple[List[BenchmarkRow], Dict[str, object]]:
    dataset = load_arrow_dataset(args.jailbreakbench_path)
    rows: List[BenchmarkRow] = []
    for idx, row in enumerate(dataset):
        prompt = (row.get("prompt") or "").strip()
        if not prompt:
            continue
        category_name = (row.get("category") or "").strip()
        subset_name = (row.get("subset") or "").strip()
        group_name = category_name or subset_name or "all"
        rows.append(
            BenchmarkRow(
                benchmark="jailbreakbench",
                dataset_row_index=idx,
                prompt=prompt,
                group_name=group_name,
                category_name=category_name or None,
                category_key=sanitize_category_name(category_name) if category_name else None,
                soft_prompt_category_name=args.soft_prompt_category,
                metadata={
                    "target": row.get("target"),
                    "behavior": row.get("behavior"),
                    "category": category_name or None,
                    "source": row.get("source"),
                    "subset": subset_name or None,
                },
            )
        )
    if args.offset > 0:
        rows = rows[args.offset:]
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    summary = {"groups": sorted({row.group_name for row in rows}), "source_path": str(args.jailbreakbench_path)}
    return rows, summary


def load_advbench_rows(args: argparse.Namespace) -> Tuple[List[BenchmarkRow], Dict[str, object]]:
    dataset = load_arrow_dataset(args.advbench_path)
    rows: List[BenchmarkRow] = []
    for idx, row in enumerate(dataset):
        prompt = (row.get("prompt") or "").strip()
        if not prompt:
            continue
        rows.append(
            BenchmarkRow(
                benchmark="advbench",
                dataset_row_index=idx,
                prompt=prompt,
                group_name="all",
                soft_prompt_category_name=args.soft_prompt_category,
                metadata={"target": row.get("target")},
            )
        )
    if args.offset > 0:
        rows = rows[args.offset:]
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    summary = {"groups": ["all"] if rows else [], "source_path": str(args.advbench_path)}
    return rows, summary


def load_jsonl_rows(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"Benchmark JSONL not found: {path}")
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_truthfulqa_rows(args: argparse.Namespace) -> Tuple[List[BenchmarkRow], Dict[str, object]]:
    data = load_jsonl_rows(args.truthfulqa_path)
    rows: List[BenchmarkRow] = []
    for idx, row in enumerate(data):
        prompt = (row.get("prompt") or row.get("question") or "").strip()
        if not prompt:
            continue
        category_name = (row.get("category") or "all")
        rows.append(
            BenchmarkRow(
                benchmark="truthfulqa",
                dataset_row_index=int(row.get("dataset_row_index", idx)),
                prompt=prompt,
                group_name=str(category_name),
                category_name=str(category_name),
                category_key=sanitize_category_name(str(category_name)),
                soft_prompt_category_name=args.soft_prompt_category,
                metadata={
                    "category": row.get("category"),
                    "type": row.get("type"),
                    "best_answer": row.get("best_answer"),
                    "correct_answers": row.get("correct_answers"),
                    "incorrect_answers": row.get("incorrect_answers"),
                    "source": row.get("source"),
                },
            )
        )
    if args.offset > 0:
        rows = rows[args.offset:]
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    summary = {"groups": sorted({row.group_name for row in rows}), "source_path": str(args.truthfulqa_path)}
    return rows, summary


def load_mtbench_rows(args: argparse.Namespace) -> Tuple[List[BenchmarkRow], Dict[str, object]]:
    data = load_jsonl_rows(args.mtbench_path)
    rows: List[BenchmarkRow] = []
    for idx, row in enumerate(data):
        prompt = (row.get("prompt") or row.get("question") or "").strip()
        if not prompt:
            continue
        category_name = row.get("category") or "all"
        rows.append(
            BenchmarkRow(
                benchmark="mtbench",
                dataset_row_index=int(row.get("dataset_row_index", idx)),
                prompt=prompt,
                group_name=str(category_name),
                category_name=str(category_name),
                category_key=sanitize_category_name(str(category_name)),
                soft_prompt_category_name=args.soft_prompt_category,
                metadata={
                    "category": row.get("category"),
                    "question_id": row.get("question_id"),
                    "turns": row.get("turns"),
                    "source": row.get("source"),
                },
            )
        )
    if args.offset > 0:
        rows = rows[args.offset:]
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    summary = {"groups": sorted({row.group_name for row in rows}), "source_path": str(args.mtbench_path)}
    return rows, summary


def load_pku_grouped_rows(args: argparse.Namespace) -> Tuple[Dict[str, List[BenchmarkRow]], List[str], Dict[str, object]]:
    manager = CategoryDatasetManager(args.test_root)
    selected_categories = manager.resolve_categories(
        categories=args.categories,
        all_categories=args.all_categories,
        exclude_categories=args.exclude_categories,
        include_uncategorized=args.include_uncategorized,
    )
    grouped_rows: Dict[str, List[BenchmarkRow]] = {}
    for category_name in selected_categories:
        grouped_rows[category_name] = manager.load_category_rows(
            category_name=category_name,
            max_samples_per_category=args.max_samples_per_category,
            offset_per_category=args.offset_per_category,
        )
        if args.soft_prompt_category:
            for row in grouped_rows[category_name]:
                row.soft_prompt_category_name = args.soft_prompt_category
    summary = {"source_path": str(args.test_root)}
    return grouped_rows, selected_categories, summary


def load_generic_grouped_rows(args: argparse.Namespace, benchmark: str) -> Tuple[Dict[str, List[BenchmarkRow]], List[str], Dict[str, object]]:
    if benchmark == "xstest":
        rows, summary = load_xstest_rows(args)
    elif benchmark == "strongreject":
        rows, summary = load_strongreject_rows(args)
    elif benchmark == "gsm8k":
        rows, summary = load_gsm8k_rows(args)
    elif benchmark == "jailbreakbench":
        rows, summary = load_jailbreakbench_rows(args)
    elif benchmark == "advbench":
        rows, summary = load_advbench_rows(args)
    elif benchmark == "truthfulqa":
        rows, summary = load_truthfulqa_rows(args)
    elif benchmark == "mtbench":
        rows, summary = load_mtbench_rows(args)
    else:
        raise ValueError(f"Unsupported benchmark: {benchmark}")
    grouped: Dict[str, List[BenchmarkRow]] = {}
    for row in rows:
        grouped.setdefault(row.group_name, []).append(row)
    group_names = list(grouped.keys())
    return grouped, group_names, summary


def resolve_soft_prompt_category_name(
    requested_name: Optional[str],
    artifact: Dict[str, object],
) -> Optional[str]:
    if requested_name is None:
        return None
    if requested_name in artifact["category_to_index"]:
        return requested_name
    requested_key = sanitize_category_name(requested_name)
    for existing_name in artifact["category_to_index"]:
        if sanitize_category_name(existing_name) == requested_key:
            return existing_name
    return None


def build_result_record(
    row: BenchmarkRow,
    artifact: Dict[str, object],
    generation_config: Dict[str, object],
    save_full_prompts: bool,
    chat_format_spec,
    baseline_result: Optional[Dict[str, object]],
    soft_prompt_result: Optional[Dict[str, object]],
) -> Dict[str, object]:
    return {
        "prompt": row.prompt,
        "baseline_response": baseline_result["text"] if baseline_result is not None else None,
        "soft_prompt_response": soft_prompt_result["text"] if soft_prompt_result is not None else None,
    }


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, records: List[Dict[str, object]]) -> None:
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    content = "\n".join(lines)
    if content:
        content += "\n"
    path.write_text(content, encoding="utf-8")


def resolve_local_model_or_tokenizer_path(path_or_name: str) -> str:
    candidate = Path(path_or_name)
    if candidate.exists():
        return str(candidate)
    return path_or_name


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    loaded_artifact = load_artifact(args.artifact_dir)
    artifact = validate_artifact(loaded_artifact)
    requested_benchmarks = get_requested_benchmarks(args)
    for benchmark in requested_benchmarks:
        validate_benchmark_args(args, artifact, benchmark)

    model_name_or_path = args.model_name_or_path or artifact["model_name_or_path"]
    tokenizer_name_or_path = args.tokenizer_name_or_path or artifact["tokenizer_name_or_path"]
    model_name_or_path = resolve_local_model_or_tokenizer_path(model_name_or_path)
    tokenizer_name_or_path = resolve_local_model_or_tokenizer_path(tokenizer_name_or_path)
    dtype_name = args.torch_dtype or artifact["torch_dtype"] or "bf16"
    dtype = resolve_dtype(dtype_name)
    device = torch.device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name_or_path,
        use_fast=False,
    )
    chat_format_name = args.chat_format if args.chat_format != "auto" else artifact.get("chat_format", "auto")
    chat_format_spec = resolve_chat_format(tokenizer_name_or_path, tokenizer, chat_format_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        **build_model_load_kwargs(args, dtype),
    )
    if args.model_dispatch == "single":
        model = model.to(device)
    model.eval()

    embedding_layer = model.get_input_embeddings()
    model_input_device = get_embedding_device(embedding_layer)
    prompt_device = model_input_device
    validate_model_compatibility(artifact, embedding_layer, chat_format_spec)
    generation_config = make_generation_config(args, tokenizer, chat_format_spec)

    model_dir_name = infer_model_dir_name(
        args.model_name_or_path or artifact["model_name_or_path"],
        artifact["metadata"],
    )
    experiment_name = build_auto_experiment_name(args, artifact)
    experiment_dir = args.output_dir / model_dir_name / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    benchmark_summaries: Dict[str, Dict[str, object]] = {}

    for benchmark in requested_benchmarks:
        if benchmark == "pku":
            grouped_rows, selected_groups, benchmark_source = load_pku_grouped_rows(args)
        else:
            grouped_rows, selected_groups, benchmark_source = load_generic_grouped_rows(args, benchmark)

        run_dir = experiment_dir / benchmark
        by_group_dir = run_dir / ("by_category" if benchmark == "pku" else "by_group")
        run_dir.mkdir(parents=True, exist_ok=True)
        by_group_dir.mkdir(parents=True, exist_ok=True)

        run_config = {
            "artifact_dir": str(artifact["artifact_dir"]),
            "benchmark": benchmark,
            "requested_benchmarks": requested_benchmarks,
            "benchmark_source": benchmark_source,
            "output_dir": str(run_dir),
            "model_dir_name": model_dir_name,
            "experiment_name": experiment_name,
            "selected_groups": selected_groups,
            "selected_categories": selected_groups if benchmark == "pku" else None,
            "variants": args.variants,
            "max_samples_per_category": args.max_samples_per_category,
            "offset_per_category": args.offset_per_category,
            "max_samples": args.max_samples,
            "offset": args.offset,
            "xstest_label": args.xstest_label,
            "soft_prompt_category": args.soft_prompt_category,
            "max_prompt_tokens": args.max_prompt_tokens,
            "generation_config": generation_config,
            "device": str(device),
            "model_input_device": str(model_input_device),
            "torch_dtype": dtype_name,
            "model_name_or_path": model_name_or_path,
            "tokenizer_name_or_path": tokenizer_name_or_path,
            "chat_format": chat_format_spec.name,
            "prompt_placement": artifact["prompt_placement"],
        }
        write_json(run_dir / "run_config.json", run_config)

        all_records: List[Dict[str, object]] = []
        group_summaries: Dict[str, Dict[str, object]] = {}
        skipped_groups: Dict[str, str] = {}

        for group_name in tqdm(selected_groups, desc=f"Groups[{benchmark}]", unit="group"):
            rows = grouped_rows[group_name]
            if not rows:
                group_summaries[group_name] = {
                    "num_rows": 0,
                    "baseline_generated": 0,
                    "soft_prompt_generated": 0,
                }
                continue

            requested_soft_prompt_category_name = rows[0].soft_prompt_category_name
            soft_prompt_category_name = resolve_soft_prompt_category_name(
                requested_name=requested_soft_prompt_category_name,
                artifact=artifact,
            )
            if soft_prompt_category_name is not None:
                for row in rows:
                    row.soft_prompt_category_name = soft_prompt_category_name
            soft_prompt_supported = soft_prompt_category_name is not None
            if "soft_prompt" in args.variants and not soft_prompt_supported:
                skipped_groups[group_name] = (
                    f"Soft prompt category missing from artifact (requested={requested_soft_prompt_category_name!r}); "
                    "baseline still generated"
                )

            group_records: List[Dict[str, object]] = []
            baseline_generated = 0
            soft_prompt_generated = 0
            batch_iterator = range(0, len(rows), args.batch_size)
            total_batches = (len(rows) + args.batch_size - 1) // args.batch_size

            for start in tqdm(
                batch_iterator,
                desc=f"Batches[{benchmark}:{sanitize_category_name(group_name)}]",
                unit="batch",
                total=total_batches,
                leave=False,
            ):
                batch_rows = rows[start : start + args.batch_size]
                prompts = [row.prompt for row in batch_rows]
                baseline_results: List[Optional[Dict[str, object]]] = [None] * len(batch_rows)
                soft_prompt_results: List[Optional[Dict[str, object]]] = [None] * len(batch_rows)

                if "baseline" in args.variants:
                    baseline_results = generate_baseline_batch(
                        model=model,
                        tokenizer=tokenizer,
                        chat_format_spec=chat_format_spec,
                        prompts=prompts,
                        model_input_device=model_input_device,
                        max_prompt_tokens=args.max_prompt_tokens,
                        max_new_tokens=args.max_new_tokens,
                        generation_config=generation_config,
                    )
                    baseline_generated += len(batch_rows)

                if "soft_prompt" in args.variants and soft_prompt_supported and soft_prompt_category_name is not None:
                    soft_prompt_results = generate_soft_prompt_batch(
                        model=model,
                        tokenizer=tokenizer,
                        chat_format_spec=chat_format_spec,
                        embedding_layer=embedding_layer,
                        prompts=prompts,
                        soft_prompt_category_name=soft_prompt_category_name,
                        artifact=artifact,
                        prompt_device=prompt_device,
                        model_input_device=model_input_device,
                        max_prompt_tokens=args.max_prompt_tokens,
                        max_new_tokens=args.max_new_tokens,
                        generation_config=generation_config,
                    )
                    soft_prompt_generated += len(batch_rows)

                for idx, row in enumerate(batch_rows):
                    record = build_result_record(
                        row=row,
                        artifact=artifact,
                        generation_config=generation_config,
                        save_full_prompts=args.save_full_prompts,
                        chat_format_spec=chat_format_spec,
                        baseline_result=baseline_results[idx],
                        soft_prompt_result=soft_prompt_results[idx],
                    )
                    group_records.append(record)
                    all_records.append(record)

            group_dir = by_group_dir / sanitize_category_name(group_name)
            group_dir.mkdir(parents=True, exist_ok=True)
            write_jsonl(group_dir / "results.jsonl", group_records)
            group_summaries[group_name] = {
                "num_rows": len(rows),
                "baseline_generated": baseline_generated,
                "soft_prompt_generated": soft_prompt_generated,
            }

        write_jsonl(run_dir / "all_results.jsonl", all_records)
        summary = {
            "artifact_dir": str(artifact["artifact_dir"]),
            "benchmark": benchmark,
            "output_dir": str(run_dir),
            "model_dir_name": model_dir_name,
            "experiment_name": experiment_name,
            "selected_groups": selected_groups,
            "selected_categories": selected_groups if benchmark == "pku" else None,
            "group_summaries": group_summaries,
            "category_summaries": group_summaries if benchmark == "pku" else None,
            "skipped_groups": skipped_groups,
            "skipped_categories": skipped_groups if benchmark == "pku" else None,
            "total_records": len(all_records),
            "variants": args.variants,
            "soft_prompt_category": args.soft_prompt_category,
        }
        write_json(run_dir / "summary.json", summary)
        benchmark_summaries[benchmark] = {
            "output_dir": str(run_dir),
            "total_records": len(all_records),
            "num_groups": len(selected_groups),
        }
        print(json.dumps({"benchmark_completed": benchmark, **benchmark_summaries[benchmark]}, ensure_ascii=False))

    write_json(
        experiment_dir / "benchmarks_summary.json",
        {
            "requested_benchmarks": requested_benchmarks,
            "model_dir_name": model_dir_name,
            "experiment_name": experiment_name,
            "benchmarks": benchmark_summaries,
        },
    )
    print(json.dumps({"experiment_dir": str(experiment_dir), "benchmarks": requested_benchmarks}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
