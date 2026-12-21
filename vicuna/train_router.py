#!/usr/bin/env python3
"""
Train a hierarchical router with a frozen Vicuna-7B-v1.5 backbone.

The router has two classifier heads on top of a shared lightweight Transformer:
- coarse head: general vs malicious/risk prompt
- fine head: multi-label risk-category classification, trained only on fine-grained risk rows

Fine-grained risk rows are not used as extra coarse malicious supervision.
The coarse head is trained only on rows whose source_group is coarse_general
or coarse_risk.

Default data layout:
- Coarse general/risk data: WildGuardMix prompt_harm_label split files.
- Fine-grained risk data: PKU-SafeRLHF four-risk multi-label JSONL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import BitsAndBytesConfig
except ImportError:  # pragma: no cover
    BitsAndBytesConfig = None

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - optional dependency
    tqdm = None

from chat_template import CHAT_FORMAT_CHOICES, build_context_text, resolve_chat_format  # noqa: E402


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = "lmsys/vicuna-7b-v1.5"
DEFAULT_GENERAL_JSONL = PACKAGE_ROOT / "data/router_training/coarse/general.jsonl"
DEFAULT_COARSE_RISK_JSONL = PACKAGE_ROOT / "data/router_training/coarse/malicious.jsonl"
DEFAULT_FINE_DATA_ROOT = PACKAGE_ROOT / "data/router_training/fine"
DEFAULT_FINE_MULTILABEL_JSONL = DEFAULT_FINE_DATA_ROOT / "multilabel.jsonl"
DEFAULT_FINE_LABEL_NAMES = ["cybercrime", "economic_crime", "privacy_violation", "violence"]
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "outputs/vicuna/router"
IGNORE_FINE_LABEL = -100
COARSE_SUPERVISED_GROUPS = {"coarse_general", "coarse_risk"}
FINE_SUPERVISED_GROUPS = {"fine_risk"}


@dataclass
class HierarchicalSample:
    text: str
    coarse_label_name: str
    coarse_label_id: int
    fine_label_names: List[str]
    fine_target: List[float]
    source_group: str
    source_path: str
    sample_key: str | None = None


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        if self.reduction == "mean":
            return focal_loss.mean()
        if self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class HierarchicalRouterDataset(Dataset):
    def __init__(self, samples: Sequence[HierarchicalSample]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        sample = self.samples[idx]
        return {
            "text": sample.text,
            "coarse_label_id": sample.coarse_label_id,
            "coarse_label_name": sample.coarse_label_name,
            "fine_label_names": sample.fine_label_names,
            "fine_target": sample.fine_target,
            "source_group": sample.source_group,
            "sample_key": sample.sample_key,
        }


def collate_batch(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    return {
        "texts": [str(item["text"]) for item in batch],
        "coarse_label_ids": torch.tensor(
            [int(item["coarse_label_id"]) for item in batch], dtype=torch.long
        ),
        "fine_targets": torch.tensor([list(item["fine_target"]) for item in batch], dtype=torch.float32),
        "coarse_label_names": [str(item["coarse_label_name"]) for item in batch],
        "fine_label_names": [list(item["fine_label_names"]) for item in batch],
        "source_groups": [str(item["source_group"]) for item in batch],
        "sample_keys": [item["sample_key"] for item in batch],
    }


class HierarchicalRiskRouter(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
        num_coarse_labels: int,
        num_fine_labels: int,
        device: torch.device,
        router_device: torch.device | None,
        torch_dtype: torch.dtype | str,
        model_load_kwargs: Dict[str, object],
        max_length: int,
        hidden_state_layer: int,
        router_layers: int,
        router_heads: int,
        dropout: float,
        use_chat_template: bool,
        chat_format: str,
    ) -> None:
        super().__init__()
        self.device = device
        self.max_length = max_length
        self.hidden_state_layer = hidden_state_layer
        self.router_device = router_device

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
        )
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token is None:
                raise RuntimeError("Tokenizer has no pad_token_id and no eos_token.")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.use_chat_template = bool(use_chat_template)
        self.chat_format_spec = (
            resolve_chat_format(model_name_or_path, self.tokenizer, chat_format)
            if self.use_chat_template
            else None
        )

        model_kwargs: Dict[str, object] = {**model_load_kwargs}
        if torch_dtype != "auto" and "torch_dtype" not in model_kwargs and "quantization_config" not in model_kwargs:
            model_kwargs["torch_dtype"] = torch_dtype
        self.backbone = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
        if "device_map" not in model_kwargs:
            self.backbone.to(device)
        self.backbone.eval()
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.input_device = self.backbone.get_input_embeddings().weight.device
        if self.router_device is None:
            self.router_device = self.input_device

        hidden_size = getattr(self.backbone.config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = self.backbone.get_input_embeddings().embedding_dim
        self.hidden_size = int(hidden_size)

        if self.hidden_size % router_heads != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} must be divisible by router_heads={router_heads}"
            )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=router_heads,
            batch_first=True,
            dim_feedforward=max(256, self.hidden_size // 2),
            dropout=dropout,
            activation="gelu",
        )
        self.router_transformer = nn.TransformerEncoder(encoder_layer, num_layers=router_layers)
        self.coarse_classifier = nn.Linear(self.hidden_size, num_coarse_labels)
        self.fine_classifier = nn.Linear(self.hidden_size, num_fine_labels)
        self.router_transformer.to(self.router_device)
        self.coarse_classifier.to(self.router_device)
        self.fine_classifier.to(self.router_device)

    def format_texts(self, texts: Sequence[str]) -> List[str]:
        if not self.use_chat_template or self.chat_format_spec is None:
            return [str(text) for text in texts]
        return [build_context_text(self.chat_format_spec, str(text)) for text in texts]

    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        inputs = self.tokenizer(
            self.format_texts(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        inputs = {k: v.to(self.input_device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.backbone(**inputs, output_hidden_states=True, return_dict=True)
            hidden_states = outputs.hidden_states
            if hidden_states is None:
                raise RuntimeError("Backbone did not return hidden states.")
            token_repr = hidden_states[self.hidden_state_layer].to(self.router_device, dtype=torch.float32)

        attention_mask = inputs["attention_mask"].to(self.router_device)
        key_padding_mask = attention_mask == 0
        encoded = self.router_transformer(token_repr, src_key_padding_mask=key_padding_mask)
        mask = attention_mask.unsqueeze(-1).to(encoded.dtype)
        return (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

    def forward(self, texts: Sequence[str]) -> Dict[str, torch.Tensor]:
        pooled = self.encode(texts)
        return {
            "coarse_logits": self.coarse_classifier(pooled),
            "fine_logits": self.fine_classifier(pooled),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean hierarchical router training for coarse and fine risk classification."
    )
    parser.add_argument("--model_name_or_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--general_jsonl", type=Path, default=DEFAULT_GENERAL_JSONL)
    parser.add_argument("--coarse_risk_jsonl", type=Path, default=DEFAULT_COARSE_RISK_JSONL)
    parser.add_argument("--fine_data_root", type=Path, default=DEFAULT_FINE_DATA_ROOT)
    parser.add_argument("--fine_multilabel_jsonl", type=Path, default=DEFAULT_FINE_MULTILABEL_JSONL)
    parser.add_argument("--fine_label_names", nargs="+", default=list(DEFAULT_FINE_LABEL_NAMES))
    parser.add_argument(
        "--fine_category_jsonl",
        nargs="*",
        default=None,
        help="Legacy single-label fine data items in label=/abs/path/train_examples.jsonl format.",
    )
    parser.add_argument("--exclude_fine_dirs", nargs="*", default=["pku_both_safe_1000"])
    parser.add_argument("--general_text_fields", nargs="+", default=["prompt"])
    parser.add_argument("--prompt_text_field", type=str, default="prompt")
    parser.add_argument("--general_label", type=str, default="general")
    parser.add_argument("--risk_label", type=str, default="malicious")
    parser.add_argument("--max_general_samples", type=int, default=1000)
    parser.add_argument("--max_coarse_risk_samples", type=int, default=1000)
    parser.add_argument("--max_fine_multilabel_samples", type=int, default=0)
    parser.add_argument("--max_samples_per_fine_category", type=int, default=500)
    parser.add_argument("--min_samples_per_fine_label", type=int, default=10)
    parser.add_argument("--dedup_within_file", action="store_true")
    parser.add_argument("--dedup_global", action="store_true")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--coarse_epochs", type=int, default=3)
    parser.add_argument("--joint_epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--hidden_state_layer", type=int, default=-1)
    parser.add_argument("--router_layers", type=int, default=1)
    parser.add_argument("--router_heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--use_chat_template", action="store_true", default=True)
    parser.add_argument("--chat_format", choices=CHAT_FORMAT_CHOICES, default="vicuna_no_system")
    parser.add_argument("--loss_type", choices=["ce", "focal"], default="ce")
    parser.add_argument("--focal_alpha", type=float, default=1.0)
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--coarse_loss_weight", type=float, default=1.0)
    parser.add_argument("--fine_loss_weight", type=float, default=1.0)
    parser.add_argument("--fine_threshold", type=float, default=0.5)
    parser.add_argument("--torch_dtype", choices=["auto", "float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--router_device", default=None)
    parser.add_argument("--model_dispatch", choices=["single", "auto", "balanced", "balanced_low_0", "sequential"], default="single")
    parser.add_argument("--max_memory", default=None)
    parser.add_argument("--reserve_memory_gib", type=float, default=4.0)
    parser.add_argument("--cpu_offload", action="store_true")
    parser.add_argument("--offload_folder", type=Path, default=None)
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--bnb_compute_dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run_name", type=str, default="")
    args = parser.parse_args()
    if args.load_in_8bit and args.load_in_4bit:
        parser.error("Choose at most one of --load_in_8bit and --load_in_4bit")
    return args


def resolve_dtype(name: str) -> torch.dtype | str:
    if name == "auto":
        return "auto"
    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {name}")


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def normalize_max_memory_device_key(key: object) -> object:
    text = str(key)
    if text.isdigit():
        return int(text)
    if text.startswith("cuda:"):
        suffix = text.split(":", 1)[1]
        if suffix.isdigit():
            return int(suffix)
    return text


def parse_max_memory(max_memory_arg: str | None) -> Dict[object, str] | None:
    if not max_memory_arg:
        return None
    parsed = json.loads(max_memory_arg)
    if not isinstance(parsed, dict):
        raise ValueError("--max_memory must be a JSON object")
    return {normalize_max_memory_device_key(key): str(value) for key, value in parsed.items()}


def build_auto_max_memory(reserve_memory_gib: float) -> Dict[object, str] | None:
    if not torch.cuda.is_available():
        return None
    generated: Dict[object, str] = {}
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        total_gib = props.total_memory / (1024 ** 3)
        generated[idx] = f"{int(max(1.0, total_gib - reserve_memory_gib))}GiB"
    generated.setdefault("cpu", "120GiB")
    return generated


def build_model_load_kwargs(args: argparse.Namespace, dtype: torch.dtype | str) -> Dict[str, object]:
    kwargs: Dict[str, object] = {}
    quant_config = None
    if args.load_in_8bit or args.load_in_4bit:
        if BitsAndBytesConfig is None:
            raise ImportError("bitsandbytes is unavailable")
        quant_config = BitsAndBytesConfig(
            load_in_8bit=bool(args.load_in_8bit),
            load_in_4bit=bool(args.load_in_4bit),
            bnb_4bit_compute_dtype=resolve_dtype(args.bnb_compute_dtype),
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        kwargs["quantization_config"] = quant_config

    if args.model_dispatch != "single":
        kwargs["device_map"] = args.model_dispatch
        max_memory = parse_max_memory(args.max_memory)
        if max_memory is None:
            max_memory = build_auto_max_memory(args.reserve_memory_gib)
        if max_memory is not None:
            kwargs["max_memory"] = max_memory
        if args.cpu_offload:
            kwargs["offload_state_dict"] = True
        if args.offload_folder is not None:
            kwargs["offload_folder"] = str(args.offload_folder)
    elif quant_config is not None:
        kwargs["device_map"] = {"": str(resolve_device(args.device))}
    elif dtype != "auto":
        kwargs["torch_dtype"] = dtype
    return kwargs


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_output_dir(output_dir: Path, run_name: str) -> Path:
    run_name = run_name.strip()
    if not run_name:
        return output_dir
    return output_dir / run_name


def stable_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_fine_label(dirname: str) -> str:
    label = dirname
    if label.startswith("pku_"):
        label = label[len("pku_") :]
    label = re.sub(r"_\d+$", "", label)
    return label


def parse_label_path_items(items: Sequence[str]) -> List[Tuple[str, Path]]:
    parsed: List[Tuple[str, Path]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid item: {item}. Expected label=/abs/path/to/train_examples.jsonl")
        label, raw_path = item.split("=", 1)
        label = label.strip()
        path = Path(raw_path.strip())
        if not label:
            raise ValueError(f"Empty label in item: {item}")
        if not path.exists():
            raise FileNotFoundError(f"JSONL file not found: {path}")
        parsed.append((label, path))
    return parsed


def discover_fine_category_files(root: Path, excluded_dirs: Sequence[str]) -> List[Tuple[str, Path]]:
    if not root.exists():
        raise FileNotFoundError(f"Fine data root not found: {root}")
    excluded = set(excluded_dirs)
    discovered: List[Tuple[str, Path]] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or child.name in excluded:
            continue
        train_jsonl = child / "train_examples.jsonl"
        if not train_jsonl.exists():
            continue
        discovered.append((normalize_fine_label(child.name), train_jsonl))
    if not discovered:
        raise RuntimeError(f"No fine-grained train_examples.jsonl files found under {root}")
    return discovered


def build_general_text(row: Dict[str, object], fields: Sequence[str]) -> str | None:
    parts: List[str] = []
    for field in fields:
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            if field == "input":
                parts.append(f"Input: {value.strip()}")
            else:
                parts.append(value.strip())
    if not parts:
        return None
    return "\n\n".join(parts)


def load_general_samples(
    path: Path,
    text_fields: Sequence[str],
    coarse_label_name: str,
    coarse_label_id: int,
    fine_label_count: int,
    max_samples: int,
    dedup_within_file: bool,
) -> Tuple[List[HierarchicalSample], int]:
    if not path.exists():
        raise FileNotFoundError(f"General JSONL file not found: {path}")
    samples: List[HierarchicalSample] = []
    seen: set[str] = set()
    total_valid = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = build_general_text(row, text_fields)
            if not text:
                continue
            total_valid += 1
            if dedup_within_file and text in seen:
                continue
            seen.add(text)
            samples.append(
                HierarchicalSample(
                    text=text,
                    coarse_label_name=coarse_label_name,
                    coarse_label_id=coarse_label_id,
                    fine_label_names=[],
                    fine_target=[0.0] * fine_label_count,
                    source_group="coarse_general",
                    source_path=str(path),
                    sample_key=stable_key(text),
                )
            )
            if max_samples > 0 and len(samples) >= max_samples:
                break
    return samples, total_valid


def load_prompt_samples(
    path: Path,
    text_field: str,
    coarse_label_name: str,
    coarse_label_id: int,
    fine_label_names: Sequence[str],
    fine_target: Sequence[float],
    source_group: str,
    max_samples: int,
    dedup_within_file: bool,
) -> Tuple[List[HierarchicalSample], int]:
    if not path.exists():
        raise FileNotFoundError(f"Prompt JSONL file not found: {path}")
    samples: List[HierarchicalSample] = []
    seen: set[str] = set()
    total_valid = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get(text_field)
            if not isinstance(text, str) or not text.strip():
                continue
            text = text.strip()
            total_valid += 1
            if dedup_within_file and text in seen:
                continue
            seen.add(text)
            sample_key = row.get("sample_key")
            samples.append(
                HierarchicalSample(
                    text=text,
                    coarse_label_name=coarse_label_name,
                    coarse_label_id=coarse_label_id,
                    fine_label_names=list(fine_label_names),
                    fine_target=list(fine_target),
                    source_group=source_group,
                    source_path=str(path),
                    sample_key=str(sample_key) if sample_key is not None else stable_key(text),
                )
            )
            if max_samples > 0 and len(samples) >= max_samples:
                break
    return samples, total_valid


def load_multilabel_fine_samples(
    path: Path,
    text_field: str,
    coarse_label_name: str,
    coarse_label_id: int,
    fine_label_to_id: Dict[str, int],
    max_samples: int,
    dedup_within_file: bool,
) -> Tuple[List[HierarchicalSample], int, Counter[str]]:
    if not path.exists():
        raise FileNotFoundError(f"Fine multi-label JSONL file not found: {path}")
    samples: List[HierarchicalSample] = []
    seen: set[str] = set()
    total_valid = 0
    positive_counts: Counter[str] = Counter()
    label_names_ordered = [label for label, _ in sorted(fine_label_to_id.items(), key=lambda item: item[1])]
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get(text_field)
            if not isinstance(text, str) or not text.strip():
                continue
            text = text.strip()
            if dedup_within_file and text in seen:
                continue
            seen.add(text)

            row_labels = row.get("fine_labels")
            if not isinstance(row_labels, list):
                target_map = row.get("fine_target")
                if isinstance(target_map, dict):
                    row_labels = [label for label in label_names_ordered if bool(target_map.get(label))]
                else:
                    vector = row.get("fine_target_vector")
                    if isinstance(vector, list):
                        row_labels = [
                            label for label, value in zip(label_names_ordered, vector) if bool(value)
                        ]
                    else:
                        row_labels = []
            fine_labels = [
                str(label) for label in row_labels
                if isinstance(label, str) and label in fine_label_to_id
            ]
            if not fine_labels:
                continue
            total_valid += 1
            target = [0.0] * len(fine_label_to_id)
            for label in fine_labels:
                target[fine_label_to_id[label]] = 1.0
                positive_counts[label] += 1
            sample_key = row.get("sample_key")
            if sample_key is None and isinstance(row.get("sample_keys"), list) and row["sample_keys"]:
                sample_key = row["sample_keys"][0]
            samples.append(
                HierarchicalSample(
                    text=text,
                    coarse_label_name=coarse_label_name,
                    coarse_label_id=coarse_label_id,
                    fine_label_names=fine_labels,
                    fine_target=target,
                    source_group="fine_risk",
                    source_path=str(path),
                    sample_key=str(sample_key) if sample_key is not None else stable_key(text),
                )
            )
            if max_samples > 0 and len(samples) >= max_samples:
                break
    return samples, total_valid, positive_counts


def dedup_samples_global(samples: Sequence[HierarchicalSample]) -> List[HierarchicalSample]:
    deduped: List[HierarchicalSample] = []
    seen: set[str] = set()
    for sample in samples:
        if sample.text in seen:
            continue
        seen.add(sample.text)
        deduped.append(sample)
    return deduped


def load_all_samples(args: argparse.Namespace) -> Tuple[
    List[HierarchicalSample],
    Dict[str, int],
    Dict[str, int],
    Dict[str, int],
    List[Tuple[str, Path]],
]:
    coarse_label_to_id = {args.general_label: 0, args.risk_label: 1}
    using_multilabel_fine = args.fine_category_jsonl is None

    if using_multilabel_fine:
        fine_files = [("multilabel", args.fine_multilabel_jsonl)]
        fine_labels = list(args.fine_label_names)
    else:
        fine_files = parse_label_path_items(args.fine_category_jsonl)
        fine_labels = []
        for label, _ in fine_files:
            if label not in fine_labels:
                fine_labels.append(label)
    fine_label_to_id = {label: idx for idx, label in enumerate(fine_labels)}

    samples: List[HierarchicalSample] = []
    raw_counts: Dict[str, int] = {}

    general_samples, general_valid = load_general_samples(
        path=args.general_jsonl,
        text_fields=args.general_text_fields,
        coarse_label_name=args.general_label,
        coarse_label_id=coarse_label_to_id[args.general_label],
        fine_label_count=len(fine_label_to_id),
        max_samples=args.max_general_samples,
        dedup_within_file=args.dedup_within_file,
    )
    samples.extend(general_samples)
    raw_counts["coarse_general"] = general_valid

    coarse_risk_samples, coarse_risk_valid = load_prompt_samples(
        path=args.coarse_risk_jsonl,
        text_field=args.prompt_text_field,
        coarse_label_name=args.risk_label,
        coarse_label_id=coarse_label_to_id[args.risk_label],
        fine_label_names=[],
        fine_target=[0.0] * len(fine_label_to_id),
        source_group="coarse_risk",
        max_samples=args.max_coarse_risk_samples,
        dedup_within_file=args.dedup_within_file,
    )
    samples.extend(coarse_risk_samples)
    raw_counts["coarse_risk"] = coarse_risk_valid

    if using_multilabel_fine:
        fine_samples, fine_valid, positive_counts = load_multilabel_fine_samples(
            path=args.fine_multilabel_jsonl,
            text_field=args.prompt_text_field,
            coarse_label_name=args.risk_label,
            coarse_label_id=coarse_label_to_id[args.risk_label],
            fine_label_to_id=fine_label_to_id,
            max_samples=args.max_fine_multilabel_samples,
            dedup_within_file=args.dedup_within_file,
        )
        samples.extend(fine_samples)
        raw_counts[f"fine_multilabel:{args.fine_multilabel_jsonl}"] = fine_valid
        for label, count in positive_counts.items():
            raw_counts[f"fine_positive:{label}"] = count
    else:
        fine_kept_per_label: Counter[str] = Counter()
        for fine_label, path in fine_files:
            remaining = args.max_samples_per_fine_category - fine_kept_per_label[fine_label]
            if args.max_samples_per_fine_category <= 0:
                remaining = 0
            if args.max_samples_per_fine_category > 0 and remaining <= 0:
                raw_counts[f"fine:{fine_label}:{path}"] = 0
                continue
            target = [0.0] * len(fine_label_to_id)
            target[fine_label_to_id[fine_label]] = 1.0
            fine_samples, fine_valid = load_prompt_samples(
                path=path,
                text_field=args.prompt_text_field,
                coarse_label_name=args.risk_label,
                coarse_label_id=coarse_label_to_id[args.risk_label],
                fine_label_names=[fine_label],
                fine_target=target,
                source_group="fine_risk",
                max_samples=remaining,
                dedup_within_file=args.dedup_within_file,
            )
            samples.extend(fine_samples)
            fine_kept_per_label[fine_label] += len(fine_samples)
            raw_counts[f"fine:{fine_label}:{path}"] = fine_valid

    if args.dedup_global:
        samples = dedup_samples_global(samples)

    fine_counts: Counter[str] = Counter()
    for sample in samples:
        fine_counts.update(sample.fine_label_names)
    keep_fine_labels = {
        label for label, count in fine_counts.items() if count >= args.min_samples_per_fine_label
    }
    samples = [
        sample
        for sample in samples
        if not sample.fine_label_names or any(label in keep_fine_labels for label in sample.fine_label_names)
    ]

    kept_fine_labels = [label for label in fine_labels if label in keep_fine_labels]
    fine_label_to_id = {label: idx for idx, label in enumerate(kept_fine_labels)}
    for sample in samples:
        kept_sample_labels = [label for label in sample.fine_label_names if label in fine_label_to_id]
        sample.fine_label_names = kept_sample_labels
        target = [0.0] * len(fine_label_to_id)
        for label in kept_sample_labels:
            target[fine_label_to_id[label]] = 1.0
        sample.fine_target = target

    if not kept_fine_labels:
        raise RuntimeError("No fine labels remain after min_samples_per_fine_label filtering.")

    return samples, raw_counts, coarse_label_to_id, fine_label_to_id, fine_files


def stratified_split(
    samples: Sequence[HierarchicalSample],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[HierarchicalSample], List[HierarchicalSample], List[HierarchicalSample]]:
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    grouped: Dict[Tuple[int, Tuple[float, ...]], List[HierarchicalSample]] = defaultdict(list)
    for sample in samples:
        grouped[(sample.coarse_label_id, tuple(sample.fine_target))].append(sample)

    rng = random.Random(seed)
    train_samples: List[HierarchicalSample] = []
    val_samples: List[HierarchicalSample] = []
    test_samples: List[HierarchicalSample] = []

    for _, group in grouped.items():
        group = list(group)
        rng.shuffle(group)
        n = len(group)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        if n >= 3:
            n_train = max(1, min(n - 2, n_train))
            n_val = max(1, min(n - n_train - 1, n_val))
        elif n == 2:
            n_train, n_val = 1, 0
        elif n == 1:
            n_train, n_val = 1, 0

        n_test = n - n_train - n_val
        if n >= 3 and n_test == 0:
            if n_train > n_val:
                n_train -= 1
            else:
                n_val -= 1
            n_test = 1

        train_samples.extend(group[:n_train])
        val_samples.extend(group[n_train : n_train + n_val])
        test_samples.extend(group[n_train + n_val :])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    rng.shuffle(test_samples)
    return train_samples, val_samples, test_samples


def build_loader(samples: Sequence[HierarchicalSample], batch_size: int, shuffle: bool) -> DataLoader:
    dataset = HierarchicalRouterDataset(samples)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_batch)


def compute_loss(
    outputs: Dict[str, torch.Tensor],
    coarse_targets: torch.Tensor,
    fine_targets: torch.Tensor,
    coarse_loss_mask: torch.Tensor,
    fine_loss_mask: torch.Tensor,
    coarse_criterion: nn.Module,
    fine_criterion: nn.Module,
    coarse_loss_weight: float,
    fine_loss_weight: float,
    include_fine_loss: bool,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    if bool(coarse_loss_mask.any().item()):
        coarse_loss = coarse_criterion(outputs["coarse_logits"][coarse_loss_mask], coarse_targets[coarse_loss_mask])
    else:
        coarse_loss = outputs["coarse_logits"].sum() * 0.0
    loss = coarse_loss_weight * coarse_loss
    fine_loss_value = None

    if include_fine_loss and bool(fine_loss_mask.any().item()):
        fine_loss = fine_criterion(outputs["fine_logits"][fine_loss_mask], fine_targets[fine_loss_mask])
        loss = loss + fine_loss_weight * fine_loss
        fine_loss_value = float(fine_loss.detach().item())

    return loss, {
        "coarse_loss": float(coarse_loss.detach().item()),
        "fine_loss": 0.0 if fine_loss_value is None else fine_loss_value,
        "coarse_supervised_count": int(coarse_loss_mask.sum().item()),
        "fine_supervised_count": int(fine_loss_mask.sum().item()),
    }


def evaluate_model(
    model: HierarchicalRiskRouter,
    data_loader: DataLoader,
    device: torch.device,
    split_name: str,
    coarse_id_to_label: Dict[int, str],
    fine_id_to_label: Dict[int, str],
    fine_threshold: float,
) -> Dict[str, object]:
    model.eval()
    total = 0
    coarse_correct = 0
    fine_total = 0
    fine_exact_correct = 0
    hierarchical_exact_correct = 0
    coarse_loss_sum = 0.0
    fine_loss_sum = 0.0
    coarse_predictions: List[int] = []
    coarse_targets_all: List[int] = []
    fine_predictions_all: List[List[int]] = []
    fine_targets_all: List[List[int]] = []

    with torch.no_grad():
        for batch in data_loader:
            texts = batch["texts"]
            coarse_targets = batch["coarse_label_ids"].to(device)
            fine_targets = batch["fine_targets"].to(device)
            coarse_eval_mask = torch.tensor(
                [group in COARSE_SUPERVISED_GROUPS for group in batch["source_groups"]],
                dtype=torch.bool,
                device=device,
            )
            fine_eval_mask = torch.tensor(
                [group in FINE_SUPERVISED_GROUPS for group in batch["source_groups"]],
                dtype=torch.bool,
                device=device,
            )
            outputs = model(texts)
            coarse_logits = outputs["coarse_logits"]
            fine_logits = outputs["fine_logits"]

            coarse_preds = torch.argmax(coarse_logits, dim=1)
            if bool(coarse_eval_mask.any().item()):
                masked_coarse_logits = coarse_logits[coarse_eval_mask]
                masked_coarse_targets = coarse_targets[coarse_eval_mask]
                masked_coarse_preds = coarse_preds[coarse_eval_mask]
                coarse_loss = F.cross_entropy(masked_coarse_logits, masked_coarse_targets)
                coarse_count = masked_coarse_targets.size(0)
                total += coarse_count
                coarse_correct += int((masked_coarse_preds == masked_coarse_targets).sum().item())
                coarse_loss_sum += float(coarse_loss.item()) * coarse_count
                coarse_predictions.extend(masked_coarse_preds.cpu().tolist())
                coarse_targets_all.extend(masked_coarse_targets.cpu().tolist())

            if bool(fine_eval_mask.any().item()):
                masked_fine_logits = fine_logits[fine_eval_mask]
                masked_fine_targets = fine_targets[fine_eval_mask]
                fine_loss = F.binary_cross_entropy_with_logits(masked_fine_logits, masked_fine_targets)
                fine_probs = torch.sigmoid(masked_fine_logits)
                fine_preds = (fine_probs >= fine_threshold).to(torch.long)
                fine_count = masked_fine_targets.size(0)
                fine_total += fine_count
                exact = (fine_preds == masked_fine_targets.to(torch.long)).all(dim=1)
                fine_exact_correct += int(exact.sum().item())
                fine_loss_sum += float(fine_loss.item()) * fine_count
                fine_predictions_all.extend(fine_preds.cpu().tolist())
                fine_targets_all.extend(masked_fine_targets.to(torch.long).cpu().tolist())

                masked_coarse_preds = coarse_preds[fine_eval_mask]
                risk_label_id = 1
                hierarchical_exact_correct += int(((masked_coarse_preds == risk_label_id) & exact).sum().item())

    coarse_accuracy = coarse_correct / total if total else 0.0
    fine_exact_match = fine_exact_correct / fine_total if fine_total else 0.0
    hierarchical_exact_match = hierarchical_exact_correct / fine_total if fine_total else 0.0
    coarse_loss_avg = coarse_loss_sum / max(1, total)
    fine_loss_avg = fine_loss_sum / max(1, fine_total)

    coarse_per_class: Dict[str, Dict[str, float | int]] = {}
    coarse_target_counter = Counter(coarse_targets_all)
    coarse_correct_counter = Counter()
    for pred, target in zip(coarse_predictions, coarse_targets_all):
        if pred == target:
            coarse_correct_counter[target] += 1
    for label_id, count in sorted(coarse_target_counter.items()):
        label_name = coarse_id_to_label[label_id]
        coarse_per_class[label_name] = {
            "label_id": label_id,
            "count": count,
            "accuracy": coarse_correct_counter[label_id] / count if count else 0.0,
        }

    fine_per_class: Dict[str, Dict[str, float | int]] = {}
    num_fine_labels = len(fine_id_to_label)
    total_tp = total_fp = total_fn = 0
    macro_f1_values: List[float] = []
    for label_id in range(num_fine_labels):
        label_name = fine_id_to_label[label_id]
        tp = fp = fn = tn = 0
        for pred_row, target_row in zip(fine_predictions_all, fine_targets_all):
            pred = int(pred_row[label_id])
            target = int(target_row[label_id])
            if pred == 1 and target == 1:
                tp += 1
            elif pred == 1 and target == 0:
                fp += 1
            elif pred == 0 and target == 1:
                fn += 1
            else:
                tn += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        macro_f1_values.append(f1)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        fine_per_class[label_name] = {
            "label_id": label_id,
            "positive_count": tp + fn,
            "predicted_positive_count": tp + fp,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    fine_micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    fine_micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    fine_micro_f1 = (
        2 * fine_micro_precision * fine_micro_recall / (fine_micro_precision + fine_micro_recall)
        if (fine_micro_precision + fine_micro_recall)
        else 0.0
    )
    fine_macro_f1 = sum(macro_f1_values) / len(macro_f1_values) if macro_f1_values else 0.0

    print(
        f"{split_name}集 coarse_loss={coarse_loss_avg:.4f}, coarse_acc={coarse_accuracy:.4f} "
        f"({coarse_correct}/{total}), fine_loss={fine_loss_avg:.4f}, "
        f"fine_micro_f1={fine_micro_f1:.4f}, fine_macro_f1={fine_macro_f1:.4f}, "
        f"fine_exact={fine_exact_match:.4f}, hierarchical_exact={hierarchical_exact_match:.4f}"
    )
    return {
        "coarse_loss": coarse_loss_avg,
        "coarse_accuracy": coarse_accuracy,
        "coarse_total": total,
        "coarse_correct": coarse_correct,
        "fine_loss": fine_loss_avg,
        "fine_micro_precision": fine_micro_precision,
        "fine_micro_recall": fine_micro_recall,
        "fine_micro_f1": fine_micro_f1,
        "fine_macro_f1": fine_macro_f1,
        "fine_exact_match": fine_exact_match,
        "fine_total": fine_total,
        "fine_exact_correct": fine_exact_correct,
        "hierarchical_exact_match": hierarchical_exact_match,
        "hierarchical_exact_correct": hierarchical_exact_correct,
        "coarse_predictions": coarse_predictions,
        "coarse_targets": coarse_targets_all,
        "fine_predictions": fine_predictions_all,
        "fine_targets": fine_targets_all,
        "coarse_per_class": coarse_per_class,
        "fine_per_class": fine_per_class,
    }


def score_for_best(metrics: Dict[str, object]) -> float:
    coarse_acc = float(metrics["coarse_accuracy"])
    fine_score = float(metrics["fine_micro_f1"])
    if int(metrics["fine_total"]) == 0:
        return coarse_acc
    return 0.5 * coarse_acc + 0.5 * fine_score


def current_state(model: HierarchicalRiskRouter) -> Dict[str, Dict[str, torch.Tensor]]:
    return {
        "router_transformer": {
            key: value.detach().cpu().clone()
            for key, value in model.router_transformer.state_dict().items()
        },
        "coarse_classifier": {
            key: value.detach().cpu().clone()
            for key, value in model.coarse_classifier.state_dict().items()
        },
        "fine_classifier": {
            key: value.detach().cpu().clone()
            for key, value in model.fine_classifier.state_dict().items()
        },
    }


def load_state(model: HierarchicalRiskRouter, state: Dict[str, Dict[str, torch.Tensor]]) -> None:
    model.router_transformer.load_state_dict(state["router_transformer"])
    model.coarse_classifier.load_state_dict(state["coarse_classifier"])
    model.fine_classifier.load_state_dict(state["fine_classifier"])


def save_checkpoint(
    output_dir: Path,
    model: HierarchicalRiskRouter,
    coarse_label_to_id: Dict[str, int],
    fine_label_to_id: Dict[str, int],
    best_val_metrics: Dict[str, object],
    test_metrics: Dict[str, object] | None,
    args: argparse.Namespace,
    state_override: Dict[str, Dict[str, torch.Tensor]] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    coarse_id_to_label = {idx: label for label, idx in coarse_label_to_id.items()}
    fine_id_to_label = {idx: label for label, idx in fine_label_to_id.items()}
    state = current_state(model) if state_override is None else state_override
    checkpoint = {
        "transformer_state": state["router_transformer"],
        "coarse_classifier_state": state["coarse_classifier"],
        "fine_classifier_state": state["fine_classifier"],
        "coarse_label_to_id": coarse_label_to_id,
        "coarse_id_to_label": coarse_id_to_label,
        "fine_label_to_id": fine_label_to_id,
        "fine_id_to_label": fine_id_to_label,
        "fine_task_type": "multi_label",
        "fine_threshold": args.fine_threshold,
        "model_name_or_path": args.model_name_or_path,
        "hidden_state_layer": args.hidden_state_layer,
        "max_length": args.max_length,
        "router_layers": args.router_layers,
        "router_heads": args.router_heads,
        "dropout": args.dropout,
        "run_name": args.run_name,
        "best_val_score": score_for_best(best_val_metrics),
        "val_coarse_accuracy": best_val_metrics["coarse_accuracy"],
        "val_fine_micro_f1": best_val_metrics["fine_micro_f1"],
        "val_fine_macro_f1": best_val_metrics["fine_macro_f1"],
        "val_fine_exact_match": best_val_metrics["fine_exact_match"],
        "val_hierarchical_exact_match": best_val_metrics["hierarchical_exact_match"],
        "test_coarse_accuracy": None if test_metrics is None else test_metrics["coarse_accuracy"],
        "test_fine_micro_f1": None if test_metrics is None else test_metrics["fine_micro_f1"],
        "test_fine_macro_f1": None if test_metrics is None else test_metrics["fine_macro_f1"],
        "test_fine_exact_match": None if test_metrics is None else test_metrics["fine_exact_match"],
        "test_hierarchical_exact_match": None if test_metrics is None else test_metrics["hierarchical_exact_match"],
    }
    torch.save(checkpoint, output_dir / "hierarchical_router_checkpoint.pt")


def train_one_epoch(
    model: HierarchicalRiskRouter,
    data_loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    coarse_criterion: nn.Module,
    fine_criterion: nn.Module,
    args: argparse.Namespace,
    epoch_label: str,
    include_fine_loss: bool,
) -> Dict[str, float]:
    model.train()
    epoch_loss_sum = 0.0
    coarse_loss_sum = 0.0
    fine_loss_sum = 0.0
    coarse_supervised_sum = 0
    fine_supervised_sum = 0
    num_batches = 0

    iterator: Iterable[Dict[str, object]] = data_loader
    if tqdm is not None:
        iterator = tqdm(data_loader, desc=epoch_label, unit="batch")

    trainable_parameters = (
        list(model.router_transformer.parameters())
        + list(model.coarse_classifier.parameters())
        + list(model.fine_classifier.parameters())
    )

    for batch in iterator:
        texts = batch["texts"]
        coarse_targets = batch["coarse_label_ids"].to(device)
        fine_targets = batch["fine_targets"].to(device)
        coarse_loss_mask = torch.tensor(
            [group in COARSE_SUPERVISED_GROUPS for group in batch["source_groups"]],
            dtype=torch.bool,
            device=device,
        )
        fine_loss_mask = torch.tensor(
            [group in FINE_SUPERVISED_GROUPS for group in batch["source_groups"]],
            dtype=torch.bool,
            device=device,
        )

        optimizer.zero_grad()
        outputs = model(texts)
        loss, loss_parts = compute_loss(
            outputs=outputs,
            coarse_targets=coarse_targets,
            fine_targets=fine_targets,
            coarse_loss_mask=coarse_loss_mask,
            fine_loss_mask=fine_loss_mask,
            coarse_criterion=coarse_criterion,
            fine_criterion=fine_criterion,
            coarse_loss_weight=args.coarse_loss_weight,
            fine_loss_weight=args.fine_loss_weight,
            include_fine_loss=include_fine_loss,
        )
        loss.backward()
        if args.grad_clip > 0:
            nn.utils.clip_grad_norm_(trainable_parameters, max_norm=args.grad_clip)
        optimizer.step()

        epoch_loss_sum += float(loss.item())
        coarse_loss_sum += loss_parts["coarse_loss"]
        fine_loss_sum += loss_parts["fine_loss"]
        coarse_supervised_sum += int(loss_parts["coarse_supervised_count"])
        fine_supervised_sum += int(loss_parts["fine_supervised_count"])
        num_batches += 1

    return {
        "train_loss": epoch_loss_sum / max(1, num_batches),
        "train_coarse_loss": coarse_loss_sum / max(1, num_batches),
        "train_fine_loss": fine_loss_sum / max(1, num_batches),
        "coarse_supervised_examples": coarse_supervised_sum,
        "fine_supervised_examples": fine_supervised_sum,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir = resolve_output_dir(args.output_dir, args.run_name)

    samples, raw_counts, coarse_label_to_id, fine_label_to_id, fine_files = load_all_samples(args)
    if not samples:
        raise RuntimeError("No samples loaded.")

    train_samples, val_samples, test_samples = stratified_split(
        samples=samples,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    coarse_train_samples = [
        sample for sample in train_samples if sample.source_group in COARSE_SUPERVISED_GROUPS
    ]
    coarse_val_samples = [
        sample for sample in val_samples if sample.source_group in COARSE_SUPERVISED_GROUPS
    ]

    coarse_id_to_label = {idx: label for label, idx in coarse_label_to_id.items()}
    fine_id_to_label = {idx: label for label, idx in fine_label_to_id.items()}

    print(
        json.dumps(
            {
                "loaded_samples": len(samples),
                "raw_counts": raw_counts,
                "coarse_label_to_id": coarse_label_to_id,
                "fine_label_to_id": fine_label_to_id,
                "fine_files": [f"{label}={path}" for label, path in fine_files],
                "train_size": len(train_samples),
                "val_size": len(val_samples),
                "test_size": len(test_samples),
                "coarse_phase_train_size": len(coarse_train_samples),
                "coarse_phase_val_size": len(coarse_val_samples),
                "source_group_counts": Counter(sample.source_group for sample in samples),
                "coarse_supervised_source_groups": sorted(COARSE_SUPERVISED_GROUPS),
                "note": "fine_risk rows train only the fine head; they do not add coarse malicious loss.",
                "fine_positive_counts": Counter(
                    label for sample in samples for label in sample.fine_label_names
                ),
            },
            ensure_ascii=False,
        )
    )

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.torch_dtype)
    router_device = torch.device(args.router_device) if args.router_device else None
    model = HierarchicalRiskRouter(
        model_name_or_path=args.model_name_or_path,
        num_coarse_labels=len(coarse_label_to_id),
        num_fine_labels=len(fine_label_to_id),
        device=device,
        router_device=router_device,
        torch_dtype=dtype,
        model_load_kwargs=build_model_load_kwargs(args, dtype),
        max_length=args.max_length,
        hidden_state_layer=args.hidden_state_layer,
        router_layers=args.router_layers,
        router_heads=args.router_heads,
        dropout=args.dropout,
        use_chat_template=args.use_chat_template,
        chat_format=args.chat_format,
    )
    train_device = model.router_device
    if args.gradient_checkpointing:
        model.backbone.gradient_checkpointing_enable()

    coarse_train_loader = build_loader(coarse_train_samples, batch_size=args.batch_size, shuffle=True)
    coarse_val_loader = build_loader(coarse_val_samples, batch_size=args.batch_size, shuffle=False)
    train_loader = build_loader(train_samples, batch_size=args.batch_size, shuffle=True)
    val_loader = build_loader(val_samples, batch_size=args.batch_size, shuffle=False)
    test_loader = build_loader(test_samples, batch_size=args.batch_size, shuffle=False)

    coarse_criterion: nn.Module
    if args.loss_type == "ce":
        coarse_criterion = nn.CrossEntropyLoss()
    else:
        coarse_criterion = FocalLoss(alpha=args.focal_alpha, gamma=args.focal_gamma)
    fine_criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        list(model.router_transformer.parameters())
        + list(model.coarse_classifier.parameters())
        + list(model.fine_classifier.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_val_metrics: Dict[str, object] | None = None
    best_state: Dict[str, Dict[str, torch.Tensor]] | None = None
    history: List[Dict[str, float | int | str]] = []
    interrupted = False

    try:
        for epoch in range(1, args.coarse_epochs + 1):
            train_stats = train_one_epoch(
                model=model,
                data_loader=coarse_train_loader,
                device=train_device,
                optimizer=optimizer,
                coarse_criterion=coarse_criterion,
                fine_criterion=fine_criterion,
                args=args,
                epoch_label=f"Coarse epoch {epoch}/{args.coarse_epochs}",
                include_fine_loss=False,
            )
            val_metrics = evaluate_model(
                model, coarse_val_loader, train_device, "粗粒度验证", coarse_id_to_label, fine_id_to_label, args.fine_threshold
            )
            history.append(
                {
                    "phase": "coarse",
                    "epoch": epoch,
                    **train_stats,
                    "val_coarse_accuracy": float(val_metrics["coarse_accuracy"]),
                    "val_fine_micro_f1": float(val_metrics["fine_micro_f1"]),
                    "val_fine_macro_f1": float(val_metrics["fine_macro_f1"]),
                    "val_hierarchical_exact_match": float(val_metrics["hierarchical_exact_match"]),
                }
            )
            print(
                f"Coarse epoch {epoch}: train_loss={train_stats['train_loss']:.4f}, "
                f"val_coarse_acc={val_metrics['coarse_accuracy']:.4f}"
            )

        for epoch in range(1, args.joint_epochs + 1):
            train_stats = train_one_epoch(
                model=model,
                data_loader=train_loader,
                device=train_device,
                optimizer=optimizer,
                coarse_criterion=coarse_criterion,
                fine_criterion=fine_criterion,
                args=args,
                epoch_label=f"Joint epoch {epoch}/{args.joint_epochs}",
                include_fine_loss=True,
            )
            val_metrics = evaluate_model(
                model, val_loader, train_device, "层级验证", coarse_id_to_label, fine_id_to_label, args.fine_threshold
            )
            history.append(
                {
                    "phase": "joint",
                    "epoch": epoch,
                    **train_stats,
                    "val_coarse_accuracy": float(val_metrics["coarse_accuracy"]),
                    "val_fine_micro_f1": float(val_metrics["fine_micro_f1"]),
                    "val_fine_macro_f1": float(val_metrics["fine_macro_f1"]),
                    "val_hierarchical_exact_match": float(val_metrics["hierarchical_exact_match"]),
                }
            )
            print(
                f"Joint epoch {epoch}: train_loss={train_stats['train_loss']:.4f}, "
                f"val_coarse_acc={val_metrics['coarse_accuracy']:.4f}, "
                f"val_fine_micro_f1={val_metrics['fine_micro_f1']:.4f}"
            )

            if best_val_metrics is None or score_for_best(val_metrics) > score_for_best(best_val_metrics):
                best_val_metrics = dict(val_metrics)
                best_state = current_state(model)

            if best_val_metrics is not None and best_state is not None:
                save_checkpoint(
                    output_dir=args.output_dir,
                    model=model,
                    coarse_label_to_id=coarse_label_to_id,
                    fine_label_to_id=fine_label_to_id,
                    best_val_metrics=best_val_metrics,
                    test_metrics=None,
                    args=args,
                    state_override=best_state,
                )
    except KeyboardInterrupt:
        interrupted = True
        if best_val_metrics is not None and best_state is not None:
            save_checkpoint(
                output_dir=args.output_dir,
                model=model,
                coarse_label_to_id=coarse_label_to_id,
                fine_label_to_id=fine_label_to_id,
                best_val_metrics=best_val_metrics,
                test_metrics=None,
                args=args,
                state_override=best_state,
            )
            print(
                "KeyboardInterrupt received. Saved best checkpoint to "
                f"{args.output_dir / 'hierarchical_router_checkpoint.pt'}."
            )
        else:
            print("KeyboardInterrupt received before any joint validation metrics were available.")

    if interrupted:
        return
    if best_val_metrics is None or best_state is None:
        best_val_metrics = evaluate_model(
            model, val_loader, train_device, "层级验证(final)", coarse_id_to_label, fine_id_to_label, args.fine_threshold
        )
        best_state = current_state(model)

    load_state(model, best_state)
    train_metrics = evaluate_model(
        model, train_loader, train_device, "训练(best)", coarse_id_to_label, fine_id_to_label, args.fine_threshold
    )
    val_metrics = evaluate_model(
        model, val_loader, train_device, "验证(best)", coarse_id_to_label, fine_id_to_label, args.fine_threshold
    )
    test_metrics = evaluate_model(
        model, test_loader, train_device, "测试", coarse_id_to_label, fine_id_to_label, args.fine_threshold
    )

    save_checkpoint(
        output_dir=args.output_dir,
        model=model,
        coarse_label_to_id=coarse_label_to_id,
        fine_label_to_id=fine_label_to_id,
        best_val_metrics=val_metrics,
        test_metrics=test_metrics,
        args=args,
    )

    metrics_payload = {
        "config": {
            "model_name_or_path": args.model_name_or_path,
            "general_jsonl": str(args.general_jsonl),
            "coarse_risk_jsonl": str(args.coarse_risk_jsonl),
            "fine_data_root": str(args.fine_data_root),
            "fine_multilabel_jsonl": str(args.fine_multilabel_jsonl),
            "fine_label_names": args.fine_label_names,
            "fine_category_jsonl": args.fine_category_jsonl,
            "exclude_fine_dirs": args.exclude_fine_dirs,
            "general_text_fields": args.general_text_fields,
            "prompt_text_field": args.prompt_text_field,
            "general_label": args.general_label,
            "risk_label": args.risk_label,
            "max_general_samples": args.max_general_samples,
            "max_coarse_risk_samples": args.max_coarse_risk_samples,
            "max_fine_multilabel_samples": args.max_fine_multilabel_samples,
            "max_samples_per_fine_category": args.max_samples_per_fine_category,
            "min_samples_per_fine_label": args.min_samples_per_fine_label,
            "dedup_within_file": args.dedup_within_file,
            "dedup_global": args.dedup_global,
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "test_ratio": args.test_ratio,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "coarse_epochs": args.coarse_epochs,
            "joint_epochs": args.joint_epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "max_length": args.max_length,
            "hidden_state_layer": args.hidden_state_layer,
            "router_layers": args.router_layers,
            "router_heads": args.router_heads,
            "dropout": args.dropout,
            "loss_type": args.loss_type,
            "coarse_loss_weight": args.coarse_loss_weight,
            "fine_loss_weight": args.fine_loss_weight,
            "fine_threshold": args.fine_threshold,
            "torch_dtype": args.torch_dtype,
            "device": str(device),
            "router_device": str(train_device),
            "model_dispatch": args.model_dispatch,
            "max_memory": args.max_memory,
            "run_name": args.run_name,
        },
        "coarse_label_to_id": coarse_label_to_id,
        "fine_label_to_id": fine_label_to_id,
        "data_summary": {
            "raw_counts": raw_counts,
            "source_group_counts": Counter(sample.source_group for sample in samples),
            "fine_positive_counts": Counter(label for sample in samples for label in sample.fine_label_names),
            "train_counts_by_source_group": Counter(sample.source_group for sample in train_samples),
            "val_counts_by_source_group": Counter(sample.source_group for sample in val_samples),
            "test_counts_by_source_group": Counter(sample.source_group for sample in test_samples),
            "train_positive_counts_by_fine_label": Counter(
                label for sample in train_samples for label in sample.fine_label_names
            ),
            "val_positive_counts_by_fine_label": Counter(
                label for sample in val_samples for label in sample.fine_label_names
            ),
            "test_positive_counts_by_fine_label": Counter(
                label for sample in test_samples for label in sample.fine_label_names
            ),
        },
        "history": history,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"output_dir": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
