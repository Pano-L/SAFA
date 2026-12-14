from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from .constants import FACTOR_TOKENS, FACTORS


class JsonlOffsetIndex:
    def __init__(self, path: Path, description: str | None = None):
        self.path = path
        self.offsets: list[int] = []
        self._handle = None
        progress = tqdm(
            total=path.stat().st_size,
            unit="B",
            unit_scale=True,
            desc=description or f"indexing {path.name}",
        )
        with path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                self.offsets.append(offset)
                progress.update(len(line))
        progress.close()

    def __len__(self) -> int:
        return len(self.offsets)

    def read(self, index: int) -> dict[str, Any]:
        if self._handle is None:
            self._handle = self.path.open("rb")
        self._handle.seek(self.offsets[index])
        return json.loads(self._handle.readline().decode("utf-8"))

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handle"] = None
        return state


class PointwiseDataset(Dataset):
    def __init__(self, path: Path, dataset_filter: str | None = None):
        if not path.exists() or path.stat().st_size == 0:
            raise ValueError(f"Pointwise JSONL is missing or empty: {path}")
        self.index = JsonlOffsetIndex(path)
        self.dataset_filter = dataset_filter
        self.selected_indices: list[int] = []
        self.datasets: list[str] = []
        self.labels: list[int] = []
        self.sample_ids: list[str] = []
        self.sample_id_to_index: dict[str, int] = {}
        for line_index in tqdm(
            range(len(self.index)),
            desc=f"reading metadata {path.name}",
            unit="sample",
        ):
            record = self.index.read(line_index)
            dataset = str(record["dataset"])
            if dataset_filter is not None and dataset != dataset_filter:
                continue
            sample_id = str(record["sample_id"])
            if sample_id in self.sample_id_to_index:
                raise ValueError(f"Duplicate pointwise sample_id: {sample_id}")
            self.datasets.append(dataset)
            self.labels.append(int(record["supervision"]["serendipity_label"]))
            self.sample_ids.append(sample_id)
            self.sample_id_to_index[sample_id] = line_index
            self.selected_indices.append(line_index)
        self.index.close()
        if not self.selected_indices:
            suffix = f" for dataset={dataset_filter}" if dataset_filter else ""
            raise ValueError(f"No pointwise samples found in {path}{suffix}")

    def __len__(self) -> int:
        return len(self.selected_indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.index.read(self.selected_indices[index])

    def get_by_id(self, sample_id: str) -> dict[str, Any]:
        return self.index.read(self.sample_id_to_index[sample_id])

    def sampling_weights(self, balance_power: float) -> torch.Tensor:
        counts = Counter(self.datasets)
        return torch.tensor(
            [counts[dataset] ** (-balance_power) for dataset in self.datasets],
            dtype=torch.double,
        )

    def effective_pos_weight(self, weights: torch.Tensor) -> float:
        labels = torch.tensor(self.labels, dtype=torch.bool)
        positive = weights[labels].sum().item()
        negative = weights[~labels].sum().item()
        return float(negative / max(positive, 1e-12))


class PairwiseDataset(Dataset):
    def __init__(
        self,
        pair_path: Path,
        pointwise: PointwiseDataset,
        dataset_filter: str | None = None,
    ):
        if not pair_path.exists() or pair_path.stat().st_size == 0:
            raise ValueError(f"Pairwise JSONL is missing or empty: {pair_path}")
        self.pairs = JsonlOffsetIndex(pair_path)
        self.pointwise = pointwise
        self.selected_indices: list[int] = []
        self.groups: list[str] = []
        for line_index in tqdm(
            range(len(self.pairs)),
            desc=f"reading pair metadata {pair_path.name}",
            unit="pair",
        ):
            pair = self.pairs.read(line_index)
            dataset = str(pair["dataset"])
            if dataset_filter is not None and dataset != dataset_filter:
                continue
            for key in ("sample_a_id", "sample_b_id"):
                if pair[key] not in pointwise.sample_id_to_index:
                    raise ValueError(
                        f"Pair references missing pointwise sample: {pair[key]}"
                    )
            self.selected_indices.append(line_index)
            self.groups.append(f"{dataset}:{pair['factor']}")
        self.pairs.close()
        if not self.selected_indices:
            suffix = f" for dataset={dataset_filter}" if dataset_filter else ""
            raise ValueError(f"No pairwise samples found in {pair_path}{suffix}")

    def __len__(self) -> int:
        return len(self.selected_indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        pair = self.pairs.read(self.selected_indices[index])
        return {
            "pair": pair,
            "sample_a": self.pointwise.get_by_id(pair["sample_a_id"]),
            "sample_b": self.pointwise.get_by_id(pair["sample_b_id"]),
        }

    def sampling_weights(self, balance_power: float) -> torch.Tensor:
        counts = Counter(self.groups)
        return torch.tensor(
            [counts[group] ** (-balance_power) for group in self.groups],
            dtype=torch.double,
        )


def tokenize_preserving_factor_slots(tokenizer, prompt: str, max_length: int) -> dict[str, list[int]]:
    slot_ids = [
        tokenizer.convert_tokens_to_ids(FACTOR_TOKENS[factor])
        for factor in FACTORS
    ]
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    if any(token_id is None or token_id == unk_token_id for token_id in slot_ids):
        raise ValueError("Tokenizer does not contain all six factor special tokens.")
    context_budget = max_length - len(slot_ids)
    if context_budget <= 0:
        raise ValueError("max_length is too small to retain factor tokens.")
    context = prompt.rsplit("Factor slots:", maxsplit=1)[0].rstrip()
    context_ids = tokenizer(
        context,
        add_special_tokens=True,
        truncation=True,
        max_length=context_budget,
    )["input_ids"]
    input_ids = context_ids + slot_ids
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}


class PointwiseCollator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, records: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        tokenized = [
            tokenize_preserving_factor_slots(self.tokenizer, record["prompt"], self.max_length)
            for record in records
        ]
        batch = self.tokenizer.pad(tokenized, padding=True, return_tensors="pt")
        batch["soft_levels"] = torch.tensor(
            [
                [record["supervision"]["soft_levels"][factor] for factor in FACTORS]
                for record in records
            ],
            dtype=torch.float32,
        )
        batch["factor_confidences"] = torch.tensor(
            [
                [record["supervision"]["pointwise_confidence"][factor] for factor in FACTORS]
                for record in records
            ],
            dtype=torch.float32,
        )
        batch["ser_label"] = torch.tensor(
            [record["supervision"]["serendipity_label"] for record in records],
            dtype=torch.float32,
        )
        batch["proxy_scores"] = torch.tensor(
            [
                [record["supervision"]["proxy_scores"][factor] for factor in FACTORS]
                for record in records
            ],
            dtype=torch.float32,
        )
        return batch


class PairwiseCollator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def _collate_prompts(self, records: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        tokenized = [
            tokenize_preserving_factor_slots(
                self.tokenizer,
                record["prompt"],
                self.max_length,
            )
            for record in records
        ]
        return self.tokenizer.pad(tokenized, padding=True, return_tensors="pt")

    def __call__(self, records: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch_a = self._collate_prompts([record["sample_a"] for record in records])
        batch_b = self._collate_prompts([record["sample_b"] for record in records])
        result = {
            f"{key}_a": value
            for key, value in batch_a.items()
            if key in {"input_ids", "attention_mask"}
        }
        result.update(
            {
                f"{key}_b": value
                for key, value in batch_b.items()
                if key in {"input_ids", "attention_mask"}
            }
        )
        result["factor_index"] = torch.tensor(
            [record["pair"]["factor_index"] for record in records],
            dtype=torch.long,
        )
        result["direction"] = torch.tensor(
            [record["pair"]["direction"] for record in records],
            dtype=torch.float32,
        )
        result["pair_weight"] = torch.tensor(
            [record["pair"]["pair_weight"] for record in records],
            dtype=torch.float32,
        )
        result["proxy_margin"] = torch.tensor(
            [record["pair"]["proxy_margin"] for record in records],
            dtype=torch.float32,
        )
        return result
