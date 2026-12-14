from __future__ import annotations

import math
from typing import Any

import torch

from ..safr_stage1.constants import FACTORS
from ..safr_stage1.data import JsonlOffsetIndex, PairwiseDataset, PointwiseDataset
from .constants import LEVEL_BOUNDARIES, LEVEL_CENTERS


def strip_factor_slots(prompt: str) -> str:
    """Remove the legacy special-token section while keeping the evidence context."""
    return prompt.rsplit("Factor slots:", maxsplit=1)[0].rstrip()


def tokenize_without_factor_slots(
    tokenizer,
    prompt: str,
    max_length: int,
) -> dict[str, list[int]]:
    return tokenizer(
        strip_factor_slots(prompt),
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
    )


def score_to_level_index(score: float) -> int:
    """Quantize a proxy score into one of five equal-width intervals."""
    score = float(score)
    if not math.isfinite(score):
        score = 0.5
    score = min(max(score, 0.0), 1.0)
    return sum(score >= boundary for boundary in LEVEL_BOUNDARIES)


def score_to_ordinal_target(score: float) -> list[float]:
    """Return a hard one-hot target that discards within-interval decimals."""
    level_index = score_to_level_index(score)
    return [
        1.0 if index == level_index else 0.0
        for index in range(len(LEVEL_CENTERS))
    ]


class PointwiseCollator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, records: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        tokenized = [
            tokenize_without_factor_slots(self.tokenizer, record["prompt"], self.max_length)
            for record in records
        ]
        batch = self.tokenizer.pad(tokenized, padding=True, return_tensors="pt")
        batch["soft_levels"] = torch.tensor(
            [
                [
                    score_to_ordinal_target(
                        record["supervision"]["proxy_scores"][factor]
                    )
                    for factor in FACTORS
                ]
                for record in records
            ],
            dtype=torch.float32,
        )
        batch["factor_confidences"] = torch.tensor(
            [
                [
                    record["supervision"]["pointwise_confidence"][factor]
                    for factor in FACTORS
                ]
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
            tokenize_without_factor_slots(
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


__all__ = [
    "JsonlOffsetIndex",
    "PairwiseCollator",
    "PairwiseDataset",
    "PointwiseCollator",
    "PointwiseDataset",
    "score_to_level_index",
    "score_to_ordinal_target",
    "strip_factor_slots",
    "tokenize_without_factor_slots",
]
