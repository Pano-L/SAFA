"""Infer SAFR v2 factor scores using the existing export pipeline."""

from typing import Any

import torch

from scripts import infer_stage1_factors as pipeline

from ..safr_stage1.constants import FACTORS
from .data import tokenize_without_factor_slots
from .model import SAFRV2Model


class FactorInferenceCollatorV2:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        tokenized = [
            tokenize_without_factor_slots(
                self.tokenizer,
                record["prompt"],
                self.max_length,
            )
            for record in records
        ]
        batch = dict(
            self.tokenizer.pad(tokenized, padding=True, return_tensors="pt")
        )
        batch["ser_label"] = torch.tensor(
            [record["supervision"]["serendipity_label"] for record in records],
            dtype=torch.long,
        )
        batch["proxy_scores"] = torch.tensor(
            [
                [
                    record["supervision"]["proxy_scores"][factor]
                    for factor in FACTORS
                ]
                for record in records
            ],
            dtype=torch.float32,
        )
        batch["metadata"] = [
            {
                "sample_id": record["sample_id"],
                "dataset": record["dataset"],
                "user_id": record["user_id"],
                "item_id": record["item_id"],
            }
            for record in records
        ]
        return batch


def main() -> None:
    pipeline.FactorInferenceCollator = FactorInferenceCollatorV2
    pipeline.SAFRStage1Model = SAFRV2Model
    pipeline.main()


if __name__ == "__main__":
    main()
