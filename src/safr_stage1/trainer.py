from __future__ import annotations

import json
import logging
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
from tqdm.auto import tqdm

from .constants import FACTORS


def move_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


class ScalarTracker:
    def __init__(self):
        self.sums: dict[str, float] = defaultdict(float)
        self.counts: dict[str, int] = defaultdict(int)

    def update(self, values: dict[str, float], count: int = 1) -> None:
        for key, value in values.items():
            if math.isfinite(float(value)):
                self.sums[key] += float(value) * count
                self.counts[key] += count

    def averages(self) -> dict[str, float]:
        return {
            key: self.sums[key] / max(self.counts[key], 1)
            for key in self.sums
        }


@torch.no_grad()
def evaluate(
    model,
    point_loader,
    pair_loader,
    accelerator,
    max_batches: int,
    pair_temperature: float,
) -> dict[str, float]:
    model.eval()
    tracker = ScalarTracker()
    ser_probabilities: list[float] = []
    ser_labels: list[int] = []
    factor_correct = np.zeros(len(FACTORS), dtype=np.float64)
    factor_total = np.zeros(len(FACTORS), dtype=np.float64)
    predicted_factor_scores: list[list[float]] = []
    proxy_factor_scores: list[list[float]] = []
    pair_correct = np.zeros(len(FACTORS), dtype=np.float64)
    pair_total = np.zeros(len(FACTORS), dtype=np.float64)
    continuous_head = False

    point_progress_total = (
        len(point_loader) if max_batches <= 0 else min(len(point_loader), max_batches)
    )
    for batch_index, batch in enumerate(
        tqdm(
            point_loader,
            total=point_progress_total,
            desc="evaluating pointwise",
            disable=not accelerator.is_local_main_process,
        )
    ):
        if max_batches > 0 and batch_index >= max_batches:
            break
        batch = move_to_device(batch, accelerator.device)
        output = model(
            task="pointwise",
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            soft_levels=batch["soft_levels"],
            factor_confidences=batch["factor_confidences"],
            ser_label=batch["ser_label"],
            **({"proxy_scores": batch["regression_targets"]} if "regression_targets" in batch else {}),
            **({"weight_features": batch["weight_features"]} if "weight_features" in batch else {}),
        )
        encoding = output["encoding"]
        losses = output["losses"]
        if encoding.level_logits is None:
            continuous_head = True
            # Reporting only: a continuous head has no categorical logits.
            boundaries = encoding.factor_scores.new_tensor([0.2, 0.4, 0.6, 0.8])
            levels = torch.bucketize(encoding.factor_scores.contiguous(), boundaries, right=True)
        else:
            levels = encoding.level_logits.argmax(dim=-1)
        gathered_levels = accelerator.gather_for_metrics(levels)
        gathered_soft = accelerator.gather_for_metrics(batch["soft_levels"].float())
        gathered_ser = accelerator.gather_for_metrics(encoding.ser_logits.float())
        gathered_labels = accelerator.gather_for_metrics(batch["ser_label"].float())
        gathered_factor_scores = accelerator.gather_for_metrics(encoding.factor_scores.float())
        gathered_proxy_scores = accelerator.gather_for_metrics(batch["proxy_scores"].float())
        predicted_levels = gathered_levels.cpu().numpy()
        gold_levels = gathered_soft.argmax(dim=-1).cpu().numpy()
        factor_correct += (predicted_levels == gold_levels).sum(axis=0)
        factor_total += predicted_levels.shape[0]
        ser_probabilities.extend(torch.sigmoid(gathered_ser).cpu().tolist())
        ser_labels.extend(gathered_labels.int().cpu().tolist())
        predicted_factor_scores.extend(gathered_factor_scores.cpu().tolist())
        proxy_factor_scores.extend(gathered_proxy_scores.cpu().tolist())
        tracker.update({f"eval_{key}": value.item() for key, value in losses.items()})

    pair_progress_total = (
        len(pair_loader) if max_batches <= 0 else min(len(pair_loader), max_batches)
    )
    for batch_index, batch in enumerate(
        tqdm(
            pair_loader,
            total=pair_progress_total,
            desc="evaluating pairwise",
            disable=not accelerator.is_local_main_process,
        )
    ):
        if max_batches > 0 and batch_index >= max_batches:
            break
        batch = move_to_device(batch, accelerator.device)
        output = model(
            task="pairwise",
            input_ids_a=batch["input_ids_a"],
            attention_mask_a=batch["attention_mask_a"],
            input_ids_b=batch["input_ids_b"],
            attention_mask_b=batch["attention_mask_b"],
            factor_index=batch["factor_index"],
            direction=batch["direction"],
            pair_weight=batch["pair_weight"],
            pair_temperature=pair_temperature,
            **({"weight_features": batch["weight_features"]} if "weight_features" in batch else {}),
        )
        pair_loss = output["loss"]
        signed_difference = output["signed_difference"]
        gathered_difference = accelerator.gather_for_metrics(signed_difference.float())
        gathered_factor = accelerator.gather_for_metrics(batch["factor_index"])
        differences = gathered_difference.cpu().numpy()
        factors = gathered_factor.cpu().numpy()
        for factor_index in range(len(FACTORS)):
            mask = factors == factor_index
            pair_correct[factor_index] += (differences[mask] > 0).sum()
            pair_total[factor_index] += mask.sum()
        tracker.update({"eval_pair_loss": pair_loss.item()})

    metrics = tracker.averages()
    labels = np.asarray(ser_labels, dtype=np.int64)
    probabilities = np.asarray(ser_probabilities, dtype=np.float64)
    predictions = probabilities >= 0.5
    true_positive = int(((predictions == 1) & (labels == 1)).sum())
    false_positive = int(((predictions == 1) & (labels == 0)).sum())
    false_negative = int(((predictions == 0) & (labels == 1)).sum())
    metrics["eval_ser_accuracy"] = float((predictions == labels).mean()) if len(labels) else 0.0
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    metrics["eval_ser_precision"] = precision
    metrics["eval_ser_recall"] = recall
    metrics["eval_ser_f1"] = 2 * precision * recall / max(precision + recall, 1e-12)
    metrics["eval_ser_auc"] = (
        float(roc_auc_score(labels, probabilities))
        if len(np.unique(labels)) == 2
        else float("nan")
    )
    for index, factor in enumerate(FACTORS):
        metrics[f"eval_level_accuracy/{factor}"] = float(
            factor_correct[index] / max(factor_total[index], 1)
        )
        metrics[f"eval_pair_accuracy/{factor}"] = float(
            pair_correct[index] / max(pair_total[index], 1)
        )
        if predicted_factor_scores:
            if continuous_head:
                errors = np.asarray(predicted_factor_scores)[:, index] - np.asarray(proxy_factor_scores)[:, index]
                metrics[f"eval_proxy_mae/{factor}"] = float(np.abs(errors).mean())
                metrics[f"eval_proxy_rmse/{factor}"] = float(np.sqrt(np.mean(errors ** 2)))
            correlation = spearmanr(
                np.asarray(predicted_factor_scores)[:, index],
                np.asarray(proxy_factor_scores)[:, index],
            ).statistic
            metrics[f"eval_spearman/{factor}"] = float(correlation)
    metrics["eval_level_accuracy"] = float(factor_correct.sum() / max(factor_total.sum(), 1))
    metrics["eval_pair_accuracy"] = float(pair_correct.sum() / max(pair_total.sum(), 1))
    if continuous_head and predicted_factor_scores:
        errors = np.asarray(predicted_factor_scores) - np.asarray(proxy_factor_scores)
        metrics["eval_proxy_mae"] = float(np.abs(errors).mean())
        metrics["eval_proxy_rmse"] = float(np.sqrt(np.mean(errors ** 2)))
    model.train()
    return metrics


def save_checkpoint(
    accelerator,
    model,
    optimizer,
    scheduler,
    output_dir: Path,
    step: int,
    trainer_state: dict[str, Any],
    save_total_limit: int,
) -> Path:
    checkpoint_dir = output_dir / f"checkpoint-{step}"
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.backbone.save_pretrained(
            checkpoint_dir / "backbone_adapter",
            safe_serialization=True,
        )
        torch.save(unwrapped.task_state_dict(), checkpoint_dir / "stage1_task_heads.pt")
        torch.save(optimizer.state_dict(), checkpoint_dir / "optimizer.pt")
        torch.save(scheduler.state_dict(), checkpoint_dir / "scheduler.pt")
        torch.save(
            {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            checkpoint_dir / "rng_state.pt",
        )
        (checkpoint_dir / "trainer_state.json").write_text(
            json.dumps(trainer_state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        checkpoints = sorted(
            output_dir.glob("checkpoint-*"),
            key=lambda path: int(path.name.split("-")[-1]),
        )
        while save_total_limit > 0 and len(checkpoints) > save_total_limit:
            oldest = checkpoints.pop(0)
            shutil.rmtree(oldest)
    accelerator.wait_for_everyone()
    return checkpoint_dir


def load_training_state(
    checkpoint_dir: Path,
    optimizer,
    scheduler,
) -> dict[str, Any]:
    optimizer.load_state_dict(
        torch.load(
            checkpoint_dir / "optimizer.pt",
            map_location="cpu",
            weights_only=False,
        )
    )
    scheduler.load_state_dict(
        torch.load(
            checkpoint_dir / "scheduler.pt",
            map_location="cpu",
            weights_only=False,
        )
    )
    rng_path = checkpoint_dir / "rng_state.pt"
    if rng_path.exists():
        rng = torch.load(rng_path, map_location="cpu", weights_only=False)
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"].byte())
        if torch.cuda.is_available() and rng.get("cuda") is not None:
            torch.cuda.set_rng_state_all([state.byte() for state in rng["cuda"]])
    return json.loads(
        (checkpoint_dir / "trainer_state.json").read_text(encoding="utf-8")
    )


def save_model_artifacts(accelerator, model, tokenizer, output_dir: Path) -> None:
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        logging.info("Saving Stage1 model artifacts to %s", output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.backbone.save_pretrained(
            output_dir / "backbone_adapter",
            safe_serialization=True,
        )
        torch.save(unwrapped.task_state_dict(), output_dir / "stage1_task_heads.pt")
        tokenizer.save_pretrained(output_dir / "tokenizer")
        logging.info("Saved Stage1 model artifacts to %s", output_dir)
    accelerator.wait_for_everyone()
