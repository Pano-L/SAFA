from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from accelerate import Accelerator
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from .constants import FACTORS
from .data import PointwiseDataset, tokenize_preserving_factor_slots
from .model import SAFRStage1Model
from .trainer import move_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate whether Stage1 factors beat proxy factors and are disentangled."
    )
    parser.add_argument("--base_model", default="../models/Llama-3-8b")
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, default=Path("./outputs/stage1_data"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--prompt_scores_dir", type=Path, default=None)
    parser.add_argument(
        "--dataset_filter",
        choices=["serendipity2018", "SerenLens_Books", "SerenLens_Movies"],
        required=True,
    )
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_validation_samples", type=int, default=0)
    parser.add_argument("--max_test_samples", type=int, default=0)
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="bf16")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class FactorInferenceCollator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        tokenized = [
            tokenize_preserving_factor_slots(self.tokenizer, record["prompt"], self.max_length)
            for record in records
        ]
        batch = dict(self.tokenizer.pad(tokenized, padding=True, return_tensors="pt"))
        batch["ser_label"] = torch.tensor(
            [record["supervision"]["serendipity_label"] for record in records],
            dtype=torch.long,
        )
        batch["proxy_scores"] = torch.tensor(
            [
                [record["supervision"]["proxy_scores"][factor] for factor in FACTORS]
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


def tensor_cosine_matrices(values: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    normalized = values / np.maximum(norm, 1e-12)
    matrices = np.matmul(normalized, np.swapaxes(normalized, 1, 2))
    return matrices


def offdiag_mean_abs(matrix: np.ndarray) -> float:
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    return float(np.nanmean(np.abs(matrix[mask])))


def safe_corrcoef(values: np.ndarray, method: str) -> np.ndarray:
    matrix = np.eye(values.shape[1], dtype=np.float64)
    for i in range(values.shape[1]):
        for j in range(i + 1, values.shape[1]):
            if method == "spearman":
                corr = spearmanr(values[:, i], values[:, j]).statistic
            else:
                corr = np.corrcoef(values[:, i], values[:, j])[0, 1]
            if not np.isfinite(corr):
                corr = 0.0
            matrix[i, j] = matrix[j, i] = float(corr)
    return matrix


def classification_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = probabilities >= 0.5
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
    }
    metrics["auc"] = (
        float(roc_auc_score(labels, probabilities))
        if len(np.unique(labels)) == 2
        else float("nan")
    )
    return metrics


def probability_summary(probabilities: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(probabilities)),
        "p10": float(np.quantile(probabilities, 0.10)),
        "p25": float(np.quantile(probabilities, 0.25)),
        "mean": float(np.mean(probabilities)),
        "p50": float(np.quantile(probabilities, 0.50)),
        "p75": float(np.quantile(probabilities, 0.75)),
        "p90": float(np.quantile(probabilities, 0.90)),
        "max": float(np.max(probabilities)),
        "positive_rate_at_0.5": float(np.mean(probabilities >= 0.5)),
    }


def threshold_sweep(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    best = {
        "threshold": 0.5,
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": -1.0,
        "positive_rate": 0.0,
    }
    for threshold in np.linspace(0.05, 0.95, 91):
        predictions = probabilities >= threshold
        current = {
            "threshold": float(threshold),
            "accuracy": float(accuracy_score(labels, predictions)),
            "precision": float(precision_score(labels, predictions, zero_division=0)),
            "recall": float(recall_score(labels, predictions, zero_division=0)),
            "f1": float(f1_score(labels, predictions, zero_division=0)),
            "positive_rate": float(np.mean(predictions)),
        }
        if current["f1"] > best["f1"]:
            best = current
    return best


def metrics_at_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    predictions = probabilities >= threshold
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "positive_rate": float(np.mean(predictions)),
    }


def fit_and_evaluate(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    seed: int,
    validation_features: np.ndarray | None = None,
    validation_labels: np.ndarray | None = None,
) -> dict[str, float]:
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
        ),
    )
    classifier.fit(train_features, train_labels)
    probabilities = classifier.predict_proba(test_features)[:, 1]
    metrics = classification_metrics(test_labels, probabilities)
    metrics["probability_summary"] = probability_summary(probabilities)
    metrics["best_f1_threshold"] = threshold_sweep(test_labels, probabilities)
    if validation_features is not None and validation_labels is not None:
        validation_probabilities = classifier.predict_proba(validation_features)[:, 1]
        validation_selection = threshold_sweep(validation_labels, validation_probabilities)
        selected_threshold = validation_selection["threshold"]
        metrics["validation_threshold_selection"] = validation_selection
        metrics["test_at_validation_threshold"] = metrics_at_threshold(
            test_labels,
            probabilities,
            selected_threshold,
        )
    return metrics


def fit_probabilities(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    seed: int,
) -> np.ndarray:
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
        ),
    )
    classifier.fit(train_features, train_labels)
    return classifier.predict_proba(test_features)[:, 1]


def load_prompt_features(prompt_scores_dir: Path, split: str, sample_ids: list[str]) -> np.ndarray:
    path = prompt_scores_dir / f"{split}_prompt_only_scores.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing prompt-only score file: {path}")
    frame = pd.read_csv(path)
    score_columns = [f"prompt_{factor}" for factor in FACTORS]
    missing = [column for column in ["sample_id", *score_columns] if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")
    frame = frame.drop_duplicates("sample_id", keep="last").set_index("sample_id")
    missing_ids = [sample_id for sample_id in sample_ids if sample_id not in frame.index]
    if missing_ids:
        raise ValueError(
            f"{path} is missing {len(missing_ids)} samples, first={missing_ids[:3]}"
        )
    return frame.loc[sample_ids, score_columns].to_numpy(dtype=np.float64)


@torch.no_grad()
def infer_split(
    split: str,
    model,
    tokenizer,
    data_dir: Path,
    dataset_filter: str,
    accelerator: Accelerator,
    max_length: int,
    batch_size: int,
    num_workers: int,
    max_samples: int,
) -> dict[str, Any]:
    dataset = PointwiseDataset(
        data_dir / f"{split}.jsonl",
        dataset_filter=dataset_filter,
    )
    if max_samples > 0:
        dataset.selected_indices = dataset.selected_indices[:max_samples]
        dataset.datasets = dataset.datasets[:max_samples]
        dataset.labels = dataset.labels[:max_samples]
        dataset.sample_ids = dataset.sample_ids[:max_samples]
        dataset.sample_id_to_index = {
            sample_id: line_index
            for sample_id, line_index in zip(dataset.sample_ids, dataset.selected_indices)
        }
    collator = FactorInferenceCollator(tokenizer, max_length)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
    )
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.eval()

    rows: list[dict[str, Any]] = []
    labels: list[int] = []
    proxy_scores: list[list[float]] = []
    stage1_scores: list[list[float]] = []
    state_matrices: list[np.ndarray] = []
    attention_matrices: list[np.ndarray] = []

    for batch in tqdm(loader, desc=f"inferring {split} factors"):
        metadata = batch.pop("metadata")
        batch = move_to_device(batch, accelerator.device)
        encoding = unwrapped(
            task="encode",
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        factor_scores = encoding.factor_scores.float().cpu().numpy()
        factor_states = encoding.factor_states.float().cpu().numpy()
        attention = encoding.attention_weights.float().cpu().numpy()
        state_cos = tensor_cosine_matrices(factor_states)
        attention_cos = tensor_cosine_matrices(attention)
        label_batch = batch["ser_label"].cpu().numpy()
        proxy_batch = batch["proxy_scores"].float().cpu().numpy()

        for index, meta in enumerate(metadata):
            row = dict(meta)
            row["split"] = split
            row["ser_label"] = int(label_batch[index])
            for factor_index, factor in enumerate(FACTORS):
                row[f"proxy_{factor}"] = float(proxy_batch[index, factor_index])
                row[f"stage1_{factor}"] = float(factor_scores[index, factor_index])
            rows.append(row)
        labels.extend(label_batch.tolist())
        proxy_scores.extend(proxy_batch.tolist())
        stage1_scores.extend(factor_scores.tolist())
        state_matrices.extend(state_cos)
        attention_matrices.extend(attention_cos)

    return {
        "rows": rows,
        "labels": np.asarray(labels, dtype=np.int64),
        "proxy": np.asarray(proxy_scores, dtype=np.float64),
        "stage1": np.asarray(stage1_scores, dtype=np.float64),
        "state_cosine": np.asarray(state_matrices, dtype=np.float64),
        "attention_cosine": np.asarray(attention_matrices, dtype=np.float64),
    }


def save_matrix(matrix: np.ndarray, path: Path) -> None:
    pd.DataFrame(matrix, index=FACTORS, columns=FACTORS).to_csv(path)


def save_score_correlation_outputs(
    scores: np.ndarray,
    prefix: str,
    output_dir: Path,
) -> dict[str, float]:
    pearson = safe_corrcoef(scores, "pearson")
    spearman = safe_corrcoef(scores, "spearman")
    save_matrix(pearson, output_dir / f"{prefix}_score_pearson.csv")
    save_matrix(spearman, output_dir / f"{prefix}_score_spearman.csv")
    return {
        "mean_abs_score_pearson_offdiag": offdiag_mean_abs(pearson),
        "mean_abs_score_spearman_offdiag": offdiag_mean_abs(spearman),
    }


def factor_label_correlations(
    scores: np.ndarray,
    labels: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for index, factor in enumerate(FACTORS):
        pearson = np.corrcoef(scores[:, index], labels)[0, 1]
        spearman = spearmanr(scores[:, index], labels).statistic
        rows.append(
            {
                "factor": factor,
                "pearson": float(pearson) if np.isfinite(pearson) else 0.0,
                "spearman": float(spearman) if np.isfinite(spearman) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def save_factor_label_correlation_outputs(
    scores: np.ndarray,
    labels: np.ndarray,
    prefix: str,
    output_dir: Path,
) -> dict[str, float]:
    frame = factor_label_correlations(scores, labels)
    frame[["factor", "pearson"]].to_csv(
        output_dir / f"{prefix}_factor_label_pearson.csv",
        index=False,
    )
    frame[["factor", "spearman"]].to_csv(
        output_dir / f"{prefix}_factor_label_spearman.csv",
        index=False,
    )
    return {
        "mean_abs_factor_label_pearson": float(frame["pearson"].abs().mean()),
        "mean_abs_factor_label_spearman": float(frame["spearman"].abs().mean()),
    }


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    accelerator = Accelerator(mixed_precision=args.mixed_precision)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir / "tokenizer", trust_remote_code=True)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32}[args.mixed_precision]
    model = SAFRStage1Model(
        args.base_model,
        tokenizer,
        torch_dtype=dtype,
        use_lora=True,
        load_in_4bit=args.load_in_4bit,
        adapter_path=args.model_dir / "backbone_adapter",
        device_map=None,
    )
    model.initialize_semantic_queries()
    model.load_task_state_dict(
        torch.load(
            args.model_dir / "stage1_task_heads.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    model = accelerator.prepare(
        model,
        device_placement=[False] if args.load_in_4bit else None,
    )

    train = infer_split(
        "train",
        model,
        tokenizer,
        args.data_dir,
        args.dataset_filter,
        accelerator,
        args.max_length,
        args.batch_size,
        args.num_workers,
        args.max_train_samples,
    )
    validation = infer_split(
        "validation",
        model,
        tokenizer,
        args.data_dir,
        args.dataset_filter,
        accelerator,
        args.max_length,
        args.batch_size,
        args.num_workers,
        args.max_validation_samples,
    )
    test = infer_split(
        "test",
        model,
        tokenizer,
        args.data_dir,
        args.dataset_filter,
        accelerator,
        args.max_length,
        args.batch_size,
        args.num_workers,
        args.max_test_samples,
    )

    if accelerator.is_main_process:
        pd.DataFrame(train["rows"]).to_csv(args.output_dir / "train_factor_scores.csv", index=False)
        pd.DataFrame(validation["rows"]).to_csv(
            args.output_dir / "validation_factor_scores.csv",
            index=False,
        )
        pd.DataFrame(test["rows"]).to_csv(args.output_dir / "test_factor_scores.csv", index=False)

        metrics = {
            "dataset": args.dataset_filter,
            "train_samples": int(len(train["labels"])),
            "validation_samples": int(len(validation["labels"])),
            "test_samples": int(len(test["labels"])),
            "target_prediction": {
                "proxy_lr": fit_and_evaluate(
                    train["proxy"],
                    train["labels"],
                    test["proxy"],
                    test["labels"],
                    args.seed,
                    validation["proxy"],
                    validation["labels"],
                ),
                "stage1_lr": fit_and_evaluate(
                    train["stage1"],
                    train["labels"],
                    test["stage1"],
                    test["labels"],
                    args.seed,
                    validation["stage1"],
                    validation["labels"],
                ),
            },
        }
        train_sample_ids = [row["sample_id"] for row in train["rows"]]
        validation_sample_ids = [row["sample_id"] for row in validation["rows"]]
        test_sample_ids = [row["sample_id"] for row in test["rows"]]
        prompt_validation_probabilities = None
        prompt_test_probabilities = None
        if args.prompt_scores_dir is not None:
            prompt_train = load_prompt_features(args.prompt_scores_dir, "train", train_sample_ids)
            prompt_validation = load_prompt_features(
                args.prompt_scores_dir,
                "validation",
                validation_sample_ids,
            )
            prompt_test = load_prompt_features(args.prompt_scores_dir, "test", test_sample_ids)
            metrics["target_prediction"]["prompt_only_lr"] = fit_and_evaluate(
                prompt_train,
                train["labels"],
                prompt_test,
                test["labels"],
                args.seed,
                prompt_validation,
                validation["labels"],
            )
            prompt_validation_probabilities = fit_probabilities(
                prompt_train,
                train["labels"],
                prompt_validation,
                args.seed,
            )
            prompt_test_probabilities = fit_probabilities(
                prompt_train,
                train["labels"],
                prompt_test,
                args.seed,
            )
        proxy_probabilities = fit_probabilities(
            train["proxy"],
            train["labels"],
            test["proxy"],
            args.seed,
        )
        proxy_validation_probabilities = fit_probabilities(
            train["proxy"],
            train["labels"],
            validation["proxy"],
            args.seed,
        )
        stage1_probabilities = fit_probabilities(
            train["stage1"],
            train["labels"],
            test["stage1"],
            args.seed,
        )
        stage1_validation_probabilities = fit_probabilities(
            train["stage1"],
            train["labels"],
            validation["stage1"],
            args.seed,
        )
        validation_prediction_frame = pd.DataFrame(validation["rows"])
        validation_prediction_frame["proxy_lr_probability"] = proxy_validation_probabilities
        validation_prediction_frame["stage1_lr_probability"] = stage1_validation_probabilities
        if prompt_validation_probabilities is not None:
            validation_prediction_frame["prompt_only_lr_probability"] = (
                prompt_validation_probabilities
            )
        validation_prediction_frame.to_csv(
            args.output_dir / "validation_lr_predictions.csv",
            index=False,
        )
        prediction_frame = pd.DataFrame(test["rows"])
        prediction_frame["proxy_lr_probability"] = proxy_probabilities
        prediction_frame["stage1_lr_probability"] = stage1_probabilities
        if prompt_test_probabilities is not None:
            prediction_frame["prompt_only_lr_probability"] = prompt_test_probabilities
        prediction_frame["proxy_lr_prediction_at_0.5"] = (proxy_probabilities >= 0.5).astype(int)
        prediction_frame["stage1_lr_prediction_at_0.5"] = (stage1_probabilities >= 0.5).astype(int)
        proxy_threshold = metrics["target_prediction"]["proxy_lr"][
            "validation_threshold_selection"
        ]["threshold"]
        stage1_threshold = metrics["target_prediction"]["stage1_lr"][
            "validation_threshold_selection"
        ]["threshold"]
        prediction_frame["proxy_lr_prediction_at_validation_threshold"] = (
            proxy_probabilities >= proxy_threshold
        ).astype(int)
        prediction_frame["stage1_lr_prediction_at_validation_threshold"] = (
            stage1_probabilities >= stage1_threshold
        ).astype(int)
        if prompt_test_probabilities is not None:
            prediction_frame["prompt_only_lr_prediction_at_0.5"] = (
                prompt_test_probabilities >= 0.5
            ).astype(int)
            prompt_threshold = metrics["target_prediction"]["prompt_only_lr"][
                "validation_threshold_selection"
            ]["threshold"]
            prediction_frame["prompt_only_lr_prediction_at_validation_threshold"] = (
                prompt_test_probabilities >= prompt_threshold
            ).astype(int)
        prediction_frame.to_csv(args.output_dir / "test_lr_predictions.csv", index=False)

        proxy_disentanglement = save_score_correlation_outputs(
            test["proxy"],
            "proxy",
            args.output_dir,
        )
        proxy_label_correlation = save_factor_label_correlation_outputs(
            test["proxy"],
            test["labels"],
            "proxy",
            args.output_dir,
        )
        stage1_disentanglement = save_score_correlation_outputs(
            test["stage1"],
            "stage1",
            args.output_dir,
        )
        stage1_label_correlation = save_factor_label_correlation_outputs(
            test["stage1"],
            test["labels"],
            "stage1",
            args.output_dir,
        )
        if args.prompt_scores_dir is not None:
            prompt_disentanglement = save_score_correlation_outputs(
                prompt_test,
                "prompt_only",
                args.output_dir,
            )
            prompt_label_correlation = save_factor_label_correlation_outputs(
                prompt_test,
                test["labels"],
                "prompt_only",
                args.output_dir,
            )
        else:
            prompt_disentanglement = None
            prompt_label_correlation = None
        state_cosine = np.nanmean(test["state_cosine"], axis=0)
        attention_cosine = np.nanmean(test["attention_cosine"], axis=0)
        save_matrix(state_cosine, args.output_dir / "stage1_state_cosine.csv")
        save_matrix(attention_cosine, args.output_dir / "stage1_attention_cosine.csv")

        metrics["proxy_disentanglement"] = proxy_disentanglement
        metrics["proxy_factor_label_correlation"] = proxy_label_correlation
        if prompt_disentanglement is not None:
            metrics["prompt_only_disentanglement"] = prompt_disentanglement
        if prompt_label_correlation is not None:
            metrics["prompt_only_factor_label_correlation"] = prompt_label_correlation
        metrics["stage1_disentanglement"] = {
            **stage1_disentanglement,
            "mean_state_cosine_offdiag": offdiag_mean_abs(state_cosine),
            "mean_attention_cosine_offdiag": offdiag_mean_abs(attention_cosine),
        }
        metrics["stage1_factor_label_correlation"] = stage1_label_correlation
        metrics["disentanglement"] = metrics["stage1_disentanglement"]
        (args.output_dir / "factor_eval_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logging.info("Saved factor evaluation to %s", args.output_dir)


if __name__ == "__main__":
    main()
