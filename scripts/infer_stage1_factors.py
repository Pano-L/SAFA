from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.safr_stage1.constants import FACTORS
from src.safr_stage1.data import PointwiseDataset
from src.safr_stage1.factor_eval import FactorInferenceCollator
from src.safr_stage1.model import SAFRStage1Model
from src.safr_stage1.trainer import move_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Infer Stage1/SAFR factor scores for selected pointwise JSONL splits."
    )
    parser.add_argument("--base_model", default="../models/Llama-3-8b")
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--dataset_filter",
        choices=["serendipity2018", "SerenLens_Books", "SerenLens_Movies"],
        required=True,
    )
    parser.add_argument("--splits", nargs="+", default=["validation", "test"])
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_samples_per_split", type=int, default=0)
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="bf16")
    parser.add_argument("--load_in_4bit", action="store_true")
    return parser.parse_args()


def infer_split(
    split: str,
    model: SAFRStage1Model,
    tokenizer: AutoTokenizer,
    data_dir: Path,
    dataset_filter: str,
    accelerator: Accelerator,
    max_length: int,
    batch_size: int,
    num_workers: int,
    max_samples: int,
) -> list[dict[str, Any]]:
    dataset = PointwiseDataset(data_dir / f"{split}.jsonl", dataset_filter=dataset_filter)
    if max_samples > 0:
        dataset.selected_indices = dataset.selected_indices[:max_samples]
        dataset.datasets = dataset.datasets[:max_samples]
        dataset.labels = dataset.labels[:max_samples]
        dataset.sample_ids = dataset.sample_ids[:max_samples]
        dataset.sample_id_to_index = {
            sample_id: line_index
            for sample_id, line_index in zip(dataset.sample_ids, dataset.selected_indices)
        }

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=FactorInferenceCollator(tokenizer, max_length),
        num_workers=num_workers,
    )
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.eval()

    rows: list[dict[str, Any]] = []
    for batch in tqdm(loader, desc=f"inferring {split} SAFR factors"):
        metadata = batch.pop("metadata")
        batch = move_to_device(batch, accelerator.device)
        with torch.no_grad():
            encoding = unwrapped(
                task="encode",
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
        factor_scores = encoding.factor_scores.float().cpu().numpy()
        proxy_scores = batch["proxy_scores"].float().cpu().numpy()
        labels = batch["ser_label"].cpu().numpy()
        for index, meta in enumerate(metadata):
            row = dict(meta)
            row["split"] = split
            row["ser_label"] = int(labels[index])
            for factor_index, factor in enumerate(FACTORS):
                row[f"proxy_{factor}"] = float(proxy_scores[index, factor_index])
                row[f"stage1_{factor}"] = float(factor_scores[index, factor_index])
            rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    missing_inputs = [
        args.data_dir / f"{split}.jsonl"
        for split in args.splits
        if not (args.data_dir / f"{split}.jsonl").exists()
        or (args.data_dir / f"{split}.jsonl").stat().st_size == 0
    ]
    if missing_inputs:
        formatted = "\n".join(f"- {path}" for path in missing_inputs)
        raise FileNotFoundError(
            "Missing or empty factor-inference input JSONL. Generate the shared "
            f"downstream inference inputs before loading the model:\n{formatted}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    accelerator = Accelerator(mixed_precision=args.mixed_precision)

    tokenizer_dir = args.model_dir / "tokenizer"
    adapter_dir = args.model_dir / "backbone_adapter"
    task_head_path = args.model_dir / "stage1_task_heads.pt"
    missing_paths = [
        path
        for path in [tokenizer_dir, adapter_dir, task_head_path]
        if not path.exists()
    ]
    if missing_paths:
        formatted = "\n".join(f"- {path}" for path in missing_paths)
        raise FileNotFoundError(
            "MODEL_DIR does not look like a saved SAFR Stage1 model directory. "
            "Expected tokenizer/, backbone_adapter/, and stage1_task_heads.pt under "
            f"{args.model_dir}.\nMissing:\n{formatted}"
        )

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32}[args.mixed_precision]
    model = SAFRStage1Model(
        args.base_model,
        tokenizer,
        torch_dtype=dtype,
        use_lora=True,
        load_in_4bit=args.load_in_4bit,
        adapter_path=adapter_dir,
        device_map=None,
    )
    model.initialize_semantic_queries()
    model.load_task_state_dict(
        torch.load(
            task_head_path,
            map_location="cpu",
            weights_only=True,
        )
    )
    model = accelerator.prepare(
        model,
        device_placement=[False] if args.load_in_4bit else None,
    )

    for split in args.splits:
        rows = infer_split(
            split=split,
            model=model,
            tokenizer=tokenizer,
            data_dir=args.data_dir,
            dataset_filter=args.dataset_filter,
            accelerator=accelerator,
            max_length=args.max_length,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_samples=args.max_samples_per_split,
        )
        if accelerator.is_main_process:
            pd.DataFrame(rows).to_csv(args.output_dir / f"{split}_factor_scores.csv", index=False)
            logging.info("Saved %s rows for %s", len(rows), split)

    if accelerator.is_main_process:
        manifest = {
            "dataset": args.dataset_filter,
            "splits": args.splits,
            "data_dir": str(args.data_dir),
            "model_dir": str(args.model_dir),
        }
        (args.output_dir / "infer_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
