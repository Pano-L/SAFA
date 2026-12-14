from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import torch
from accelerate import Accelerator
from torch.optim import AdamW
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

from .constants import FACTOR_TOKENS
from .data import PairwiseCollator, PairwiseDataset, PointwiseCollator, PointwiseDataset
from .model import SAFRStage1Model
from .trainer import (
    ScalarTracker,
    evaluate,
    load_training_state,
    move_to_device,
    save_checkpoint,
    save_model_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train six-factor SAFR Stage1.")
    parser.add_argument("--base_model", default="../models/Llama-3-8b")
    parser.add_argument("--data_dir", type=Path, default=Path("./outputs/stage1_data"))
    parser.add_argument("--output_dir", type=Path, default=Path("./outputs/stage1_sft"))
    parser.add_argument(
        "--dataset_filter",
        choices=["serendipity2018", "SerenLens_Books", "SerenLens_Movies"],
        default=None,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--max_train_steps", type=int, default=10000)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--point_batch_size", type=int, default=1)
    parser.add_argument("--pair_batch_size", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--dataset_balance_power", type=float, default=0.5)
    parser.add_argument("--pair_balance_power", type=float, default=0.5)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--max_eval_batches", type=int, default=200)
    parser.add_argument("--early_stopping_patience", type=int, default=5)
    parser.add_argument("--lambda_ser", type=float, default=1.0)
    parser.add_argument("--lambda_point", type=float, default=0.05)
    parser.add_argument("--lambda_pair", type=float, default=0.2)
    parser.add_argument("--lambda_orth", type=float, default=0.02)
    parser.add_argument("--lambda_attn_div", type=float, default=0.01)
    parser.add_argument("--pair_temperature", type=float, default=0.1)
    parser.add_argument("--attn_div_threshold", type=float, default=0.35)
    parser.add_argument("--ser_pos_weight", type=float, default=0.0)
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="bf16")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--resume_from_checkpoint", type=Path, default=None)
    parser.add_argument("--report_to", default="tensorboard")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--experiment_id", default=None)
    parser.add_argument("--stop_after_steps", type=int, default=None,
                        help="Controlled interruption for recovery preflight; keep scheduler horizon unchanged.")
    return parser.parse_args()


def setup_logging(output_dir: Path, is_main_process: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if is_main_process:
        handlers.append(logging.FileHandler(output_dir / "train.log", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def cycle_loader(loader):
    while True:
        yield from loader


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    if args.eval_steps <= 0 or args.save_steps <= 0 or args.logging_steps <= 0:
        raise ValueError("logging_steps, eval_steps, and save_steps must be positive.")
    if args.resume_from_checkpoint and not args.use_lora:
        raise ValueError("Checkpoint resume currently requires --use_lora.")
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to.split(",") if args.report_to else None,
        project_dir=str(args.output_dir),
    )
    setup_logging(args.output_dir, accelerator.is_main_process)
    set_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # A resumed run must retain its actual training recipe and experiment identity.
    if args.resume_from_checkpoint:
        previous = json.loads((args.output_dir / "run_config.json").read_text(encoding="utf-8"))
        for key, value in vars(args).items():
            if key in {"resume_from_checkpoint", "stop_after_steps", "report_to"}:
                continue
            value = str(value) if isinstance(value, Path) else value
            if key in previous and previous[key] != value:
                raise ValueError(f"Resume configuration mismatch: {key}: {previous[key]} != {value}")
        if args.resume_from_checkpoint.resolve().parent != args.output_dir.resolve():
            raise ValueError("Resume checkpoint must belong to this output directory.")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.add_special_tokens(
        {"additional_special_tokens": list(FACTOR_TOKENS.values())}
    )

    paths = {
        split: args.data_dir / f"{split}.jsonl"
        for split in ["train", "validation", "test"]
    }
    pair_paths = {
        split: args.data_dir / f"{split}_pairs.jsonl"
        for split in ["train", "validation", "test"]
    }
    logging.info("Indexing pointwise and pairwise JSONL files")
    train_point = PointwiseDataset(paths["train"], dataset_filter=args.dataset_filter)
    validation_point = PointwiseDataset(paths["validation"], dataset_filter=args.dataset_filter)
    train_pair = PairwiseDataset(
        pair_paths["train"],
        train_point,
        dataset_filter=args.dataset_filter,
    )
    validation_pair = PairwiseDataset(
        pair_paths["validation"],
        validation_point,
        dataset_filter=args.dataset_filter,
    )
    logging.info(
        "samples dataset=%s point=%d/%d pair=%d/%d",
        args.dataset_filter or "all",
        len(train_point),
        len(validation_point),
        len(train_pair),
        len(validation_pair),
    )

    workers = 0 if os.name == "nt" else args.num_workers
    point_collator = PointwiseCollator(tokenizer, args.max_length)
    pair_collator = PairwiseCollator(tokenizer, args.max_length)
    point_sampling_weights = train_point.sampling_weights(args.dataset_balance_power)
    pair_sampling_weights = train_pair.sampling_weights(args.pair_balance_power)
    point_loader = DataLoader(
        train_point,
        batch_size=args.point_batch_size,
        sampler=WeightedRandomSampler(
            point_sampling_weights,
            num_samples=len(train_point),
            replacement=True,
        ),
        collate_fn=point_collator,
        num_workers=workers,
        pin_memory=True,
    )
    pair_loader = DataLoader(
        train_pair,
        batch_size=args.pair_batch_size,
        sampler=WeightedRandomSampler(
            pair_sampling_weights,
            num_samples=len(train_pair),
            replacement=True,
        ),
        collate_fn=pair_collator,
        num_workers=workers,
        pin_memory=True,
    )
    validation_point_loader = DataLoader(
        validation_point,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=point_collator,
        num_workers=workers,
    )
    validation_pair_loader = DataLoader(
        validation_pair,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=pair_collator,
        num_workers=workers,
    )

    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "no": torch.float32,
    }[args.mixed_precision]
    pos_weight = args.ser_pos_weight or train_point.effective_pos_weight(point_sampling_weights)
    adapter_path = None
    if args.resume_from_checkpoint:
        adapter_path = args.resume_from_checkpoint / "backbone_adapter"
        if not adapter_path.exists():
            raise FileNotFoundError(f"Missing adapter checkpoint: {adapter_path}")
    logging.info("Loading model %s; ser_pos_weight=%.4f", args.base_model, pos_weight)
    model = SAFRStage1Model(
        args.base_model,
        tokenizer,
        torch_dtype=dtype,
        attn_div_threshold=args.attn_div_threshold,
        ser_pos_weight=pos_weight,
        use_lora=args.use_lora,
        load_in_4bit=args.load_in_4bit,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        adapter_path=adapter_path,
        device_map=None,
    )
    model.initialize_semantic_queries()
    if args.resume_from_checkpoint:
        task_state_path = args.resume_from_checkpoint / "stage1_task_heads.pt"
        model.load_task_state_dict(
            torch.load(task_state_path, map_location="cpu", weights_only=True)
        )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    logging.info("trainable parameters=%d total parameters=%d ratio=%.6f", trainable, total, trainable / total)

    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = max(len(point_loader), len(pair_loader))
    total_steps = args.max_train_steps or steps_per_epoch * args.num_train_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    prepare_device_placement = (
        [False, True, True, True, True, True, True]
        if args.load_in_4bit
        else None
    )
    (
        model,
        optimizer,
        point_loader,
        pair_loader,
        validation_point_loader,
        validation_pair_loader,
        scheduler,
    ) = accelerator.prepare(
        model,
        optimizer,
        point_loader,
        pair_loader,
        validation_point_loader,
        validation_pair_loader,
        scheduler,
        device_placement=prepare_device_placement,
    )

    config = vars(args).copy()
    for key, value in list(config.items()):
        if isinstance(value, Path):
            config[key] = str(value)
    config.update(
        {
            "ser_pos_weight_resolved": pos_weight,
            "train_point_samples": len(train_point),
            "train_pair_samples": len(train_pair),
            "total_train_steps": total_steps,
            "model_class": f"{type(accelerator.unwrap_model(model)).__module__}.{type(accelerator.unwrap_model(model)).__name__}",
            "quantization_type": "nf4" if args.load_in_4bit else None,
            "double_quantization": bool(args.load_in_4bit),
        }
    )
    if accelerator.is_main_process:
        (args.output_dir / "run_config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    accelerator.init_trackers("safr_stage1", config=config)

    global_step = 0
    best_f1 = -1.0
    best_step = 0
    bad_evaluations = 0
    if args.resume_from_checkpoint:
        state = load_training_state(args.resume_from_checkpoint, optimizer, scheduler)
        global_step = int(state["global_step"])
        best_f1 = float(state.get("best_f1", -1.0))
        bad_evaluations = int(state.get("bad_evaluations", 0))
        best_step = int(state.get("best_step", 0))
        if args.experiment_id is not None and state.get("experiment_id") != args.experiment_id:
            raise ValueError("Checkpoint belongs to a different experiment identity.")
        logging.info("Resumed from %s at step %d", args.resume_from_checkpoint, global_step)

    point_iterator = cycle_loader(point_loader)
    pair_iterator = cycle_loader(pair_loader)
    tracker = ScalarTracker()
    progress = tqdm(
        total=total_steps,
        initial=global_step,
        disable=not accelerator.is_local_main_process,
        desc="Stage1 multitask training",
    )
    model.train()
    initial_step = global_step
    stop_training = False
    early_stopped = bad_evaluations >= args.early_stopping_patience
    stop_training = early_stopped
    last_eval_step = -1
    while global_step < total_steps and not stop_training:
        point_batch = move_to_device(next(point_iterator), accelerator.device)
        pair_batch = move_to_device(next(pair_iterator), accelerator.device)
        with accelerator.accumulate(model):
            if getattr(args, "low_memory_training", False):
                from src.safa_learned_weights.low_memory import training_microstep
                point_losses, total_loss, pair_loss, signed_difference = training_microstep(
                    model, point_batch, pair_batch, accelerator, args)
            else:
                point_output = model(
                    task="pointwise",
                    input_ids=point_batch["input_ids"],
                    attention_mask=point_batch["attention_mask"],
                    soft_levels=point_batch["soft_levels"],
                    factor_confidences=point_batch["factor_confidences"],
                    ser_label=point_batch["ser_label"],
                    **({"proxy_scores": point_batch["regression_targets"]} if "regression_targets" in point_batch else {}),
                    **({"weight_features": point_batch["weight_features"]} if "weight_features" in point_batch else {}),
                )
                point_losses = point_output["losses"]
                pair_output = model(
                    task="pairwise",
                    input_ids_a=pair_batch["input_ids_a"],
                    attention_mask_a=pair_batch["attention_mask_a"],
                    input_ids_b=pair_batch["input_ids_b"],
                    attention_mask_b=pair_batch["attention_mask_b"],
                    factor_index=pair_batch["factor_index"],
                    direction=pair_batch["direction"],
                    pair_weight=pair_batch["pair_weight"],
                    pair_temperature=args.pair_temperature,
                    **({"weight_features": pair_batch["weight_features"]} if "weight_features" in pair_batch else {}),
                )
                pair_loss = pair_output["loss"]
                signed_difference = pair_output["signed_difference"]
                total_loss = (
                    args.lambda_ser * point_losses["ser_loss"]
                    + args.lambda_point * point_losses["point_loss"]
                    + args.lambda_pair * pair_loss
                    + args.lambda_orth * point_losses["orth_loss"]
                    + args.lambda_attn_div * point_losses["attn_div_loss"]
                )
                accelerator.backward(total_loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if accelerator.sync_gradients:
            global_step += 1
            progress.update(1)
            tracker.update(
                {
                    "train/loss": total_loss.detach().float().item(),
                    "train/ser_loss": point_losses["ser_loss"].detach().float().item(),
                    "train/point_loss": point_losses["point_loss"].detach().float().item(),
                    "train/pair_loss": pair_loss.detach().float().item(),
                    "train/orth_loss": point_losses["orth_loss"].detach().float().item(),
                    "train/attn_div_loss": point_losses["attn_div_loss"].detach().float().item(),
                    "train/pair_accuracy": (signed_difference > 0).float().mean().item(),
                    "train/lr": scheduler.get_last_lr()[0],
                }
            )

            if global_step % args.logging_steps == 0:
                metrics = tracker.averages()
                accelerator.log(metrics, step=global_step)
                if accelerator.is_main_process:
                    logging.info("step=%d %s", global_step, json.dumps(metrics))
                tracker = ScalarTracker()

            should_evaluate = global_step % args.eval_steps == 0 or (
                args.dry_run and global_step >= 2
            )
            if should_evaluate:
                last_eval_step = global_step
                metrics = evaluate(
                    model,
                    validation_point_loader,
                    validation_pair_loader,
                    accelerator,
                    max_batches=2 if args.dry_run else args.max_eval_batches,
                    pair_temperature=args.pair_temperature,
                )
                accelerator.log(metrics, step=global_step)
                if accelerator.is_main_process:
                    logging.info("evaluation step=%d %s", global_step, json.dumps(metrics))
                current_f1 = metrics["eval_ser_f1"]
                if current_f1 > best_f1:
                    best_f1 = current_f1
                    best_step = global_step
                    bad_evaluations = 0
                    save_model_artifacts(
                        accelerator,
                        model,
                        tokenizer,
                        args.output_dir / "best_model",
                    )
                    if accelerator.is_main_process:
                        (args.output_dir / "best_metrics.json").write_text(
                            json.dumps(metrics, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                else:
                    bad_evaluations += 1
                if bad_evaluations >= args.early_stopping_patience:
                    logging.info("Early stopping after %d non-improving evaluations", bad_evaluations)
                    stop_training = True
                    early_stopped = True

            controlled_stop = args.stop_after_steps is not None and global_step >= args.stop_after_steps
            if global_step % args.save_steps == 0 or stop_training or controlled_stop:
                save_checkpoint(
                    accelerator,
                    model,
                    optimizer,
                    scheduler,
                    args.output_dir,
                    global_step,
                    {
                        "global_step": global_step,
                        "best_f1": best_f1,
                        "best_step": best_step,
                        "bad_evaluations": bad_evaluations,
                        "experiment_id": args.experiment_id,
                    },
                    args.save_total_limit,
                )
            if controlled_stop or (args.dry_run and global_step >= 2):
                stop_training = True

    progress.close()
    if global_step != last_eval_step:
        metrics = evaluate(
            model,
            validation_point_loader,
            validation_pair_loader,
            accelerator,
            max_batches=2 if args.dry_run else args.max_eval_batches,
            pair_temperature=args.pair_temperature,
        )
        accelerator.log(metrics, step=global_step)
        if accelerator.is_main_process:
            logging.info("final evaluation step=%d %s", global_step, json.dumps(metrics))
        if metrics["eval_ser_f1"] > best_f1:
            best_f1 = metrics["eval_ser_f1"]
            best_step = global_step
            save_model_artifacts(
                accelerator,
                model,
                tokenizer,
                args.output_dir / "best_model",
            )
            if accelerator.is_main_process:
                (args.output_dir / "best_metrics.json").write_text(
                    json.dumps(metrics, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
    save_model_artifacts(
        accelerator,
        model,
        tokenizer,
        args.output_dir / "final_model",
    )
    if accelerator.is_main_process:
        summary_path = args.output_dir / "training_summary.json"
        previous_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        sessions = previous_summary.get("sessions", [])
        sessions.append({"initial_step": initial_step, "final_step": global_step,
                         "seconds": time.perf_counter() - started,
                         "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
                         "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0})
        summary_path.write_text(json.dumps({
            "experiment_id": args.experiment_id, "global_step": global_step,
            "best_step": best_step, "best_validation_auxiliary_f1": best_f1,
            "early_stopped": early_stopped,
            "completed": global_step >= total_steps or early_stopped,
            "training_seconds": sum(s["seconds"] for s in sessions),
            "peak_memory_allocated_bytes": max(s["peak_memory_allocated_bytes"] for s in sessions),
            "peak_memory_reserved_bytes": max(s["peak_memory_reserved_bytes"] for s in sessions),
            "sessions": sessions,
        }, indent=2), encoding="utf-8")
    accelerator.end_training()


if __name__ == "__main__":
    main()
