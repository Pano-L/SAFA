from __future__ import annotations

import argparse
import bisect
import json
import math
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from tqdm import tqdm
except ModuleNotFoundError:
    def tqdm(iterable=None, **_: Any):
        return iterable


FACTORS = [
    "relevance",
    "difference",
    "diversity",
    "novelty",
    "quality",
    "unpopularity",
]
SPLITS = ["train", "validation", "test"]


@dataclass(frozen=True)
class SampleRef:
    sample_id: str
    dataset: str
    user_id: str
    scores: tuple[float, ...]


def load_pointwise_split(path: Path) -> dict[tuple[str, str], list[SampleRef]]:
    if not path.exists() or path.stat().st_size == 0:
        raise ValueError(f"Pointwise file is missing or empty: {path}")
    groups: dict[tuple[str, str], list[SampleRef]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(tqdm(handle, desc=f"loading {path.name}"), start=1):
            record = json.loads(line)
            scores = record["supervision"]["proxy_scores"]
            values = tuple(float(scores[factor]) for factor in FACTORS)
            if not all(np.isfinite(values)):
                raise ValueError(f"{path}:{line_number}: non-finite proxy score")
            sample = SampleRef(
                sample_id=str(record["sample_id"]),
                dataset=str(record["dataset"]),
                user_id=str(record["user_id"]),
                scores=values,
            )
            groups[(sample.dataset, sample.user_id)].append(sample)
    return groups


def sample_pair_margins(
    samples: list[SampleRef],
    factor_index: int,
    rng: np.random.Generator,
    max_samples: int,
) -> list[float]:
    n_samples = len(samples)
    if n_samples < 2:
        return []
    max_unique_pairs = n_samples * (n_samples - 1) // 2
    target = min(max_samples, max_unique_pairs)
    margins: list[float] = []
    seen: set[tuple[int, int]] = set()
    attempts = 0
    while len(margins) < target and attempts < target * 20:
        left, right = rng.choice(n_samples, size=2, replace=False)
        pair = (min(int(left), int(right)), max(int(left), int(right)))
        attempts += 1
        if pair in seen:
            continue
        seen.add(pair)
        margin = abs(samples[pair[0]].scores[factor_index] - samples[pair[1]].scores[factor_index])
        if margin > 0:
            margins.append(float(margin))
    return margins


def fit_thresholds(
    train_groups: dict[tuple[str, str], list[SampleRef]],
    quantile: float,
    min_margin: float,
    max_margin_samples_per_user: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    margins: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {factor: [] for factor in FACTORS}
    )
    for (dataset, _), samples in tqdm(train_groups.items(), desc="fitting pair thresholds"):
        for factor_index, factor in enumerate(FACTORS):
            margins[dataset][factor].extend(
                sample_pair_margins(
                    samples,
                    factor_index,
                    rng,
                    max_margin_samples_per_user,
                )
            )

    thresholds: dict[str, dict[str, float]] = {}
    for dataset, factor_margins in margins.items():
        thresholds[dataset] = {}
        for factor, values in factor_margins.items():
            threshold = float(np.quantile(values, quantile)) if values else min_margin
            thresholds[dataset][factor] = max(min_margin, threshold)
    return thresholds


def generate_user_factor_pairs(
    samples: list[SampleRef],
    factor_index: int,
    threshold: float,
    max_pairs: int,
    rng: np.random.Generator,
) -> list[tuple[SampleRef, SampleRef, float]]:
    ordered = sorted(samples, key=lambda sample: (sample.scores[factor_index], sample.sample_id))
    scores = [sample.scores[factor_index] for sample in ordered]
    eligible: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    # Prefer broad, high-confidence comparisons across the score range.
    for high_index in range(len(ordered) - 1, 0, -1):
        upper = bisect.bisect_right(scores, scores[high_index] - threshold, 0, high_index)
        if upper <= 0:
            continue
        low_candidates = np.arange(upper)
        rng.shuffle(low_candidates)
        for low_index in low_candidates[: min(3, upper)]:
            pair = (int(low_index), high_index)
            if pair not in seen:
                seen.add(pair)
                eligible.append(pair)

    rng.shuffle(eligible)
    selected = eligible[:max_pairs]
    return [
        (
            ordered[high_index],
            ordered[low_index],
            float(scores[high_index] - scores[low_index]),
        )
        for low_index, high_index in selected
    ]


def pair_weight(margin: float, threshold: float, max_weight: float) -> float:
    return float(np.clip(margin / max(threshold, 1e-8), 1.0, max_weight))


def finalize_output(temp_path: Path, output_path: Path) -> None:
    try:
        temp_path.replace(output_path)
    except PermissionError:
        shutil.copyfile(temp_path, output_path)
        try:
            temp_path.unlink()
        except PermissionError:
            pass


def build_split_pairs(
    split: str,
    groups: dict[tuple[str, str], list[SampleRef]],
    thresholds: dict[str, dict[str, float]],
    output_path: Path,
    max_pairs_per_user_factor: int,
    max_pair_weight: float,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    temp_path = output_path.with_name(f".{output_path.name}.tmp")
    statistics: dict[str, Any] = {
        "pairs": 0,
        "direction_positive": 0,
        "direction_negative": 0,
        "by_dataset_factor": defaultdict(int),
        "margins": [],
    }
    with temp_path.open("w", encoding="utf-8") as output:
        for (dataset, user_id), samples in tqdm(groups.items(), desc=f"building {split} pairs"):
            if len(samples) < 2:
                continue
            for factor_index, factor in enumerate(FACTORS):
                threshold = thresholds[dataset][factor]
                pairs = generate_user_factor_pairs(
                    samples,
                    factor_index,
                    threshold,
                    max_pairs_per_user_factor,
                    rng,
                )
                for preferred, rejected, margin in pairs:
                    if rng.random() < 0.5:
                        sample_a, sample_b, direction = preferred, rejected, 1
                        statistics["direction_positive"] += 1
                    else:
                        sample_a, sample_b, direction = rejected, preferred, -1
                        statistics["direction_negative"] += 1
                    record = {
                        "pair_id": (
                            f"{split}:{dataset}:{user_id}:{factor}:"
                            f"{sample_a.sample_id}:{sample_b.sample_id}"
                        ),
                        "split": split,
                        "dataset": dataset,
                        "user_id": user_id,
                        "factor": factor,
                        "factor_index": factor_index,
                        "sample_a_id": sample_a.sample_id,
                        "sample_b_id": sample_b.sample_id,
                        "direction": direction,
                        "proxy_margin": margin,
                        "margin_threshold": threshold,
                        "pair_weight": pair_weight(margin, threshold, max_pair_weight),
                    }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    statistics["pairs"] += 1
                    statistics["by_dataset_factor"][f"{dataset}:{factor}"] += 1
                    statistics["margins"].append(margin)
    finalize_output(temp_path, output_path)

    margins = statistics.pop("margins")
    statistics["by_dataset_factor"] = dict(statistics["by_dataset_factor"])
    statistics["direction_positive_ratio"] = (
        statistics["direction_positive"] / statistics["pairs"]
        if statistics["pairs"]
        else 0.0
    )
    statistics["margin_quantiles"] = (
        {
            str(q): float(value)
            for q, value in zip(
                [0.0, 0.25, 0.5, 0.75, 1.0],
                np.quantile(margins, [0.0, 0.25, 0.5, 0.75, 1.0]),
            )
        }
        if margins
        else {}
    )
    return statistics


def audit_pairs(
    pair_paths: dict[str, Path],
    pointwise_groups: dict[str, dict[tuple[str, str], list[SampleRef]]],
) -> dict[str, Any]:
    sample_split: dict[str, str] = {}
    for split, groups in pointwise_groups.items():
        for samples in groups.values():
            for sample in samples:
                sample_split[sample.sample_id] = split

    pair_ids: set[str] = set()
    audit = {"invalid_references": 0, "cross_split_pairs": 0, "duplicate_pairs": 0}
    for split, path in pair_paths.items():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                pair_id = record["pair_id"]
                if pair_id in pair_ids:
                    audit["duplicate_pairs"] += 1
                pair_ids.add(pair_id)
                a_split = sample_split.get(record["sample_a_id"])
                b_split = sample_split.get(record["sample_b_id"])
                if a_split is None or b_split is None:
                    audit["invalid_references"] += 1
                elif a_split != split or b_split != split:
                    audit["cross_split_pairs"] += 1
    if any(audit.values()):
        raise ValueError(f"Pairwise audit failed: {audit}")
    audit["unique_pairs"] = len(pair_ids)
    return audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build high-confidence Stage1 pairwise datasets.")
    parser.add_argument("--pointwise_dir", type=Path, default=Path("./outputs/stage1_data"))
    parser.add_argument("--output_dir", type=Path, default=Path("./outputs/stage1_data"))
    parser.add_argument("--margin_quantile", type=float, default=0.75)
    parser.add_argument("--min_margin", type=float, default=0.20)
    parser.add_argument("--max_margin_samples_per_user", type=int, default=200)
    parser.add_argument("--max_pairs_per_user_factor", type=int, default=20)
    parser.add_argument("--max_pair_weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.margin_quantile <= 1.0:
        raise ValueError("--margin_quantile must be in [0, 1].")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pointwise_paths = {
        split: args.pointwise_dir / f"{split}.jsonl"
        for split in SPLITS
    }
    groups = {
        split: load_pointwise_split(path)
        for split, path in pointwise_paths.items()
    }
    thresholds = fit_thresholds(
        groups["train"],
        args.margin_quantile,
        args.min_margin,
        args.max_margin_samples_per_user,
        args.seed,
    )
    missing_datasets = {
        dataset
        for split_groups in groups.values()
        for dataset, _ in split_groups
        if dataset not in thresholds
    }
    if missing_datasets:
        raise ValueError(f"No train thresholds for datasets: {sorted(missing_datasets)}")

    pair_paths = {
        split: args.output_dir / f"{split}_pairs.jsonl"
        for split in SPLITS
    }
    split_statistics = {}
    for split_index, split in enumerate(SPLITS):
        split_statistics[split] = build_split_pairs(
            split,
            groups[split],
            thresholds,
            pair_paths[split],
            args.max_pairs_per_user_factor,
            args.max_pair_weight,
            args.seed + split_index,
        )
    audit = audit_pairs(pair_paths, groups)
    manifest = {
        "protocol": {
            "scope": "same dataset, same user, same split",
            "factor_specific": True,
            "threshold_source": "train split only",
            "margin_quantile": args.margin_quantile,
            "minimum_margin": args.min_margin,
            "max_margin_samples_per_user": args.max_margin_samples_per_user,
            "max_pairs_per_user_factor": args.max_pairs_per_user_factor,
            "randomized_a_b_order": True,
            "direction_definition": "1 means factor(a) > factor(b); -1 means factor(b) > factor(a)",
        },
        "thresholds": thresholds,
        "split_statistics": split_statistics,
        "audit": audit,
        "pair_files": {split: str(path) for split, path in pair_paths.items()},
    }
    (args.output_dir / "pairwise_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest["split_statistics"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
