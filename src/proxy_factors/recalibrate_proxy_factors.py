from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


@dataclass(frozen=True)
class CalibrationGroup:
    name: str
    reference_path: Path
    target_paths: tuple[Path, ...]
    history_path: Path
    user_column: str
    item_column: str
    rating_column: str
    timestamp_column: str
    mapping_path: Path
    user_embedding_path: Path
    item_embedding_path: Path


def sigmoid(values: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.clip(values / max(temperature, 1e-8), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-scaled))


def load_embeddings(
    group: CalibrationGroup,
) -> tuple[dict[str, int], dict[str, int], np.ndarray, np.ndarray]:
    mapping = json.loads(group.mapping_path.read_text(encoding="utf-8"))
    user_to_idx = {str(key): int(value) for key, value in mapping["user_to_idx"].items()}
    item_to_idx = {str(key): int(value) for key, value in mapping["item_to_idx"].items()}
    user_emb = np.load(group.user_embedding_path).astype(np.float32)
    item_emb = np.load(group.item_embedding_path).astype(np.float32)
    return user_to_idx, item_to_idx, user_emb, item_emb


def fit_interaction_bounds(
    group: CalibrationGroup,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    user_emb: np.ndarray,
    item_emb: np.ndarray,
    lower_quantile: float,
    upper_quantile: float,
    chunksize: int,
) -> dict[str, dict[str, float]]:
    difference_parts: list[np.ndarray] = []
    relevance_parts: list[np.ndarray] = []
    reader = pd.read_csv(
        group.reference_path,
        usecols=[group.user_column, group.item_column, "proxy_difference"],
        chunksize=chunksize,
    )
    for chunk in tqdm(reader, desc=f"fitting interaction quantiles from {group.reference_path.name}"):
        difference = pd.to_numeric(chunk["proxy_difference"], errors="coerce").to_numpy(dtype=np.float64)
        finite_difference = difference[np.isfinite(difference)]
        if len(finite_difference):
            difference_parts.append(finite_difference)

        user_idx = chunk[group.user_column].astype(str).map(user_to_idx)
        item_idx = chunk[group.item_column].astype(str).map(item_to_idx)
        valid = user_idx.notna() & item_idx.notna()
        if valid.any():
            users = user_idx[valid].to_numpy(dtype=np.int64)
            items = item_idx[valid].to_numpy(dtype=np.int64)
            relevance_parts.append(
                np.sum(user_emb[users] * item_emb[items], axis=1).astype(np.float64)
            )

    bounds = {}
    for column, parts in [
        ("proxy_difference", difference_parts),
        ("proxy_relevance", relevance_parts),
    ]:
        if not parts:
            bounds[column] = {"lower": 0.0, "upper": 1.0}
            continue
        lower, upper = np.quantile(np.concatenate(parts), [lower_quantile, upper_quantile])
        bounds[column] = {"lower": float(lower), "upper": float(upper)}
    return bounds


def fit_item_calibration(
    group: CalibrationGroup,
    lower_quantile: float,
    upper_quantile: float,
    chunksize: int,
) -> tuple[dict[str, dict[str, float]], dict[str, tuple[float, float, float]]]:
    counts: dict[str, int] = {}
    first_timestamps: dict[str, float] = {}
    rating_sums: dict[str, float] = {}
    rating_counts: dict[str, int] = {}
    reader = pd.read_csv(
        group.history_path,
        usecols=[group.item_column, group.rating_column, group.timestamp_column],
        chunksize=chunksize,
    )
    for chunk in tqdm(reader, desc=f"collecting item statistics from {group.history_path.name}"):
        chunk = chunk.dropna(subset=[group.item_column, group.timestamp_column, group.rating_column]).copy()
        chunk[group.item_column] = chunk[group.item_column].astype(str)
        chunk[group.timestamp_column] = pd.to_numeric(chunk[group.timestamp_column], errors="coerce")
        chunk[group.rating_column] = pd.to_numeric(chunk[group.rating_column], errors="coerce")
        chunk = chunk.dropna(subset=[group.timestamp_column, group.rating_column])
        chunk_stats = chunk.groupby(group.item_column).agg(
            interaction_count=(group.item_column, "size"),
            first_timestamp=(group.timestamp_column, "min"),
            rating_sum=(group.rating_column, "sum"),
            rating_count=(group.rating_column, "count"),
        )
        for item_id, row in chunk_stats.iterrows():
            counts[item_id] = counts.get(item_id, 0) + int(row["interaction_count"])
            first_timestamps[item_id] = min(
                first_timestamps.get(item_id, float("inf")),
                float(row["first_timestamp"]),
            )
            rating_sums[item_id] = rating_sums.get(item_id, 0.0) + float(row["rating_sum"])
            rating_counts[item_id] = rating_counts.get(item_id, 0) + int(row["rating_count"])

    item_ids = sorted(counts)
    novelty_raw = np.asarray([first_timestamps[item_id] for item_id in item_ids], dtype=np.float64)
    unpopularity_raw = -np.asarray([counts[item_id] for item_id in item_ids], dtype=np.float64)
    quality_raw = np.asarray(
        [rating_sums[item_id] / rating_counts[item_id] for item_id in item_ids],
        dtype=np.float64,
    )
    novelty_lower, novelty_upper = np.quantile(novelty_raw, [lower_quantile, upper_quantile])
    unpop_lower, unpop_upper = np.quantile(unpopularity_raw, [lower_quantile, upper_quantile])
    quality_lower, quality_upper = np.quantile(quality_raw, [lower_quantile, upper_quantile])
    bounds = {
        "proxy_novelty": {"lower": float(novelty_lower), "upper": float(novelty_upper)},
        "proxy_unpopularity": {"lower": float(unpop_lower), "upper": float(unpop_upper)},
        "proxy_quality": {"lower": float(quality_lower), "upper": float(quality_upper)},
    }
    item_values = {
        item_id: (
            first_timestamps[item_id],
            -float(counts[item_id]),
            rating_sums[item_id] / rating_counts[item_id],
        )
        for item_id in item_ids
    }
    return bounds, item_values


def robust_minmax(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    finite = np.isfinite(values)
    result = np.full(len(values), 0.5, dtype=np.float64)
    if upper - lower < 1e-12:
        return result
    result[finite] = np.clip((values[finite] - lower) / (upper - lower), 0.0, 1.0)
    return result


def recalibrate_file(
    input_path: Path,
    bounds: dict[str, dict[str, float]],
    item_values: dict[str, tuple[float, float, float]],
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    user_emb: np.ndarray,
    item_emb: np.ndarray,
    user_column: str,
    item_column: str,
    diversity_temperature: float,
    chunksize: int,
    in_place: bool,
    suffix: str,
    calibration_reference: Path,
    lower_quantile: float,
    upper_quantile: float,
) -> Path:
    output_path = input_path if in_place else input_path.with_name(f"{input_path.stem}{suffix}{input_path.suffix}")
    temp_path = output_path.with_name(f".{output_path.name}.tmp")
    if temp_path.exists():
        temp_path.unlink()
    novelty_by_item = {item_id: values[0] for item_id, values in item_values.items()}
    unpopularity_by_item = {item_id: values[1] for item_id, values in item_values.items()}
    quality_by_item = {item_id: values[2] for item_id, values in item_values.items()}

    reader = pd.read_csv(input_path, chunksize=chunksize)
    for chunk_index, chunk in enumerate(tqdm(reader, desc=f"recalibrating {input_path.name}")):
        raw_gain = pd.to_numeric(chunk["proxy_diversity_gain_raw"], errors="coerce").to_numpy(dtype=np.float64)
        diversity = sigmoid(raw_gain, diversity_temperature)
        diversity[~np.isfinite(raw_gain)] = 0.5
        chunk["proxy_diversity"] = diversity
        chunk["proxy_diversity_temperature"] = diversity_temperature

        difference = pd.to_numeric(chunk["proxy_difference"], errors="coerce").to_numpy(dtype=np.float64)
        difference_bounds = bounds["proxy_difference"]
        chunk["proxy_difference"] = robust_minmax(
            difference,
            difference_bounds["lower"],
            difference_bounds["upper"],
        )

        user_idx = chunk[user_column].astype(str).map(user_to_idx)
        item_ids = chunk[item_column].astype(str)
        item_idx = item_ids.map(item_to_idx)
        relevance_raw = np.full(len(chunk), np.nan, dtype=np.float64)
        valid_relevance = user_idx.notna() & item_idx.notna()
        if valid_relevance.any():
            users = user_idx[valid_relevance].to_numpy(dtype=np.int64)
            items = item_idx[valid_relevance].to_numpy(dtype=np.int64)
            relevance_raw[valid_relevance.to_numpy()] = np.sum(
                user_emb[users] * item_emb[items],
                axis=1,
            )
        relevance_bounds = bounds["proxy_relevance"]
        chunk["proxy_relevance"] = robust_minmax(
            relevance_raw,
            relevance_bounds["lower"],
            relevance_bounds["upper"],
        )

        novelty_raw = item_ids.map(novelty_by_item).to_numpy(dtype=np.float64)
        unpopularity_raw = item_ids.map(unpopularity_by_item).to_numpy(dtype=np.float64)
        quality_raw = item_ids.map(quality_by_item).to_numpy(dtype=np.float64)
        novelty_bounds = bounds["proxy_novelty"]
        unpopularity_bounds = bounds["proxy_unpopularity"]
        quality_bounds = bounds["proxy_quality"]
        novelty = robust_minmax(
            novelty_raw,
            novelty_bounds["lower"],
            novelty_bounds["upper"],
        )
        unpopularity = robust_minmax(
            unpopularity_raw,
            unpopularity_bounds["lower"],
            unpopularity_bounds["upper"],
        )
        quality = robust_minmax(
            quality_raw,
            quality_bounds["lower"],
            quality_bounds["upper"],
        )
        novelty[~np.isfinite(novelty_raw)] = 1.0
        unpopularity[~np.isfinite(unpopularity_raw)] = 1.0
        quality[~np.isfinite(quality_raw)] = 0.5
        chunk["proxy_novelty"] = novelty
        chunk["proxy_unpopularity"] = unpopularity
        chunk["proxy_quality"] = quality

        chunk.to_csv(
            temp_path,
            index=False,
            mode="w" if chunk_index == 0 else "a",
            header=chunk_index == 0,
        )

    os.replace(temp_path, output_path)
    source_meta_path = input_path.with_suffix(".meta.json")
    meta_path = output_path.with_suffix(".meta.json")
    meta = {}
    if source_meta_path.exists():
        meta = json.loads(source_meta_path.read_text(encoding="utf-8"))
    meta.update(
        {
            "output_path": str(output_path),
            "diversity_temperature": diversity_temperature,
            "calibration": {
                "method": "robust_minmax",
                "reference_path": str(calibration_reference),
                "lower_quantile": lower_quantile,
                "upper_quantile": upper_quantile,
                "bounds": bounds,
                "novelty_basis": "unique-item first observed timestamp",
                "unpopularity_basis": "negative unique-item interaction count",
                "quality_basis": "unique-item mean rating",
                "relevance_basis": "LightGCN user-item embedding dot product",
            },
        }
    )
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def build_groups(input_dir: Path, data_root: Path) -> list[CalibrationGroup]:
    ser_training = input_dir / "serendipity2018_training_proxy_factors.csv"
    ser_answers = input_dir / "serendipity2018_answers_proxy_factors.csv"
    books = input_dir / "SerenLens_Books_proxy_factors.csv"
    movies = input_dir / "SerenLens_Movies_proxy_factors.csv"
    return [
        CalibrationGroup(
            "serendipity2018",
            ser_training,
            (ser_training, ser_answers),
            data_root / "serendipity-sac2018" / "training.csv",
            "userId",
            "movieId",
            "rating",
            "timestamp",
            input_dir / "lightgcn" / "serendipity2018" / "serendipity2018_mapping.json",
            input_dir / "lightgcn" / "serendipity2018" / "serendipity2018_emb_user.npy",
            input_dir / "lightgcn" / "serendipity2018" / "serendipity2018_emb_item.npy",
        ),
        CalibrationGroup(
            "SerenLens_Books",
            books,
            (books,),
            data_root / "SerenLens" / "SerenLens_Books.csv",
            "user_id",
            "item_id",
            "rating",
            "timestamp",
            input_dir / "lightgcn" / "SerenLens_Books" / "SerenLens_Books_mapping.json",
            input_dir / "lightgcn" / "SerenLens_Books" / "SerenLens_Books_emb_user.npy",
            input_dir / "lightgcn" / "SerenLens_Books" / "SerenLens_Books_emb_item.npy",
        ),
        CalibrationGroup(
            "SerenLens_Movies",
            movies,
            (movies,),
            data_root / "SerenLens" / "SerenLens_Movies.csv",
            "user_id",
            "item_id",
            "rating",
            "timestamp",
            input_dir / "lightgcn" / "SerenLens_Movies" / "SerenLens_Movies_mapping.json",
            input_dir / "lightgcn" / "SerenLens_Movies" / "SerenLens_Movies_emb_user.npy",
            input_dir / "lightgcn" / "SerenLens_Movies" / "SerenLens_Movies_emb_item.npy",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Recalibrate existing proxy-factor CSV files without retraining.")
    parser.add_argument("--input_dir", type=Path, default=Path("./outputs/proxy_factors"))
    parser.add_argument("--data_root", type=Path, default=Path("./data"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["serendipity2018", "SerenLens_Books", "SerenLens_Movies"],
        choices=["serendipity2018", "SerenLens_Books", "SerenLens_Movies"],
    )
    parser.add_argument("--diversity_temperature", type=float, default=0.01)
    parser.add_argument("--lower_quantile", type=float, default=0.01)
    parser.add_argument("--upper_quantile", type=float, default=0.99)
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--in_place", action="store_true")
    parser.add_argument("--suffix", default="_calibrated")
    args = parser.parse_args()

    if not 0.0 <= args.lower_quantile < args.upper_quantile <= 1.0:
        raise ValueError("Quantiles must satisfy 0 <= lower < upper <= 1.")

    report = {
        "diversity_temperature": args.diversity_temperature,
        "lower_quantile": args.lower_quantile,
        "upper_quantile": args.upper_quantile,
        "groups": {},
    }
    for group in build_groups(args.input_dir, args.data_root):
        if group.name not in args.datasets:
            continue
        missing = [
            path
            for path in (
                group.reference_path,
                group.history_path,
                group.mapping_path,
                group.user_embedding_path,
                group.item_embedding_path,
                *group.target_paths,
            )
            if not path.exists()
        ]
        if missing:
            raise FileNotFoundError(f"{group.name}: missing files: {missing}")
        user_to_idx, item_to_idx, user_emb, item_emb = load_embeddings(group)
        interaction_bounds = fit_interaction_bounds(
            group,
            user_to_idx,
            item_to_idx,
            user_emb,
            item_emb,
            args.lower_quantile,
            args.upper_quantile,
            args.chunksize,
        )
        item_bounds, item_values = fit_item_calibration(
            group,
            args.lower_quantile,
            args.upper_quantile,
            args.chunksize,
        )
        bounds = {**interaction_bounds, **item_bounds}
        outputs = [
            recalibrate_file(
                path,
                bounds,
                item_values,
                user_to_idx,
                item_to_idx,
                user_emb,
                item_emb,
                group.user_column,
                group.item_column,
                args.diversity_temperature,
                args.chunksize,
                args.in_place,
                args.suffix,
                group.reference_path,
                args.lower_quantile,
                args.upper_quantile,
            )
            for path in dict.fromkeys(group.target_paths)
        ]
        report["groups"][group.name] = {
            "reference_path": str(group.reference_path),
            "history_path": str(group.history_path),
            "bounds": bounds,
            "outputs": [str(path) for path in outputs],
        }

    report_path = args.input_dir / "proxy_factor_calibration.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote calibration report: {report_path}")


if __name__ == "__main__":
    main()
