from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.csv_utils import read_csv_resilient

try:
    from tqdm import tqdm
except ModuleNotFoundError:
    class tqdm:  # type: ignore[no-redef]
        def __init__(self, iterable=None, **_: Any):
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable)

        def update(self, *_: Any) -> None:
            pass

        def close(self) -> None:
            pass


FACTORS = [
    "relevance",
    "difference",
    "diversity",
    "novelty",
    "quality",
    "unpopularity",
]
FACTOR_TOKENS = {
    "relevance": "<|F_REL|>",
    "difference": "<|F_DIFF|>",
    "diversity": "<|F_DIV|>",
    "novelty": "<|F_NOV|>",
    "quality": "<|F_QUAL|>",
    "unpopularity": "<|F_UNPOP|>",
}
LEVEL_NAMES = ["low", "medium-low", "medium", "medium-high", "high"]
LEVEL_VALUES = np.asarray([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float64)
LEVEL_BOUNDARIES = np.asarray([0.2, 0.4, 0.6, 0.8], dtype=np.float64)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    target_path: Path
    history_path: Path
    factor_path: Path
    evidence_path: Path
    user_col: str
    item_col: str
    rating_col: str
    timestamp_col: str
    label_col: str
    metadata_path: Path | None = None


def json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if pd.isna(value):
        return None
    return value


def parse_list(value: Any) -> list[str]:
    if value is None or pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    separator = "|" if "|" in text else ","
    return [part.strip() for part in text.split(separator) if part.strip()]


def stable_file_hash(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    progress = tqdm(
        total=path.stat().st_size,
        unit="B",
        unit_scale=True,
        desc=f"hashing {path.name}",
        leave=False,
    )
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
            progress.update(len(block))
    progress.close()
    return digest.hexdigest()


def score_to_soft_level(score: float, sigma: float) -> list[float]:
    score = float(np.clip(score if np.isfinite(score) else 0.5, 0.0, 1.0))
    probabilities = np.exp(-0.5 * np.square((LEVEL_VALUES - score) / sigma))
    probabilities /= probabilities.sum()
    return probabilities.astype(np.float32).tolist()


def boundary_confidence(score: float) -> float:
    if not np.isfinite(score):
        return 0.2
    distance = float(np.min(np.abs(LEVEL_BOUNDARIES - np.clip(score, 0.0, 1.0))))
    return float(np.clip(0.45 + 2.0 * distance, 0.45, 0.95))


def evidence_confidence(factor: str, row: pd.Series) -> float:
    history_length_value = json_safe(row.get("history_length"))
    coverage_value = json_safe(row.get("history_embedding_coverage"))
    item_count_value = json_safe(row.get("item_interaction_count_before_target"))
    embedding_value = json_safe(row.get("embedding_available"))
    history_length = int(history_length_value or 0)
    coverage = float(coverage_value or 0.0)
    item_count = int(item_count_value or 0)
    embedding_available = bool(embedding_value)
    if factor == "relevance":
        return 1.0 if embedding_available else 0.2
    if factor in {"difference", "diversity"}:
        return float(np.clip(coverage * min(history_length / 5.0, 1.0), 0.2, 1.0))
    if factor == "quality":
        return float(np.clip(math.log1p(item_count) / math.log(21.0), 0.2, 1.0))
    if factor in {"novelty", "unpopularity"}:
        return 0.8 if item_count == 0 else float(np.clip(math.log1p(item_count) / math.log(11.0), 0.4, 1.0))
    return 1.0


def convert_label(dataset: str, value: Any) -> tuple[int | None, float | None]:
    try:
        raw = float(value)
    except (TypeError, ValueError):
        return None, None
    if not np.isfinite(raw):
        return None, None
    if dataset == "serendipity2018":
        return int(raw >= 3.0), raw
    return int(raw >= 1.0), raw


def assign_user_splits(
    frame: pd.DataFrame,
    user_col: str,
    label_col: str,
    seed: int,
) -> dict[str, str]:
    user_stats = frame.groupby(user_col).agg(
        sample_count=(label_col, "size"),
        positive_count=(label_col, "sum"),
    )
    user_stats["has_positive"] = (user_stats["positive_count"] > 0).astype(int)
    activity_rank = user_stats["sample_count"].rank(method="first", pct=True)
    user_stats["activity_bin"] = np.minimum((activity_rank * 5).astype(int), 4)
    user_stats["stratum"] = (
        user_stats["has_positive"].astype(str) + ":" + user_stats["activity_bin"].astype(str)
    )

    rng = np.random.default_rng(seed)
    mapping: dict[str, str] = {}
    for _, group in user_stats.groupby("stratum", sort=True):
        users = group.index.astype(str).to_numpy()
        rng.shuffle(users)
        n_users = len(users)
        n_train = int(math.floor(n_users * 0.8))
        n_validation = int(math.floor(n_users * 0.1))
        if n_users >= 3:
            n_train = max(1, min(n_train, n_users - 2))
            n_validation = max(1, min(n_validation, n_users - n_train - 1))
        for user in users[:n_train]:
            mapping[user] = "train"
        for user in users[n_train : n_train + n_validation]:
            mapping[user] = "validation"
        for user in users[n_train + n_validation :]:
            mapping[user] = "test"
    return mapping


def load_movie_metadata(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    frame = read_csv_resilient(path)
    print(f"loaded movie metadata rows={len(frame)}", flush=True)
    metadata: dict[str, dict[str, Any]] = {}
    for row in frame.to_dict(orient="records"):
        item_id = str(row["movieId"])
        metadata[item_id] = {
            "title": json_safe(row.get("title")),
            "genres": parse_list(row.get("genres")),
            "release_date": json_safe(row.get("releaseDate")),
            "directed_by": parse_list(row.get("directedBy")),
            "starring": parse_list(row.get("starring")),
        }
    return metadata


def read_base_target(spec: DatasetSpec) -> pd.DataFrame:
    frame = pd.read_csv(spec.target_path)
    frame["_source_row"] = np.arange(len(frame), dtype=np.int64)
    frame[spec.timestamp_col] = pd.to_numeric(frame[spec.timestamp_col], errors="coerce")
    frame[spec.rating_col] = pd.to_numeric(frame[spec.rating_col], errors="coerce")
    labels = frame[spec.label_col].map(lambda value: convert_label(spec.name, value))
    frame["serendipity_label"] = labels.map(lambda value: value[0])
    frame["raw_serendipity_label"] = labels.map(lambda value: value[1])
    frame = frame.dropna(
        subset=[
            spec.user_col,
            spec.item_col,
            spec.timestamp_col,
            spec.rating_col,
            "serendipity_label",
        ]
    ).copy()
    frame[spec.user_col] = frame[spec.user_col].astype(str)
    frame[spec.item_col] = frame[spec.item_col].astype(str)
    frame["serendipity_label"] = frame["serendipity_label"].astype(int)
    return frame


def merge_supervision(spec: DatasetSpec, target: pd.DataFrame) -> pd.DataFrame:
    factors = pd.read_csv(
        spec.factor_path,
        usecols=[
            spec.user_col,
            spec.item_col,
            spec.rating_col,
            spec.timestamp_col,
            *[f"proxy_{factor}" for factor in FACTORS],
        ],
    )
    key_columns = [spec.user_col, spec.item_col, spec.rating_col, spec.timestamp_col]
    for frame in [target, factors]:
        frame[spec.user_col] = frame[spec.user_col].astype(str)
        frame[spec.item_col] = frame[spec.item_col].astype(str)
        frame[spec.rating_col] = pd.to_numeric(frame[spec.rating_col], errors="coerce")
        frame[spec.timestamp_col] = pd.to_numeric(frame[spec.timestamp_col], errors="coerce")
        frame["_merge_rank"] = frame.groupby(key_columns, dropna=False).cumcount()
    evidence = pd.read_csv(spec.evidence_path)
    if evidence["_source_row"].duplicated().any():
        raise ValueError(f"{spec.name}: duplicate _source_row in {spec.evidence_path}")
    factor_columns = [f"proxy_{factor}" for factor in FACTORS]
    merged = target.merge(
        factors[[*key_columns, "_merge_rank", *factor_columns]],
        on=[*key_columns, "_merge_rank"],
        how="left",
        validate="one_to_one",
    )
    merged = merged.merge(
        evidence.drop(columns=[spec.user_col, spec.item_col, spec.timestamp_col], errors="ignore"),
        on="_source_row",
        how="left",
        validate="one_to_one",
    )
    missing_factor = merged[factor_columns].isna().any(axis=1)
    missing_evidence = merged["sample_id"].isna()
    if missing_factor.any() or missing_evidence.any():
        raise ValueError(
            f"{spec.name}: merge coverage failure: "
            f"missing_factor_rows={int(missing_factor.sum())}, "
            f"missing_evidence_rows={int(missing_evidence.sum())}"
        )
    return merged


def compact_history_entry(
    dataset: str,
    item_id: str,
    rating: float,
    metadata: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    entry: dict[str, Any] = {"item_id": item_id, "rating": float(rating)}
    if dataset == "serendipity2018":
        item_metadata = metadata.get(item_id, {})
        if item_metadata.get("title"):
            entry["title"] = item_metadata["title"]
        if item_metadata.get("genres"):
            entry["genres"] = item_metadata["genres"]
    return entry


def build_histories(
    spec: DatasetSpec,
    target: pd.DataFrame,
    metadata: dict[str, dict[str, Any]],
    recent_k: int,
    chunksize: int,
) -> dict[int, list[dict[str, Any]]]:
    target_users = set(target[spec.user_col].astype(str))
    target_timestamps = defaultdict(list)
    for row in target[["_source_row", spec.user_col, spec.timestamp_col]].itertuples(index=False):
        target_timestamps[str(row[1])].append((float(row[2]), int(row[0])))

    if spec.history_path.resolve() == spec.target_path.resolve():
        history = pd.read_csv(
            spec.history_path,
            usecols=[spec.user_col, spec.item_col, spec.rating_col, spec.timestamp_col],
        )
    else:
        parts = []
        reader = pd.read_csv(
            spec.history_path,
            usecols=[spec.user_col, spec.item_col, spec.rating_col, spec.timestamp_col],
            chunksize=chunksize,
        )
        for chunk in tqdm(reader, desc=f"filtering histories: {spec.name}"):
            chunk[spec.user_col] = chunk[spec.user_col].astype(str)
            selected = chunk[chunk[spec.user_col].isin(target_users)]
            if len(selected):
                parts.append(selected)
        history = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    history[spec.user_col] = history[spec.user_col].astype(str)
    history[spec.item_col] = history[spec.item_col].astype(str)
    history[spec.rating_col] = pd.to_numeric(history[spec.rating_col], errors="coerce")
    history[spec.timestamp_col] = pd.to_numeric(history[spec.timestamp_col], errors="coerce")
    history = history.dropna(
        subset=[spec.user_col, spec.item_col, spec.rating_col, spec.timestamp_col]
    )
    history = history.sort_values(
        [spec.user_col, spec.timestamp_col],
        kind="mergesort",
    )

    histories: dict[int, list[dict[str, Any]]] = {}
    grouped_history = {user: group for user, group in history.groupby(spec.user_col, sort=False)}
    for user_id, targets in tqdm(target_timestamps.items(), desc=f"building histories: {spec.name}"):
        interactions = grouped_history.get(user_id)
        if interactions is None:
            for _, source_row in targets:
                histories[source_row] = []
            continue
        interaction_rows = interactions[
            [spec.item_col, spec.rating_col, spec.timestamp_col]
        ].to_records(index=False)
        ordered_targets = sorted(targets)
        recent: deque[dict[str, Any]] = deque(maxlen=recent_k)
        position = 0
        for timestamp, source_row in ordered_targets:
            while position < len(interaction_rows) and float(interaction_rows[position][2]) < timestamp:
                item_id = str(interaction_rows[position][0])
                recent.append(
                    compact_history_entry(
                        spec.name,
                        item_id,
                        float(interaction_rows[position][1]),
                        metadata,
                    )
                )
                position += 1
            histories[source_row] = list(recent)
    return histories


def candidate_metadata(
    spec: DatasetSpec,
    row: pd.Series,
    metadata: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    item_id = str(row[spec.item_col])
    result: dict[str, Any] = {"item_id": item_id}
    if spec.name == "serendipity2018":
        result.update(metadata.get(item_id, {}))
    else:
        result["review"] = json_safe(row.get("review"))
        result["review_visible"] = False
    return result


def extract_proxy_evidence(row: pd.Series) -> dict[str, Any]:
    groups = {
        "relevance": [
            "user_item_similarity_raw",
            "candidate_to_history_mean_similarity",
            "candidate_to_history_topk_mean_similarity",
        ],
        "difference": [
            "candidate_to_history_max_similarity",
            "most_similar_history_item_id",
        ],
        "diversity": [
            "history_diversity_before_raw",
            "history_diversity_after_raw",
            "diversity_gain_raw",
        ],
        "novelty": [
            "item_first_observed_timestamp",
            "item_age_at_target_days",
            "item_is_unseen_before_target",
            "user_seen_candidate_before",
        ],
        "quality": [
            "item_mean_rating_before_target",
            "item_rating_count_before_target",
            "item_rating_std_before_target",
            "item_positive_rating_ratio_before_target",
        ],
        "unpopularity": [
            "item_interaction_count_before_target",
            "item_unique_user_count_before_target",
        ],
        "reliability": [
            "history_length",
            "user_total_interactions_before_target",
            "cold_user",
            "cold_item",
            "embedding_available",
            "history_embedding_coverage",
        ],
    }
    return {
        group: {field: json_safe(row.get(field)) for field in fields}
        for group, fields in groups.items()
    }


def render_prompt(
    dataset: str,
    candidate: dict[str, Any],
    history: list[dict[str, Any]],
    evidence: dict[str, Any],
) -> str:
    lines = [
        "Analyze the candidate item using the available user history and objective evidence.",
        f"Dataset: {dataset}",
        "Candidate item:",
    ]
    for key, value in candidate.items():
        if key in {"review", "review_visible"} or value in (None, [], ""):
            continue
        lines.append(f"- {key}: {value}")
    lines.append("User history before the candidate:")
    if not history:
        lines.append("- no prior interaction")
    else:
        for index, item in enumerate(history, start=1):
            parts = [f"item_id={item['item_id']}", f"rating={item['rating']:.2f}"]
            if item.get("title"):
                parts.append(f"title={item['title']}")
            if item.get("genres"):
                parts.append(f"genres={','.join(item['genres'])}")
            lines.append(f"- {index}. " + " | ".join(parts))
    lines.append("Objective proxy evidence:")
    for group, fields in evidence.items():
        visible = [f"{key}={value}" for key, value in fields.items() if value is not None]
        if visible:
            lines.append(f"- {group}: " + "; ".join(visible))
    lines.append("Factor slots:")
    lines.append(" ".join(FACTOR_TOKENS[factor] for factor in FACTORS))
    return "\n".join(lines)


def build_examples(
    spec: DatasetSpec,
    merged: pd.DataFrame,
    histories: dict[int, list[dict[str, Any]]],
    metadata: dict[str, dict[str, Any]],
    split_map: dict[str, str],
    soft_level_sigma: float,
) -> Iterable[dict[str, Any]]:
    for _, row in tqdm(merged.iterrows(), total=len(merged), desc=f"building examples: {spec.name}"):
        proxy_scores = {factor: float(row[f"proxy_{factor}"]) for factor in FACTORS}
        soft_levels = {
            factor: score_to_soft_level(proxy_scores[factor], soft_level_sigma)
            for factor in FACTORS
        }
        confidences = {
            factor: float(
                np.clip(
                    boundary_confidence(proxy_scores[factor]) * evidence_confidence(factor, row),
                    0.2,
                    0.95,
                )
            )
            for factor in FACTORS
        }
        candidate = candidate_metadata(spec, row, metadata)
        history = histories.get(int(row["_source_row"]), [])
        evidence = extract_proxy_evidence(row)
        evidence_availability = {
            group: {field: value is not None for field, value in fields.items()}
            for group, fields in evidence.items()
        }
        yield {
            "sample_id": str(row["sample_id"]),
            "dataset": spec.name,
            "user_id": str(row[spec.user_col]),
            "item_id": str(row[spec.item_col]),
            "timestamp": json_safe(row[spec.timestamp_col]),
            "split": split_map[str(row[spec.user_col])],
            "candidate": candidate,
            "history": history,
            "proxy_evidence": evidence,
            "evidence_availability": evidence_availability,
            "factor_slots": [FACTOR_TOKENS[factor] for factor in FACTORS],
            "prompt": render_prompt(spec.name, candidate, history, evidence),
            "supervision": {
                "proxy_scores": proxy_scores,
                "soft_levels": soft_levels,
                "pointwise_confidence": confidences,
                "serendipity_label": int(row["serendipity_label"]),
                "raw_serendipity_label": float(row["raw_serendipity_label"]),
            },
            "metadata": {
                "source_row": int(row["_source_row"]),
                "target_rating_hidden": True,
                "target_review_hidden": spec.name != "serendipity2018",
            },
        }


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def append_jsonl_by_split(
    paths: dict[str, Path],
    records: Iterable[dict[str, Any]],
) -> dict[str, int]:
    counts = {split: 0 for split in paths}
    handles = {
        split: path.open("a", encoding="utf-8")
        for split, path in paths.items()
    }
    try:
        for record in records:
            split = record["split"]
            handles[split].write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[split] += 1
    finally:
        for handle in handles.values():
            handle.close()
    return counts


def audit_examples(split_paths: dict[str, Path]) -> dict[str, Any]:
    users_by_split: dict[str, set[tuple[str, str]]] = defaultdict(set)
    sample_ids: set[str] = set()
    statistics: dict[str, Any] = {}
    forbidden_prompt_terms = ["proxy_scores", "soft_levels", "serendipity_label"]
    for split, path in split_paths.items():
        count = 0
        positives = 0
        prompt_lengths = []
        leakage_rows = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                count += 1
                positives += int(record["supervision"]["serendipity_label"])
                prompt_lengths.append(len(record["prompt"]))
                users_by_split[split].add((record["dataset"], record["user_id"]))
                if record["sample_id"] in sample_ids:
                    raise ValueError(f"Duplicate sample_id: {record['sample_id']}")
                sample_ids.add(record["sample_id"])
                leakage_rows += int(any(term in record["prompt"] for term in forbidden_prompt_terms))
        statistics[split] = {
            "samples": count,
            "positives": positives,
            "positive_ratio": positives / count if count else 0.0,
            "prompt_char_p50": float(np.median(prompt_lengths)) if prompt_lengths else 0.0,
            "prompt_char_p95": float(np.quantile(prompt_lengths, 0.95)) if prompt_lengths else 0.0,
            "prompt_leakage_rows": leakage_rows,
        }
    for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        overlap = users_by_split[left].intersection(users_by_split[right])
        if overlap:
            raise ValueError(f"User leakage between {left} and {right}: {list(overlap)[:5]}")
    statistics["total_unique_samples"] = len(sample_ids)
    return statistics


def write_sample_index(split_paths: dict[str, Path], output_path: Path) -> int:
    count = 0
    with output_path.open("w", encoding="utf-8") as output:
        for split, path in split_paths.items():
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle):
                    record = json.loads(line)
                    output.write(
                        json.dumps(
                            {
                                "sample_id": record["sample_id"],
                                "split": split,
                                "line_number": line_number,
                                "dataset": record["dataset"],
                                "user_id": record["user_id"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    count += 1
    return count


def build_specs(data_root: Path, proxy_dir: Path, evidence_dir: Path) -> list[DatasetSpec]:
    ser_root = data_root / "serendipity-sac2018"
    seren_root = data_root / "SerenLens"
    return [
        DatasetSpec(
            "serendipity2018",
            ser_root / "answers_with_seren_label.csv",
            ser_root / "training.csv",
            proxy_dir / "serendipity2018_answers_proxy_factors.csv",
            evidence_dir / "serendipity2018_answers_proxy_evidence.csv",
            "userId",
            "movieId",
            "rating",
            "timestamp",
            "seren_label",
            ser_root / "movies.csv",
        ),
        DatasetSpec(
            "SerenLens_Books",
            seren_root / "SerenLens_Books.csv",
            seren_root / "SerenLens_Books.csv",
            proxy_dir / "SerenLens_Books_proxy_factors.csv",
            evidence_dir / "SerenLens_Books_proxy_evidence.csv",
            "user_id",
            "item_id",
            "rating",
            "timestamp",
            "label",
        ),
        DatasetSpec(
            "SerenLens_Movies",
            seren_root / "SerenLens_Movies.csv",
            seren_root / "SerenLens_Movies.csv",
            proxy_dir / "SerenLens_Movies_proxy_factors.csv",
            evidence_dir / "SerenLens_Movies_proxy_evidence.csv",
            "user_id",
            "item_id",
            "rating",
            "timestamp",
            "label",
        ),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage1 pointwise JSONL datasets.")
    parser.add_argument("--data_root", type=Path, default=Path("./data"))
    parser.add_argument("--proxy_dir", type=Path, default=Path("./outputs/proxy_factors"))
    parser.add_argument("--evidence_dir", type=Path, default=Path("./outputs/proxy_evidence"))
    parser.add_argument("--output_dir", type=Path, default=Path("./outputs/stage1_data"))
    parser.add_argument("--recent_k", type=int, default=20)
    parser.add_argument("--soft_level_sigma", type=float, default=0.16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunksize", type=int, default=500_000)
    parser.add_argument(
        "--allow_uncalibrated",
        action="store_true",
        help="Allow proxy CSV files without proxy_factor_calibration.json. Intended only for debugging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calibration_report = args.proxy_dir / "proxy_factor_calibration.json"
    if not calibration_report.exists() and not args.allow_uncalibrated:
        raise FileNotFoundError(
            f"Missing {calibration_report}. Run proxy-factor recalibration before building "
            "the final Stage1 dataset, or pass --allow_uncalibrated for a debug-only build."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    final_split_paths = {
        "train": args.output_dir / "train.jsonl",
        "validation": args.output_dir / "validation.jsonl",
        "test": args.output_dir / "test.jsonl",
    }
    split_paths = {
        split: path.with_name(f".{path.name}.tmp")
        for split, path in final_split_paths.items()
    }
    for path in split_paths.values():
        path.write_text("", encoding="utf-8")
    manifest: dict[str, Any] = {
        "seed": args.seed,
        "split": "user-disjoint stratified 8:1:1",
        "recent_k": args.recent_k,
        "soft_level_sigma": args.soft_level_sigma,
        "level_names": LEVEL_NAMES,
        "level_values": LEVEL_VALUES.tolist(),
        "label_rules": {
            "serendipity2018": "seren_label >= 3.0",
            "SerenLens": "label >= 1.0",
        },
        "proxy_calibration_report": (
            {
                "path": str(calibration_report),
                "sha256": stable_file_hash(calibration_report),
            }
            if calibration_report.exists()
            else None
        ),
        "datasets": {},
    }

    for dataset_index, spec in enumerate(build_specs(args.data_root, args.proxy_dir, args.evidence_dir)):
        required = [spec.target_path, spec.history_path, spec.factor_path, spec.evidence_path]
        if spec.metadata_path is not None:
            required.append(spec.metadata_path)
        missing = [path for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"{spec.name}: missing files: {missing}")

        print(f"\n=== Building pointwise data: {spec.name} ===", flush=True)
        target = read_base_target(spec)
        merged = merge_supervision(spec, target)
        metadata = load_movie_metadata(spec.metadata_path)
        histories = build_histories(spec, merged, metadata, args.recent_k, args.chunksize)
        split_map = assign_user_splits(
            merged,
            spec.user_col,
            "serendipity_label",
            args.seed + dataset_index,
        )
        split_counts = append_jsonl_by_split(
            split_paths,
            build_examples(
                spec, merged, histories, metadata, split_map, args.soft_level_sigma
            ),
        )
        manifest["datasets"][spec.name] = {
            "samples": int(sum(split_counts.values())),
            "split_samples": split_counts,
            "users": int(merged[spec.user_col].nunique()),
            "positive_ratio": float(merged["serendipity_label"].mean()),
            "source_files": {
                str(path): stable_file_hash(path)
                for path in [spec.target_path, spec.factor_path, spec.evidence_path]
            },
        }

    statistics = audit_examples(split_paths)
    (args.output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "data_statistics.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    index_path = args.output_dir / ".sample_index.jsonl.tmp"
    indexed_samples = write_sample_index(split_paths, index_path)
    for split, temp_path in split_paths.items():
        temp_path.replace(final_split_paths[split])
    final_index_path = args.output_dir / "sample_index.jsonl"
    index_path.replace(final_index_path)
    sample_index = {
        "format": "jsonl",
        "path": str(final_index_path),
        "samples": indexed_samples,
        "split_files": {split: str(path) for split, path in final_split_paths.items()},
    }
    (args.output_dir / "sample_index.json").write_text(
        json.dumps(sample_index, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(statistics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
