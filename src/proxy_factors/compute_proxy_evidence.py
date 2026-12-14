from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


EVIDENCE_COLUMNS = [
    "user_item_similarity_raw",
    "candidate_to_history_mean_similarity",
    "candidate_to_history_topk_mean_similarity",
    "candidate_to_history_max_similarity",
    "most_similar_history_item_id",
    "history_diversity_before_raw",
    "history_diversity_after_raw",
    "diversity_gain_raw",
    "item_first_observed_timestamp",
    "item_age_at_target_days",
    "item_is_unseen_before_target",
    "user_seen_candidate_before",
    "item_mean_rating_before_target",
    "item_rating_count_before_target",
    "item_rating_std_before_target",
    "item_positive_rating_ratio_before_target",
    "item_interaction_count_before_target",
    "item_unique_user_count_before_target",
    "history_length",
    "user_total_interactions_before_target",
    "cold_user",
    "cold_item",
    "embedding_available",
    "history_embedding_coverage",
]


@dataclass(frozen=True)
class EvidenceSpec:
    name: str
    history_path: Path
    target_path: Path
    output_path: Path
    user_col: str
    item_col: str
    rating_col: str
    timestamp_col: str
    mapping_path: Path
    user_embedding_path: Path
    item_embedding_path: Path
    positive_rating_threshold: float


@dataclass
class EvidenceState:
    user_recent: dict[int, deque[int]]
    user_total: np.ndarray
    item_count: np.ndarray
    item_unique_users: np.ndarray
    item_rating_sum: np.ndarray
    item_rating_sq_sum: np.ndarray
    item_positive_count: np.ndarray
    item_first_timestamp: np.ndarray
    seen_target_pairs: set[tuple[int, int]]


def normalize_rows(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norm, eps)


def timestamp_delta_days(target_timestamp: float, first_timestamp: float) -> float:
    delta = max(float(target_timestamp) - float(first_timestamp), 0.0)
    seconds = delta / 1000.0 if max(abs(target_timestamp), abs(first_timestamp)) > 1e11 else delta
    return seconds / 86400.0


def load_embedding_bundle(
    spec: EvidenceSpec,
) -> tuple[dict[str, int], dict[str, int], list[str], np.ndarray, np.ndarray]:
    mapping = json.loads(spec.mapping_path.read_text(encoding="utf-8"))
    user_to_idx = {str(key): int(value) for key, value in mapping["user_to_idx"].items()}
    item_to_idx = {str(key): int(value) for key, value in mapping["item_to_idx"].items()}
    idx_to_item = [""] * len(item_to_idx)
    for item_id, item_idx in item_to_idx.items():
        idx_to_item[item_idx] = item_id
    user_emb = normalize_rows(np.load(spec.user_embedding_path).astype(np.float32))
    item_emb = normalize_rows(np.load(spec.item_embedding_path).astype(np.float32))
    return user_to_idx, item_to_idx, idx_to_item, user_emb, item_emb


def read_interactions(
    path: Path,
    user_col: str,
    item_col: str,
    rating_col: str,
    timestamp_col: str,
) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=[user_col, item_col, rating_col, timestamp_col])
    frame["_source_row"] = np.arange(len(frame), dtype=np.int64)
    frame[rating_col] = pd.to_numeric(frame[rating_col], errors="coerce")
    frame[timestamp_col] = pd.to_numeric(frame[timestamp_col], errors="coerce")
    frame = frame.dropna(subset=[user_col, item_col, rating_col, timestamp_col]).copy()
    frame[user_col] = frame[user_col].astype(str)
    frame[item_col] = frame[item_col].astype(str)
    return frame


def initialize_state(n_users: int, n_items: int) -> EvidenceState:
    return EvidenceState(
        user_recent=defaultdict(deque),
        user_total=np.zeros(n_users, dtype=np.int64),
        item_count=np.zeros(n_items, dtype=np.int64),
        item_unique_users=np.zeros(n_items, dtype=np.int64),
        item_rating_sum=np.zeros(n_items, dtype=np.float64),
        item_rating_sq_sum=np.zeros(n_items, dtype=np.float64),
        item_positive_count=np.zeros(n_items, dtype=np.int64),
        item_first_timestamp=np.full(n_items, np.nan, dtype=np.float64),
        seen_target_pairs=set(),
    )


def compute_target_evidence(
    user_idx: int,
    item_idx: int,
    target_timestamp: float,
    state: EvidenceState,
    user_emb: np.ndarray,
    item_emb: np.ndarray,
    idx_to_item: list[str],
    recent_k: int,
    topk_similarity: int,
) -> dict[str, object]:
    candidate_emb = item_emb[item_idx]
    user_item_similarity = float(user_emb[user_idx] @ candidate_emb)

    recent = list(state.user_recent.get(user_idx, ()))
    if recent_k > 0:
        recent = recent[-recent_k:]
    history_embedding_coverage = 0.0 if not recent else float(
        sum(0 <= index < len(item_emb) for index in recent) / len(recent)
    )
    history = [index for index in recent if 0 <= index < len(item_emb)]
    similarities = np.asarray([], dtype=np.float64)
    most_similar_item_id: str | None = None
    history_diversity_before = np.nan
    history_diversity_after = np.nan
    diversity_gain = np.nan
    if history:
        history_emb = item_emb[np.asarray(history, dtype=np.int64)]
        similarities = history_emb @ candidate_emb
        max_position = int(np.argmax(similarities))
        most_similar_item_id = idx_to_item[history[max_position]]
        history_similarity_sum = float((history_emb @ history_emb.T).sum())
        history_size = len(history)
        before_mean_similarity = history_similarity_sum / (history_size * history_size)
        after_mean_similarity = (
            history_similarity_sum
            + 2.0 * float(similarities.sum())
            + float(candidate_emb @ candidate_emb)
        ) / ((history_size + 1) * (history_size + 1))
        history_diversity_before = 1.0 - before_mean_similarity
        history_diversity_after = 1.0 - after_mean_similarity
        diversity_gain = history_diversity_after - history_diversity_before

    count = int(state.item_count[item_idx])
    rating_count = count
    mean_rating = float(state.item_rating_sum[item_idx] / count) if count else np.nan
    rating_variance = (
        max(float(state.item_rating_sq_sum[item_idx] / count) - mean_rating * mean_rating, 0.0)
        if count
        else np.nan
    )
    first_timestamp = float(state.item_first_timestamp[item_idx]) if count else np.nan
    return {
        "user_item_similarity_raw": user_item_similarity,
        "candidate_to_history_mean_similarity": float(similarities.mean()) if len(similarities) else np.nan,
        "candidate_to_history_topk_mean_similarity": (
            float(np.sort(similarities)[-min(topk_similarity, len(similarities)) :].mean())
            if len(similarities)
            else np.nan
        ),
        "candidate_to_history_max_similarity": float(similarities.max()) if len(similarities) else np.nan,
        "most_similar_history_item_id": most_similar_item_id,
        "history_diversity_before_raw": history_diversity_before,
        "history_diversity_after_raw": history_diversity_after,
        "diversity_gain_raw": diversity_gain,
        "item_first_observed_timestamp": first_timestamp,
        "item_age_at_target_days": (
            timestamp_delta_days(target_timestamp, first_timestamp) if count else np.nan
        ),
        "item_is_unseen_before_target": count == 0,
        "user_seen_candidate_before": (user_idx, item_idx) in state.seen_target_pairs,
        "item_mean_rating_before_target": mean_rating,
        "item_rating_count_before_target": rating_count,
        "item_rating_std_before_target": float(np.sqrt(rating_variance)) if count else np.nan,
        "item_positive_rating_ratio_before_target": (
            float(state.item_positive_count[item_idx] / count) if count else np.nan
        ),
        "item_interaction_count_before_target": count,
        "item_unique_user_count_before_target": int(state.item_unique_users[item_idx]),
        "history_length": len(history),
        "user_total_interactions_before_target": int(state.user_total[user_idx]),
        "cold_user": state.user_total[user_idx] == 0,
        "cold_item": count == 0,
        "embedding_available": True,
        "history_embedding_coverage": history_embedding_coverage,
    }


def update_state(
    state: EvidenceState,
    user_idx: int,
    item_idx: int,
    rating: float,
    timestamp: float,
    is_first_user_item: bool,
    recent_k: int,
    positive_rating_threshold: float,
    target_pairs: set[tuple[int, int]],
) -> None:
    if state.item_count[item_idx] == 0:
        state.item_first_timestamp[item_idx] = timestamp
    state.item_count[item_idx] += 1
    state.item_rating_sum[item_idx] += rating
    state.item_rating_sq_sum[item_idx] += rating * rating
    state.item_positive_count[item_idx] += int(rating >= positive_rating_threshold)
    if is_first_user_item:
        state.item_unique_users[item_idx] += 1
    state.user_total[user_idx] += 1
    history = state.user_recent[user_idx]
    history.append(item_idx)
    while len(history) > recent_k:
        history.popleft()
    if (user_idx, item_idx) in target_pairs:
        state.seen_target_pairs.add((user_idx, item_idx))


def process_dataset(spec: EvidenceSpec, recent_k: int, topk_similarity: int) -> None:
    print(f"\n=== Proxy evidence: {spec.name} ===", flush=True)
    user_to_idx, item_to_idx, idx_to_item, user_emb, item_emb = load_embedding_bundle(spec)
    print(f"embeddings users={len(user_emb)} items={len(item_emb)}", flush=True)

    history = read_interactions(
        spec.history_path,
        spec.user_col,
        spec.item_col,
        spec.rating_col,
        spec.timestamp_col,
    )
    target = (
        history.copy()
        if spec.target_path.resolve() == spec.history_path.resolve()
        else read_interactions(
            spec.target_path,
            spec.user_col,
            spec.item_col,
            spec.rating_col,
            spec.timestamp_col,
        )
    )
    history["_user_idx"] = history[spec.user_col].map(user_to_idx)
    history["_item_idx"] = history[spec.item_col].map(item_to_idx)
    target["_user_idx"] = target[spec.user_col].map(user_to_idx)
    target["_item_idx"] = target[spec.item_col].map(item_to_idx)
    history = history.dropna(subset=["_user_idx", "_item_idx"]).copy()
    target = target.dropna(subset=["_user_idx", "_item_idx"]).copy()
    history["_user_idx"] = history["_user_idx"].astype(np.int64)
    history["_item_idx"] = history["_item_idx"].astype(np.int64)
    target["_user_idx"] = target["_user_idx"].astype(np.int64)
    target["_item_idx"] = target["_item_idx"].astype(np.int64)

    print(f"sorting history rows={len(history)} and target rows={len(target)}", flush=True)
    history = history.sort_values([spec.timestamp_col, "_source_row"], kind="mergesort").reset_index(drop=True)
    target = target.sort_values([spec.timestamp_col, "_source_row"], kind="mergesort").reset_index(drop=True)
    history["_first_user_item"] = ~history.duplicated(["_user_idx", "_item_idx"], keep="first")

    target_pairs = set(zip(target["_user_idx"].astype(int), target["_item_idx"].astype(int)))
    state = initialize_state(len(user_to_idx), len(item_to_idx))
    evidence_by_source_row: dict[int, dict[str, object]] = {}
    history_position = 0
    history_timestamps = history[spec.timestamp_col].to_numpy(dtype=np.float64)
    history_user_idx = history["_user_idx"].to_numpy(dtype=np.int64)
    history_item_idx = history["_item_idx"].to_numpy(dtype=np.int64)
    history_ratings = history[spec.rating_col].to_numpy(dtype=np.float64)
    history_first_user_item = history["_first_user_item"].to_numpy(dtype=bool)

    target_groups = target.groupby(spec.timestamp_col, sort=True)
    progress = tqdm(total=len(history) + len(target), desc=f"temporal evidence sweep: {spec.name}")
    for timestamp, target_group in target_groups:
        timestamp = float(timestamp)
        start_position = history_position
        while history_position < len(history) and history_timestamps[history_position] < timestamp:
            update_state(
                state,
                int(history_user_idx[history_position]),
                int(history_item_idx[history_position]),
                float(history_ratings[history_position]),
                float(history_timestamps[history_position]),
                bool(history_first_user_item[history_position]),
                recent_k,
                spec.positive_rating_threshold,
                target_pairs,
            )
            history_position += 1
        progress.update(history_position - start_position)

        for row_dict in target_group.to_dict(orient="records"):
            evidence_by_source_row[int(row_dict["_source_row"])] = compute_target_evidence(
                int(row_dict["_user_idx"]),
                int(row_dict["_item_idx"]),
                timestamp,
                state,
                user_emb,
                item_emb,
                idx_to_item,
                recent_k,
                topk_similarity,
            )
        progress.update(len(target_group))
    progress.close()

    evidence = pd.DataFrame.from_dict(evidence_by_source_row, orient="index")
    evidence.index.name = "_source_row"
    evidence = evidence.reset_index().sort_values("_source_row")
    target_keys = target[["_source_row", spec.user_col, spec.item_col, spec.timestamp_col]].copy()
    output = target_keys.merge(evidence, on="_source_row", how="left").sort_values("_source_row")
    output.insert(
        0,
        "sample_id",
        spec.name
        + ":"
        + output[spec.user_col].astype(str)
        + ":"
        + output[spec.item_col].astype(str)
        + ":"
        + output[spec.timestamp_col].astype(str)
        + ":"
        + output["_source_row"].astype(str),
    )
    spec.output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(spec.output_path, index=False)
    meta = {
        "dataset": spec.name,
        "history_path": str(spec.history_path),
        "target_path": str(spec.target_path),
        "output_path": str(spec.output_path),
        "rows": len(output),
        "recent_k": recent_k,
        "topk_similarity": topk_similarity,
        "strict_history_rule": "history timestamp < target timestamp",
        "positive_rating_threshold": spec.positive_rating_threshold,
        "evidence_columns": EVIDENCE_COLUMNS,
    }
    spec.output_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {spec.output_path}", flush=True)


def build_specs(data_root: Path, proxy_dir: Path, output_dir: Path) -> dict[str, EvidenceSpec]:
    ser_root = data_root / "serendipity-sac2018"
    seren_root = data_root / "SerenLens"
    lightgcn_root = proxy_dir / "lightgcn"
    return {
        "serendipity2018": EvidenceSpec(
            "serendipity2018",
            ser_root / "training.csv",
            ser_root / "answers_with_seren_label.csv",
            output_dir / "serendipity2018_answers_proxy_evidence.csv",
            "userId",
            "movieId",
            "rating",
            "timestamp",
            lightgcn_root / "serendipity2018" / "serendipity2018_mapping.json",
            lightgcn_root / "serendipity2018" / "serendipity2018_emb_user.npy",
            lightgcn_root / "serendipity2018" / "serendipity2018_emb_item.npy",
            4.0,
        ),
        "SerenLens_Books": EvidenceSpec(
            "SerenLens_Books",
            seren_root / "SerenLens_Books.csv",
            seren_root / "SerenLens_Books.csv",
            output_dir / "SerenLens_Books_proxy_evidence.csv",
            "user_id",
            "item_id",
            "rating",
            "timestamp",
            lightgcn_root / "SerenLens_Books" / "SerenLens_Books_mapping.json",
            lightgcn_root / "SerenLens_Books" / "SerenLens_Books_emb_user.npy",
            lightgcn_root / "SerenLens_Books" / "SerenLens_Books_emb_item.npy",
            4.0,
        ),
        "SerenLens_Movies": EvidenceSpec(
            "SerenLens_Movies",
            seren_root / "SerenLens_Movies.csv",
            seren_root / "SerenLens_Movies.csv",
            output_dir / "SerenLens_Movies_proxy_evidence.csv",
            "user_id",
            "item_id",
            "rating",
            "timestamp",
            lightgcn_root / "SerenLens_Movies" / "SerenLens_Movies_mapping.json",
            lightgcn_root / "SerenLens_Movies" / "SerenLens_Movies_emb_user.npy",
            lightgcn_root / "SerenLens_Movies" / "SerenLens_Movies_emb_item.npy",
            4.0,
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute time-aware raw proxy evidence for Stage1.")
    parser.add_argument("--data_root", type=Path, default=Path("./data"))
    parser.add_argument("--proxy_dir", type=Path, default=Path("./outputs/proxy_factors"))
    parser.add_argument("--output_dir", type=Path, default=Path("./outputs/proxy_evidence"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["serendipity2018", "SerenLens_Books", "SerenLens_Movies"],
        choices=["serendipity2018", "SerenLens_Books", "SerenLens_Movies"],
    )
    parser.add_argument("--recent_k", type=int, default=20)
    parser.add_argument("--topk_similarity", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.recent_k <= 0:
        raise ValueError("--recent_k must be positive.")
    if args.topk_similarity <= 0:
        raise ValueError("--topk_similarity must be positive.")
    specs = build_specs(args.data_root, args.proxy_dir, args.output_dir)
    for name in args.datasets:
        spec = specs[name]
        required = [
            spec.history_path,
            spec.target_path,
            spec.mapping_path,
            spec.user_embedding_path,
            spec.item_embedding_path,
        ]
        missing = [path for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"{name}: missing required files: {missing}")
        process_dataset(spec, args.recent_k, args.topk_similarity)


if __name__ == "__main__":
    main()
