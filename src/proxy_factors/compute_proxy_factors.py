from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.csv_utils import read_csv_resilient


FACTOR_COLUMNS = [
    "proxy_relevance",
    "proxy_difference",
    "proxy_diversity",
    "proxy_novelty",
    "proxy_quality",
    "proxy_unpopularity",
]


@dataclass
class DatasetSpec:
    name: str
    target_path: Path
    history_path: Path
    output_path: Path
    user_col: str
    item_col: str
    rating_col: str
    timestamp_col: str
    label_col: str | None
    metadata_paths: dict[str, Path]
    output_targets: list[tuple[str, Path]]


@dataclass
class HistoryContext:
    recent_items_by_user: dict[int, np.ndarray]
    item_stats: pd.DataFrame


def sigmoid(x: np.ndarray, temperature: float) -> np.ndarray:
    temperature = max(float(temperature), 1e-8)
    x = np.clip(x / temperature, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def minmax(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    values = values.astype(np.float64, copy=False)
    finite = np.isfinite(values)
    if not finite.any():
        return np.full_like(values, 0.5, dtype=np.float64)
    lo = np.nanmin(values[finite])
    hi = np.nanmax(values[finite])
    if hi - lo < eps:
        out = np.full_like(values, 0.5, dtype=np.float64)
    else:
        out = (values - lo) / (hi - lo)
    out[~finite] = 0.5
    return np.clip(out, 0.0, 1.0)


def robust_minmax(values: np.ndarray, lower_q: float = 0.01, upper_q: float = 0.99) -> np.ndarray:
    values = values.astype(np.float64, copy=False)
    finite = np.isfinite(values)
    if not finite.any():
        return np.full_like(values, 0.5, dtype=np.float64)
    lo, hi = np.quantile(values[finite], [lower_q, upper_q])
    if hi - lo < 1e-12:
        return minmax(values)
    out = (values - lo) / (hi - lo)
    out[~finite] = 0.5
    return np.clip(out, 0.0, 1.0)


def l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norm, eps)


def read_columns(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if columns is None:
        return read_csv_resilient(path)
    return read_csv_resilient(path, usecols=lambda col: col in set(columns))


def standardize_interactions(
    frame: pd.DataFrame,
    user_col: str,
    item_col: str,
    rating_col: str,
    timestamp_col: str,
    label_col: str | None = None,
) -> pd.DataFrame:
    needed = [user_col, item_col, rating_col, timestamp_col]
    if label_col and label_col in frame.columns:
        needed.append(label_col)
    missing = [col for col in needed if col not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing}")
    out = frame[needed].copy()
    out["_source_row"] = out.index
    rename = {
        user_col: "user_id",
        item_col: "item_id",
        rating_col: "rating",
        timestamp_col: "timestamp",
    }
    if label_col and label_col in out.columns:
        rename[label_col] = "seren_label"
    out = out.rename(columns=rename)
    out["rating"] = pd.to_numeric(out["rating"], errors="coerce")
    out["timestamp"] = pd.to_numeric(out["timestamp"], errors="coerce")
    out = out.dropna(subset=["user_id", "item_id", "rating", "timestamp"])
    out["user_id"] = out["user_id"].astype(str)
    out["item_id"] = out["item_id"].astype(str)
    return out


def build_id_maps(history: pd.DataFrame, target: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
    users = pd.Index(pd.concat([history["user_id"], target["user_id"]]).astype(str).unique())
    items = pd.Index(pd.concat([history["item_id"], target["item_id"]]).astype(str).unique())
    return {value: idx for idx, value in enumerate(users)}, {value: idx for idx, value in enumerate(items)}


def build_svd_embeddings(
    history: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    dim: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    from scipy.sparse import coo_matrix
    from sklearn.decomposition import TruncatedSVD

    user_idx = history["user_id"].map(user_to_idx).to_numpy(dtype=np.int64)
    item_idx = history["item_id"].map(item_to_idx).to_numpy(dtype=np.int64)
    rating = history["rating"].to_numpy(dtype=np.float32)
    rating = rating - np.nanmean(rating)
    matrix = coo_matrix(
        (rating, (user_idx, item_idx)),
        shape=(len(user_to_idx), len(item_to_idx)),
        dtype=np.float32,
    ).tocsr()
    n_components = min(dim, max(2, min(matrix.shape) - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    user_emb = svd.fit_transform(matrix).astype(np.float32)
    item_emb = svd.components_.T.astype(np.float32)
    if n_components < dim:
        user_emb = np.pad(user_emb, ((0, 0), (0, dim - n_components)))
        item_emb = np.pad(item_emb, ((0, 0), (0, dim - n_components)))
    return l2_normalize(user_emb), l2_normalize(item_emb)


def build_tag_genome_item_embeddings(
    tag_genome_path: Path,
    item_to_idx: dict[str, int],
    chunksize: int = 1_000_000,
) -> np.ndarray:
    tag_index: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for chunk in tqdm(
        pd.read_csv(tag_genome_path, chunksize=chunksize),
        desc="loading tag genome",
    ):
        chunk["movieId"] = chunk["movieId"].astype(str)
        chunk = chunk[chunk["movieId"].isin(item_to_idx)]
        for tag in chunk["tag"].unique():
            if tag not in tag_index:
                tag_index[str(tag)] = len(tag_index)
        rows.extend(chunk["movieId"].map(item_to_idx).astype(int).tolist())
        cols.extend(chunk["tag"].map(lambda x: tag_index[str(x)]).astype(int).tolist())
        vals.extend(pd.to_numeric(chunk["relevance"], errors="coerce").fillna(0).astype(float).tolist())
    item_emb = np.zeros((len(item_to_idx), len(tag_index)), dtype=np.float32)
    if rows:
        item_emb[np.asarray(rows), np.asarray(cols)] = np.asarray(vals, dtype=np.float32)
    return l2_normalize(item_emb)


def build_user_profiles(
    history: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    item_emb: np.ndarray,
    min_positive_rating: float,
) -> np.ndarray:
    dim = item_emb.shape[1]
    user_emb = np.zeros((len(user_to_idx), dim), dtype=np.float32)
    weights = np.zeros(len(user_to_idx), dtype=np.float32)
    positive = history[history["rating"] >= min_positive_rating]
    if positive.empty:
        positive = history
    for row in tqdm(positive.itertuples(index=False), total=len(positive), desc="building user profiles"):
        u = user_to_idx[row.user_id]
        i = item_to_idx[row.item_id]
        weight = max(float(row.rating), 1.0)
        user_emb[u] += item_emb[i] * weight
        weights[u] += weight
    nonzero = weights > 0
    user_emb[nonzero] /= weights[nonzero, None]
    return l2_normalize(user_emb)


def build_embeddings(
    spec: DatasetSpec,
    history: pd.DataFrame,
    target: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    method: str,
    dim: int,
    seed: int,
    min_positive_rating: float,
) -> tuple[np.ndarray, np.ndarray, str]:
    if method == "auto":
        if (
            "emb_user" in spec.metadata_paths
            and "emb_item" in spec.metadata_paths
            and spec.metadata_paths["emb_user"].exists()
            and spec.metadata_paths["emb_item"].exists()
        ):
            method = "precomputed"
        elif "tag_genome" in spec.metadata_paths and spec.metadata_paths["tag_genome"].exists():
            method = "tag_genome"
        else:
            method = "svd"
    if method == "precomputed":
        if "mapping" in spec.metadata_paths and spec.metadata_paths["mapping"].exists():
            mapping = json.loads(spec.metadata_paths["mapping"].read_text(encoding="utf-8"))
            user_to_idx.clear()
            user_to_idx.update({str(k): int(v) for k, v in mapping["user_to_idx"].items()})
            item_to_idx.clear()
            item_to_idx.update({str(k): int(v) for k, v in mapping["item_to_idx"].items()})
        user_emb = np.load(spec.metadata_paths["emb_user"])
        item_emb = np.load(spec.metadata_paths["emb_item"])
        if user_emb.shape[0] != len(user_to_idx):
            raise ValueError(
                f"{spec.name}: precomputed user embedding rows={user_emb.shape[0]} "
                f"but mapped users={len(user_to_idx)}. Regenerate embeddings with the "
                "same user id remapping used by this script."
            )
        if item_emb.shape[0] != len(item_to_idx):
            raise ValueError(
                f"{spec.name}: precomputed item embedding rows={item_emb.shape[0]} "
                f"but mapped items={len(item_to_idx)}. Regenerate embeddings with the "
                "same item id remapping used by this script."
            )
        return l2_normalize(user_emb.astype(np.float32)), l2_normalize(item_emb.astype(np.float32)), "precomputed"
    if method == "tag_genome":
        item_emb = build_tag_genome_item_embeddings(spec.metadata_paths["tag_genome"], item_to_idx)
        user_emb = build_user_profiles(history, user_to_idx, item_to_idx, item_emb, min_positive_rating)
        return user_emb, item_emb, "tag_genome"
    if method == "svd":
        user_emb, item_emb = build_svd_embeddings(history, user_to_idx, item_to_idx, dim, seed)
        return user_emb, item_emb, "svd"
    raise ValueError(f"Unsupported embedding method: {method}")


def build_history_context(
    history: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    recent_k: int,
) -> HistoryContext:
    keep_count = max(recent_k + 1, 1)
    print(f"sorting {len(history)} history rows by user and timestamp", flush=True)
    hist = history.sort_values(["user_id", "timestamp"], kind="mergesort")
    print(f"selecting the most recent {keep_count} item(s) per user", flush=True)
    recent = hist.groupby("user_id", sort=False, observed=True).tail(keep_count)
    recent = recent.assign(
        _user_idx=recent["user_id"].map(user_to_idx).astype(np.int64),
        _item_idx=recent["item_id"].map(item_to_idx).astype(np.int64),
    )
    recent_items_by_user: dict[int, np.ndarray] = {}
    grouped = recent.groupby("_user_idx", sort=False, observed=True)
    for user_idx, group in tqdm(grouped, total=grouped.ngroups, desc="building recent user histories"):
        recent_items_by_user[int(user_idx)] = group["_item_idx"].to_numpy(dtype=np.int64)

    print("computing global item statistics", flush=True)
    item_stats = history.groupby("item_id", observed=True).agg(
        first_timestamp=("timestamp", "min"),
        count=("item_id", "size"),
        mean_rating=("rating", "mean"),
    )
    print("history context ready", flush=True)
    return HistoryContext(recent_items_by_user=recent_items_by_user, item_stats=item_stats)


def validate_embedding_coverage(
    spec_name: str,
    history: pd.DataFrame,
    target: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
) -> None:
    required_users = set(history["user_id"]).union(target["user_id"])
    required_items = set(history["item_id"]).union(target["item_id"])
    missing_users = required_users.difference(user_to_idx)
    missing_items = required_items.difference(item_to_idx)
    if not missing_users and not missing_items:
        return
    user_examples = sorted(missing_users)[:5]
    item_examples = sorted(missing_items)[:5]
    raise ValueError(
        f"{spec_name}: precomputed embeddings do not cover the full proxy-factor data. "
        f"missing_users={len(missing_users)} examples={user_examples}; "
        f"missing_items={len(missing_items)} examples={item_examples}. "
        "Retrain LightGCN with the current code so ID maps are built from all interactions, "
        "while min_train_rating is used only to select graph-training edges."
    )


def compute_global_dot_bounds(item_emb: np.ndarray, sample_size: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n_items = item_emb.shape[0]
    if n_items <= sample_size:
        sample = np.arange(n_items)
    else:
        sample = rng.choice(n_items, size=sample_size, replace=False)
    block = item_emb[sample]
    sims = block @ item_emb.T
    return float(np.nanmin(sims)), float(np.nanmax(sims))


def mean_sim_matrix_sum(emb: np.ndarray) -> float:
    if emb.size == 0:
        return float("nan")
    sims = emb @ emb.T
    return float(sims.sum())


def compute_scores(
    target: pd.DataFrame,
    history_context: HistoryContext,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    user_emb: np.ndarray,
    item_emb: np.ndarray,
    recent_k: int,
    diversity_temperature: float,
    dot_min: float,
    dot_max: float,
) -> pd.DataFrame:
    item_ids = target["item_id"].astype(str)
    raw_novelty = item_ids.map(history_context.item_stats["first_timestamp"]).to_numpy(dtype=np.float64)
    raw_unpopularity = -item_ids.map(history_context.item_stats["count"]).fillna(0).to_numpy(dtype=np.float64)
    raw_quality = item_ids.map(history_context.item_stats["mean_rating"]).to_numpy(dtype=np.float64)

    target_user_idx = target["user_id"].map(user_to_idx).to_numpy(dtype=np.int64)
    target_item_idx = target["item_id"].map(item_to_idx).to_numpy(dtype=np.int64)
    raw_relevance = np.sum(user_emb[target_user_idx] * item_emb[target_item_idx], axis=1)

    denom = max(dot_max - dot_min, 1e-12)
    raw_difference = np.full(len(target), np.nan, dtype=np.float64)
    diversity_gain = np.full(len(target), np.nan, dtype=np.float64)

    row_groups = pd.Series(np.arange(len(target), dtype=np.int64)).groupby(target_user_idx, sort=False)
    for u_idx, row_positions in tqdm(
        row_groups,
        total=row_groups.ngroups,
        desc="computing history-aware factors by user",
    ):
        positions = row_positions.to_numpy(dtype=np.int64)
        base_hist = history_context.recent_items_by_user.get(int(u_idx))
        if base_hist is None or len(base_hist) == 0:
            continue

        candidate_idx = target_item_idx[positions]
        hist_emb = item_emb[base_hist]
        candidate_emb = item_emb[candidate_idx]
        similarities = candidate_emb @ hist_emb.T

        mask = base_hist[None, :] != candidate_idx[:, None]
        if recent_k > 0:
            excess = np.maximum(mask.sum(axis=1) - recent_k, 0)
            for row, remove_count in enumerate(excess):
                if remove_count:
                    true_positions = np.flatnonzero(mask[row])
                    mask[row, true_positions[: int(remove_count)]] = False

        hist_count = mask.sum(axis=1)
        valid = hist_count > 0
        if not valid.any():
            continue

        masked_sim = np.where(mask, similarities, -np.inf)
        max_sim = masked_sim.max(axis=1)
        raw_difference[positions[valid]] = 1.0 - ((max_sim[valid] - dot_min) / denom)

        mask_float = mask.astype(np.float32)
        hist_gram = hist_emb @ hist_emb.T
        hist_sum = np.einsum("bi,ij,bj->b", mask_float, hist_gram, mask_float, optimize=True)
        cross_sum = np.sum(similarities * mask_float, axis=1)
        self_sim = np.sum(candidate_emb * candidate_emb, axis=1)
        count_float = hist_count.astype(np.float64)
        before_mean = hist_sum / np.maximum(count_float * count_float, 1.0)
        after_mean = (
            hist_sum + 2.0 * cross_sum + self_sim
        ) / np.maximum((count_float + 1.0) * (count_float + 1.0), 1.0)
        diversity_gain[positions[valid]] = (before_mean[valid] - after_mean[valid]) / denom

    out = target.copy()
    out["proxy_relevance"] = minmax(raw_relevance)
    out["proxy_difference"] = np.clip(raw_difference, 0.0, 1.0)
    out["proxy_diversity"] = sigmoid(diversity_gain, diversity_temperature)
    out["proxy_novelty"] = minmax(raw_novelty)
    out["proxy_quality"] = minmax(raw_quality)
    out["proxy_unpopularity"] = minmax(raw_unpopularity)
    for col in FACTOR_COLUMNS:
        out[col] = out[col].fillna(0.5).clip(0.0, 1.0)
    out["proxy_diversity_gain_raw"] = diversity_gain
    return out


def build_serendipity2018_spec(data_root: Path, output_dir: Path) -> DatasetSpec:
    root = data_root / "serendipity-sac2018"
    return DatasetSpec(
        name="serendipity-sac2018",
        target_path=root / "answers_with_seren_label.csv",
        history_path=root / "training.csv",
        output_path=output_dir / "serendipity2018_proxy_factors.csv",
        user_col="userId",
        item_col="movieId",
        rating_col="rating",
        timestamp_col="timestamp",
        label_col="seren_label",
        metadata_paths={
            "movies": root / "movies.csv",
            "tag_genome": root / "tag_genome.csv",
            "mapping": output_dir / "lightgcn" / "serendipity2018" / "serendipity2018_mapping.json",
            "emb_user": output_dir / "lightgcn" / "serendipity2018" / "serendipity2018_emb_user.npy",
            "emb_item": output_dir / "lightgcn" / "serendipity2018" / "serendipity2018_emb_item.npy",
        },
        output_targets=[
            ("answers", root / "answers_with_seren_label.csv"),
            ("training", root / "training.csv"),
        ],
    )


def build_serenlens_specs(data_root: Path, output_dir: Path) -> list[DatasetSpec]:
    root = data_root / "SerenLens"
    return [
        DatasetSpec(
            name="SerenLens_Books",
            target_path=root / "SerenLens_Books.csv",
            history_path=root / "SerenLens_Books.csv",
            output_path=output_dir / "SerenLens_Books_proxy_factors.csv",
            user_col="user_id",
            item_col="item_id",
            rating_col="rating",
            timestamp_col="timestamp",
            label_col="label",
            metadata_paths={
                "mapping": output_dir / "lightgcn" / "SerenLens_Books" / "SerenLens_Books_mapping.json",
                "emb_user": output_dir / "lightgcn" / "SerenLens_Books" / "SerenLens_Books_emb_user.npy",
                "emb_item": output_dir / "lightgcn" / "SerenLens_Books" / "SerenLens_Books_emb_item.npy",
            },
            output_targets=[("full", root / "SerenLens_Books.csv")],
        ),
        DatasetSpec(
            name="SerenLens_Movies",
            target_path=root / "SerenLens_Movies.csv",
            history_path=root / "SerenLens_Movies.csv",
            output_path=output_dir / "SerenLens_Movies_proxy_factors.csv",
            user_col="user_id",
            item_col="item_id",
            rating_col="rating",
            timestamp_col="timestamp",
            label_col="label",
            metadata_paths={
                "mapping": output_dir / "lightgcn" / "SerenLens_Movies" / "SerenLens_Movies_mapping.json",
                "emb_user": output_dir / "lightgcn" / "SerenLens_Movies" / "SerenLens_Movies_emb_user.npy",
                "emb_item": output_dir / "lightgcn" / "SerenLens_Movies" / "SerenLens_Movies_emb_item.npy",
            },
            output_targets=[("full", root / "SerenLens_Movies.csv")],
        ),
    ]


def validate_paths(spec: DatasetSpec) -> None:
    for path in [spec.target_path, spec.history_path]:
        if not path.exists():
            raise FileNotFoundError(f"{spec.name}: missing {path}")


def save_field_report(output_dir: Path) -> None:
    report = {
        "required_base_fields": {
            "user_id": "User identifier. serendipity2018 uses userId; SerenLens uses user_id.",
            "item_id": "Item identifier. serendipity2018 uses movieId; SerenLens uses item_id.",
            "rating": "Explicit rating used for quality and interaction embeddings.",
            "timestamp": "Interaction timestamp used for novelty and chronological history.",
        },
        "optional_label_fields": {
            "serendipity2018": "answers_with_seren_label.csv must contain seren_label.",
            "SerenLens": "SerenLens files use label.",
        },
        "dataset_specific_files": {
            "serendipity2018": [
                "answers_with_seren_label.csv: target user-item rows.",
                "training.csv: user history and item statistics.",
                "tag_genome.csv: optional item content embeddings for auto/tag_genome mode.",
                "movies.csv: metadata only; releaseDate is not required by the replicated formula.",
            ],
            "SerenLens": [
                "SerenLens_Books.csv: target rows and history source.",
                "SerenLens_Movies.csv: target rows and history source.",
                "Optional emb_user_books.npy/emb_item_books.npy and emb_user_movies.npy/emb_item_movies.npy "
                "can be supplied to match the reference paper's embedding-based factor formulas.",
            ],
        },
        "factor_inputs": {
            "proxy_relevance": "user/item embeddings from precomputed LightGCN/ProNE files, SVD, or tag-genome user profiles.",
            "proxy_difference": "item embeddings and the user's recent/history items.",
            "proxy_diversity": "item embeddings and recent K history items; sigmoid-normalized marginal list diversity gain.",
            "proxy_novelty": "first observed item timestamp in the history data.",
            "proxy_quality": "mean item rating in the history data.",
            "proxy_unpopularity": "inverse item interaction count in the history data.",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "proxy_factor_required_fields.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def output_path_for(spec: DatasetSpec, target_name: str) -> Path:
    if spec.name == "serendipity-sac2018":
        return spec.output_path.parent / f"serendipity2018_{target_name}_proxy_factors.csv"
    return spec.output_path


def write_csv_with_progress(frame: pd.DataFrame, output_path: Path, chunk_size: int = 250_000) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(frame) <= chunk_size:
        frame.to_csv(output_path, index=False)
        return
    total_chunks = (len(frame) + chunk_size - 1) // chunk_size
    for chunk_idx, start in enumerate(
        tqdm(range(0, len(frame), chunk_size), total=total_chunks, desc=f"writing {output_path.name}")
    ):
        frame.iloc[start : start + chunk_size].to_csv(
            output_path,
            index=False,
            mode="w" if chunk_idx == 0 else "a",
            header=chunk_idx == 0,
        )


def process_one_target(
    spec: DatasetSpec,
    target_name: str,
    target_path: Path,
    target_raw: pd.DataFrame,
    history_context: HistoryContext,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    user_emb: np.ndarray,
    item_emb: np.ndarray,
    actual_method: str,
    recent_k: int,
    diversity_temperature: float,
    dot_min: float,
    dot_max: float,
) -> Path:
    target = standardize_interactions(
        target_raw,
        spec.user_col,
        spec.item_col,
        spec.rating_col,
        spec.timestamp_col,
        spec.label_col if spec.label_col in target_raw.columns else None,
    )
    scored = compute_scores(
        target,
        history_context,
        user_to_idx,
        item_to_idx,
        user_emb,
        item_emb,
        recent_k,
        diversity_temperature,
        dot_min,
        dot_max,
    )
    raw_out = target_raw.loc[scored["_source_row"].to_numpy()].reset_index(drop=True)
    for col in FACTOR_COLUMNS + ["proxy_diversity_gain_raw"]:
        raw_out[col] = scored[col].to_numpy()
    raw_out["proxy_embedding_method"] = actual_method
    raw_out["proxy_recent_k"] = recent_k
    raw_out["proxy_diversity_temperature"] = diversity_temperature
    output_path = output_path_for(spec, target_name)
    write_csv_with_progress(raw_out, output_path)
    meta = {
        "dataset": spec.name,
        "target_name": target_name,
        "target_path": str(target_path),
        "history_path": str(spec.history_path),
        "output_path": str(output_path),
        "embedding_method": actual_method,
        "recent_k": recent_k,
        "diversity_temperature": diversity_temperature,
        "dot_min": dot_min,
        "dot_max": dot_max,
        "rows": len(scored),
        "factor_columns": FACTOR_COLUMNS,
    }
    output_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def process_dataset(
    spec: DatasetSpec,
    embedding_method: str,
    embedding_dim: int,
    seed: int,
    recent_k: int,
    diversity_temperature: float,
    item_bound_sample_size: int,
    min_positive_rating: float,
) -> None:
    validate_paths(spec)
    print(f"\n=== Processing {spec.name} ===", flush=True)
    print(f"loading history file: {spec.history_path}", flush=True)
    history_raw = read_columns(spec.history_path)
    history = standardize_interactions(
        history_raw,
        spec.user_col,
        spec.item_col,
        spec.rating_col,
        spec.timestamp_col,
        spec.label_col if spec.label_col in history_raw.columns else None,
    )
    print(f"history rows after standardization: {len(history)}", flush=True)
    print("loading target file(s)", flush=True)
    history_resolved = spec.history_path.resolve()
    target_frames = [
        (name, path, history_raw if path.resolve() == history_resolved else read_columns(path))
        for name, path in spec.output_targets
    ]
    print("building target map frame", flush=True)
    extra_target_parts = [
            standardize_interactions(
                frame,
                spec.user_col,
                spec.item_col,
                spec.rating_col,
                spec.timestamp_col,
                spec.label_col if spec.label_col in frame.columns else None,
            )
            for _, path, frame in target_frames
            if path.resolve() != history_resolved
    ]
    target_for_map = (
        pd.concat(extra_target_parts, ignore_index=True)
        if extra_target_parts
        else history.iloc[0:0].copy()
    )
    print("building user/item id maps", flush=True)
    user_to_idx, item_to_idx = build_id_maps(history, target_for_map)
    print(f"mapped users={len(user_to_idx)} items={len(item_to_idx)}", flush=True)
    print(f"loading/building embeddings with method={embedding_method}", flush=True)
    user_emb, item_emb, actual_method = build_embeddings(
        spec,
        history,
        target_for_map,
        user_to_idx,
        item_to_idx,
        embedding_method,
        embedding_dim,
        seed,
        min_positive_rating,
    )
    validate_embedding_coverage(spec.name, history, target_for_map, user_to_idx, item_to_idx)
    print(f"embeddings ready: method={actual_method} user_shape={user_emb.shape} item_shape={item_emb.shape}", flush=True)
    print("estimating item-item dot-product bounds", flush=True)
    dot_min, dot_max = compute_global_dot_bounds(item_emb, item_bound_sample_size, seed)
    print(f"dot bounds: min={dot_min:.6f} max={dot_max:.6f}", flush=True)
    print("building reusable history context", flush=True)
    history_context = build_history_context(history, user_to_idx, item_to_idx, recent_k)
    for target_name, target_path, target_raw in target_frames:
        print(f"computing factors for target={target_name} rows={len(target_raw)}", flush=True)
        output_path = process_one_target(
            spec,
            target_name,
            target_path,
            target_raw,
            history_context,
            user_to_idx,
            item_to_idx,
            user_emb,
            item_emb,
            actual_method,
            recent_k,
            diversity_temperature,
            dot_min,
            dot_max,
        )
        print(f"wrote {output_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute six objective proxy factors.")
    parser.add_argument("--data_root", type=Path, default=Path("./data"))
    parser.add_argument("--output_dir", type=Path, default=Path("./outputs/proxy_factors"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["serendipity2018", "SerenLens_Books", "SerenLens_Movies"],
        choices=["serendipity2018", "SerenLens_Books", "SerenLens_Movies"],
    )
    parser.add_argument("--embedding_method", choices=["auto", "precomputed", "svd", "tag_genome"], default="auto")
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--recent_k", type=int, default=20)
    parser.add_argument("--diversity_temperature", type=float, default=0.1)
    parser.add_argument("--item_bound_sample_size", type=int, default=5000)
    parser.add_argument("--min_positive_rating", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_field_report(args.output_dir)
    specs: list[DatasetSpec] = []
    if "serendipity2018" in args.datasets:
        specs.append(build_serendipity2018_spec(args.data_root, args.output_dir))
    seren_specs = {spec.name: spec for spec in build_serenlens_specs(args.data_root, args.output_dir)}
    for name in ["SerenLens_Books", "SerenLens_Movies"]:
        if name in args.datasets:
            specs.append(seren_specs[name])
    for spec in specs:
        process_dataset(
            spec,
            args.embedding_method,
            args.embedding_dim,
            args.seed,
            args.recent_k,
            args.diversity_temperature,
            args.item_bound_sample_size,
            args.min_positive_rating,
        )


if __name__ == "__main__":
    main()
