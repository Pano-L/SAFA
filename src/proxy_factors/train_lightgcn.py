from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    SummaryWriter = None


@dataclass
class LightGCNData:
    user_to_idx: dict[str, int]
    item_to_idx: dict[str, int]
    train_user_idx: np.ndarray
    train_item_idx: np.ndarray
    user_pos_items: dict[int, set[int]]


def standardize(frame: pd.DataFrame, user_col: str, item_col: str, rating_col: str, min_rating: float) -> pd.DataFrame:
    missing = [col for col in [user_col, item_col, rating_col] if col not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    out = frame[[user_col, item_col, rating_col]].copy()
    out = out.rename(columns={user_col: "user_id", item_col: "item_id", rating_col: "rating"})
    out["rating"] = pd.to_numeric(out["rating"], errors="coerce")
    out = out.dropna(subset=["user_id", "item_id", "rating"])
    out["user_id"] = out["user_id"].astype(str)
    out["item_id"] = out["item_id"].astype(str)
    return out[out["rating"] >= min_rating].copy()


def read_frames(paths: list[Path], user_col: str, item_col: str, rating_col: str, min_rating: float) -> list[pd.DataFrame]:
    frames = []
    for path in paths:
        if not path.exists():
            continue
        print(f"loading mapping file: {path}", flush=True)
        frames.append(standardize(pd.read_csv(path), user_col, item_col, rating_col, min_rating))
    return frames


def build_data(
    train_path: Path,
    map_paths: list[Path],
    user_col: str,
    item_col: str,
    rating_col: str,
    min_rating: float,
) -> LightGCNData:
    print(f"loading training file: {train_path}", flush=True)
    train_all = standardize(pd.read_csv(train_path), user_col, item_col, rating_col, min_rating=-float("inf"))
    train = train_all[train_all["rating"] >= min_rating].copy()
    print(f"loaded full train rows for id mapping: {len(train_all)}", flush=True)
    print(f"loaded train rows after min_rating filter: {len(train)}", flush=True)
    # The graph may use only positive/high-rating edges, but embeddings must cover
    # every user and item that will appear during downstream proxy calculation.
    map_frames = [train_all]
    map_frames.extend(read_frames(map_paths, user_col, item_col, rating_col, min_rating=-float("inf")))
    print("building user/item id maps", flush=True)
    universe = pd.concat(map_frames, ignore_index=True)
    users = sorted(universe["user_id"].astype(str).unique())
    items = sorted(universe["item_id"].astype(str).unique())
    user_to_idx = {value: idx for idx, value in enumerate(users)}
    item_to_idx = {value: idx for idx, value in enumerate(items)}
    train_user_idx = train["user_id"].map(user_to_idx).to_numpy(dtype=np.int64)
    train_item_idx = train["item_id"].map(item_to_idx).to_numpy(dtype=np.int64)
    user_pos_items: dict[int, set[int]] = {}
    for u, i in tqdm(
        zip(train_user_idx, train_item_idx),
        total=len(train_user_idx),
        desc="building positive item sets",
    ):
        user_pos_items.setdefault(int(u), set()).add(int(i))
    return LightGCNData(user_to_idx, item_to_idx, train_user_idx, train_item_idx, user_pos_items)


def build_norm_adj(data: LightGCNData) -> torch.Tensor:
    print("building normalized sparse adjacency matrix", flush=True)
    n_users = len(data.user_to_idx)
    n_items = len(data.item_to_idx)
    n_nodes = n_users + n_items
    rows = np.concatenate([data.train_user_idx, data.train_item_idx + n_users])
    cols = np.concatenate([data.train_item_idx + n_users, data.train_user_idx])
    vals = np.ones_like(rows, dtype=np.float32)
    adj = coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float32)
    degree = np.asarray(adj.sum(axis=1)).flatten()
    degree_inv_sqrt = np.power(np.maximum(degree, 1.0), -0.5)
    norm_vals = degree_inv_sqrt[rows] * vals * degree_inv_sqrt[cols]
    indices = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    values = torch.tensor(norm_vals, dtype=torch.float32)
    norm_adj = torch.sparse_coo_tensor(indices, values, (n_nodes, n_nodes)).coalesce()
    print(f"normalized adjacency nnz={norm_adj._nnz()} nodes={n_nodes}", flush=True)
    return norm_adj


class LightGCN(nn.Module):
    def __init__(self, n_users: int, n_items: int, emb_dim: int, n_layers: int):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.n_layers = n_layers
        self.user_embedding = nn.Embedding(n_users, emb_dim)
        self.item_embedding = nn.Embedding(n_items, emb_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

    def propagate(self, norm_adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ego = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        all_embs = [ego]
        emb = ego
        for _ in range(self.n_layers):
            emb = torch.sparse.mm(norm_adj, emb)
            all_embs.append(emb)
        final = torch.stack(all_embs, dim=1).mean(dim=1)
        return torch.split(final, [self.n_users, self.n_items], dim=0)

    def bpr_loss(
        self,
        users: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
        norm_adj: torch.Tensor,
        reg_weight: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        user_emb, item_emb = self.propagate(norm_adj)
        u = user_emb[users]
        pos = item_emb[pos_items]
        neg = item_emb[neg_items]
        pos_scores = (u * pos).sum(dim=1)
        neg_scores = (u * neg).sum(dim=1)
        mf_loss = F.softplus(-(pos_scores - neg_scores)).mean()
        reg_loss = (
            self.user_embedding(users).norm(2).pow(2)
            + self.item_embedding(pos_items).norm(2).pow(2)
            + self.item_embedding(neg_items).norm(2).pow(2)
        ) / (2.0 * users.numel())
        return mf_loss + reg_weight * reg_loss, mf_loss.detach(), reg_loss.detach()


def sample_batch(data: LightGCNData, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_edges = len(data.train_user_idx)
    edge_idx = rng.integers(0, n_edges, size=batch_size)
    users = data.train_user_idx[edge_idx]
    pos_items = data.train_item_idx[edge_idx]
    n_items = len(data.item_to_idx)
    neg_items = np.empty(batch_size, dtype=np.int64)
    for idx, u in enumerate(users):
        positives = data.user_pos_items[int(u)]
        neg = int(rng.integers(0, n_items))
        while neg in positives:
            neg = int(rng.integers(0, n_items))
        neg_items[idx] = neg
    return users, pos_items, neg_items


def save_outputs(
    model: LightGCN,
    norm_adj: torch.Tensor,
    data: LightGCNData,
    output_dir: Path,
    prefix: str,
    device: torch.device,
) -> None:
    model.eval()
    with torch.no_grad():
        user_emb, item_emb = model.propagate(norm_adj.to(device))
    user_emb = F.normalize(user_emb, p=2, dim=1).detach().cpu().numpy()
    item_emb = F.normalize(item_emb, p=2, dim=1).detach().cpu().numpy()
    np.save(output_dir / f"{prefix}_emb_user.npy", user_emb)
    np.save(output_dir / f"{prefix}_emb_item.npy", item_emb)
    mapping = {
        "user_to_idx": data.user_to_idx,
        "item_to_idx": data.item_to_idx,
        "emb_user": f"{prefix}_emb_user.npy",
        "emb_item": f"{prefix}_emb_item.npy",
    }
    (output_dir / f"{prefix}_mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False),
        encoding="utf-8",
    )


def checkpoint_path(output_dir: Path, epoch: int, epoch_loss: float) -> Path:
    return output_dir / f"checkpoint_epoch_{epoch:04d}_loss_{epoch_loss:.6f}.pt"


def load_checkpoint_file(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def checkpoint_matches_model(checkpoint: dict, model: LightGCN) -> bool:
    state = checkpoint.get("model_state_dict", {})
    user_weight = state.get("user_embedding.weight")
    item_weight = state.get("item_embedding.weight")
    return (
        isinstance(user_weight, torch.Tensor)
        and isinstance(item_weight, torch.Tensor)
        and tuple(user_weight.shape) == tuple(model.user_embedding.weight.shape)
        and tuple(item_weight.shape) == tuple(model.item_embedding.weight.shape)
    )


def find_latest_checkpoint(output_dir: Path, model: LightGCN, device: torch.device) -> tuple[Path, dict] | None:
    checkpoints = sorted(output_dir.glob("checkpoint_epoch_*_loss_*.pt"), reverse=True)
    for path in checkpoints:
        checkpoint = load_checkpoint_file(path, device)
        if checkpoint_matches_model(checkpoint, model):
            return path, checkpoint
        print(f"skip incompatible checkpoint with different embedding shape: {path}", flush=True)
    return None


def save_checkpoint(
    model: LightGCN,
    optimizer: torch.optim.Optimizer,
    output_dir: Path,
    epoch: int,
    epoch_loss: float,
    best_loss: float,
    epochs_without_improvement: int,
    rng: np.random.Generator,
) -> None:
    path = checkpoint_path(output_dir, epoch, epoch_loss)
    torch.save(
        {
            "epoch": epoch,
            "epoch_loss": epoch_loss,
            "best_loss": best_loss,
            "epochs_without_improvement": epochs_without_improvement,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "numpy_generator_state": rng.bit_generator.state,
        },
        path,
    )
    (output_dir / "latest_checkpoint.json").write_text(
        json.dumps(
            {
                "checkpoint": path.name,
                "epoch": epoch,
                "epoch_loss": epoch_loss,
                "best_loss": best_loss,
                "epochs_without_improvement": epochs_without_improvement,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved checkpoint: {path}", flush=True)


def maybe_load_checkpoint(
    model: LightGCN,
    optimizer: torch.optim.Optimizer,
    output_dir: Path,
    device: torch.device,
    resume: bool,
    resume_checkpoint: Path | None,
    rng: np.random.Generator,
    restore_rng_state: bool,
) -> tuple[int, float, int]:
    if not resume:
        return 0, float("inf"), 0
    loaded: tuple[Path, dict] | None
    if resume_checkpoint is not None:
        if not resume_checkpoint.exists():
            print(f"resume requested but checkpoint does not exist: {resume_checkpoint}; train from epoch 1", flush=True)
            return 0, float("inf"), 0
        checkpoint = load_checkpoint_file(resume_checkpoint, device)
        if not checkpoint_matches_model(checkpoint, model):
            raise ValueError(
                f"Checkpoint {resume_checkpoint} has embedding shapes incompatible with the current "
                "user/item ID mapping. Retrain without --resume or choose a compatible checkpoint."
            )
        loaded = (resume_checkpoint, checkpoint)
    else:
        loaded = find_latest_checkpoint(output_dir, model, device)
    if loaded is None:
        print(f"resume requested but no checkpoint found in {output_dir}; train from epoch 1", flush=True)
        return 0, float("inf"), 0
    path, checkpoint = loaded
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if restore_rng_state:
        torch_rng_state = checkpoint.get("torch_rng_state")
        if isinstance(torch_rng_state, torch.Tensor) and torch_rng_state.dtype == torch.uint8:
            try:
                torch.set_rng_state(torch_rng_state.cpu())
            except (RuntimeError, TypeError, ValueError) as exc:
                print(f"skip restoring torch RNG state: {exc}", flush=True)
        elif torch_rng_state is not None:
            print("skip restoring torch RNG state because checkpoint format is incompatible", flush=True)
        cuda_rng_state_all = checkpoint.get("cuda_rng_state_all")
        if torch.cuda.is_available() and cuda_rng_state_all is not None:
            if isinstance(cuda_rng_state_all, list) and all(
                isinstance(state, torch.Tensor) and state.dtype == torch.uint8 for state in cuda_rng_state_all
            ):
                try:
                    torch.cuda.set_rng_state_all([state.cpu() for state in cuda_rng_state_all])
                except (RuntimeError, TypeError, ValueError) as exc:
                    print(f"skip restoring CUDA RNG state: {exc}", flush=True)
            else:
                print("skip restoring CUDA RNG state because checkpoint format is incompatible", flush=True)
        if checkpoint.get("python_rng_state") is not None:
            random.setstate(checkpoint["python_rng_state"])
        if checkpoint.get("numpy_rng_state") is not None:
            np.random.set_state(checkpoint["numpy_rng_state"])
        if checkpoint.get("numpy_generator_state") is not None:
            rng.bit_generator.state = checkpoint["numpy_generator_state"]
    else:
        print("skip restoring RNG states by default; model, optimizer, epoch, and early-stop state are restored", flush=True)
    start_epoch = int(checkpoint.get("epoch", 0))
    best_loss = float(checkpoint.get("best_loss", float("inf")))
    epochs_without_improvement = int(checkpoint.get("epochs_without_improvement", 0))
    epoch_loss = float(checkpoint.get("epoch_loss", float("nan")))
    print(
        f"resumed from {path}: completed_epoch={start_epoch} "
        f"epoch_loss={epoch_loss:.6f} best_loss={best_loss:.6f} "
        f"epochs_without_improvement={epochs_without_improvement}",
        flush=True,
    )
    return start_epoch, best_loss, epochs_without_improvement


def train_one(args: argparse.Namespace, name: str, train_path: Path, map_paths: list[Path], user_col: str, item_col: str) -> None:
    out_dir = args.output_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "lightgcn_train.log"
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"\n=== LightGCN training: {name} ===", flush=True)
    data = build_data(train_path, map_paths, user_col, item_col, args.rating_col, args.min_train_rating)
    print(f"users={len(data.user_to_idx)} items={len(data.item_to_idx)} train_edges={len(data.train_user_idx)}", flush=True)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    print(f"using device={device}", flush=True)
    norm_adj = build_norm_adj(data).to(device)
    print("initializing LightGCN model and optimizer", flush=True)
    model = LightGCN(len(data.user_to_idx), len(data.item_to_idx), args.embedding_dim, args.layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    start_epoch, best_loss, epochs_without_improvement = maybe_load_checkpoint(
        model,
        optimizer,
        out_dir,
        device,
        args.resume,
        args.resume_checkpoint,
        rng,
        args.restore_rng_state,
    )
    writer = SummaryWriter(log_dir=str(out_dir / "tensorboard")) if SummaryWriter is not None else None
    if writer is None:
        print("tensorboard is not installed; skip TensorBoard logging and keep console/file logs", flush=True)

    steps_per_epoch = max(1, math.ceil(len(data.train_user_idx) / args.batch_size))
    if start_epoch >= args.epochs:
        print(f"{name}: checkpoint already reached epoch {start_epoch}; target epochs={args.epochs}, skip training", flush=True)
        save_outputs(model, norm_adj, data, out_dir, name, device)
        return
    if start_epoch == 0 or not args.resume:
        log_path.write_text("", encoding="utf-8")
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        losses = []
        pbar = tqdm(range(steps_per_epoch), desc=f"{name} epoch {epoch}/{args.epochs}")
        for step in pbar:
            users, pos_items, neg_items = sample_batch(data, args.batch_size, rng)
            users_t = torch.tensor(users, dtype=torch.long, device=device)
            pos_t = torch.tensor(pos_items, dtype=torch.long, device=device)
            neg_t = torch.tensor(neg_items, dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss, mf_loss, reg_loss = model.bpr_loss(users_t, pos_t, neg_t, norm_adj, args.reg_weight)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            global_step = (epoch - 1) * steps_per_epoch + step
            if writer is not None and global_step % args.log_steps == 0:
                writer.add_scalar("train/loss", float(loss.detach().cpu()), global_step)
                writer.add_scalar("train/mf_loss", float(mf_loss.cpu()), global_step)
                writer.add_scalar("train/reg_loss", float(reg_loss.cpu()), global_step)
            pbar.set_postfix(loss=f"{np.mean(losses[-50:]):.4f}")
        epoch_loss = float(np.mean(losses))
        if writer is not None:
            writer.add_scalar("epoch/loss", epoch_loss, epoch)
        line = f"epoch={epoch} loss={epoch_loss:.6f}\n"
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
        print(line.strip(), flush=True)
        improved = epoch_loss < best_loss - args.early_stop_min_delta
        if improved:
            best_loss = epoch_loss
            epochs_without_improvement = 0
            save_outputs(model, norm_adj, data, out_dir, name, device)
        else:
            epochs_without_improvement += 1
        should_stop = args.early_stop_patience > 0 and epochs_without_improvement >= args.early_stop_patience
        should_save_checkpoint = (
            args.checkpoint_interval > 0
            and (
                epoch % args.checkpoint_interval == 0
                or epoch == args.epochs
                or should_stop
            )
        )
        if should_save_checkpoint:
            save_checkpoint(
                model,
                optimizer,
                out_dir,
                epoch,
                epoch_loss,
                best_loss,
                epochs_without_improvement,
                rng,
            )
        if should_stop:
            print(
                f"early stopping {name}: no loss improvement larger than "
                f"{args.early_stop_min_delta:g} for {epochs_without_improvement} epoch(s); "
                f"best_loss={best_loss:.6f}",
                flush=True,
            )
            break
    if writer is not None:
        writer.close()
    save_outputs(model, norm_adj, data, out_dir, name, device)
    print(f"saved embeddings to {out_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LightGCN embeddings for proxy factor calculation.")
    parser.add_argument("--data_root", type=Path, default=Path("./data"))
    parser.add_argument("--output_dir", type=Path, default=Path("./outputs/proxy_factors/lightgcn"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["serendipity2018", "SerenLens_Books", "SerenLens_Movies"],
        choices=["serendipity2018", "SerenLens_Books", "SerenLens_Movies"],
    )
    parser.add_argument("--rating_col", default="rating")
    parser.add_argument("--min_train_rating", type=float, default=0.0)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--reg_weight", type=float, default=1e-4)
    parser.add_argument("--log_steps", type=int, default=20)
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=0,
        help="Stop after this many epochs without training-loss improvement. 0 disables early stopping.",
    )
    parser.add_argument(
        "--early_stop_min_delta",
        type=float,
        default=1e-4,
        help="Minimum epoch-loss decrease required to reset early stopping patience.",
    )
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=3,
        help="Save a checkpoint every N epochs. 0 disables periodic checkpoints.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true", help="Resume each dataset from the latest checkpoint if present.")
    parser.add_argument(
        "--resume_checkpoint",
        type=Path,
        default=None,
        help="Resume from a specific checkpoint path. Best used when training one dataset at a time.",
    )
    parser.add_argument(
        "--restore_rng_state",
        action="store_true",
        help="Also restore Python/NumPy/PyTorch RNG states from checkpoint. Disabled by default for robust resume.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "serendipity2018": (
            args.data_root / "serendipity-sac2018" / "training.csv",
            [args.data_root / "serendipity-sac2018" / "answers_with_seren_label.csv"],
            "userId",
            "movieId",
        ),
        "SerenLens_Books": (
            args.data_root / "SerenLens" / "SerenLens_Books.csv",
            [],
            "user_id",
            "item_id",
        ),
        "SerenLens_Movies": (
            args.data_root / "SerenLens" / "SerenLens_Movies.csv",
            [],
            "user_id",
            "item_id",
        ),
    }
    for name in args.datasets:
        train_path, map_paths, user_col, item_col = specs[name]
        train_one(args, name, train_path, map_paths, user_col, item_col)


if __name__ == "__main__":
    main()
