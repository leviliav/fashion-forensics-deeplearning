"""Fast, strictly leak-free chronological redundancy builder (D3 backup for D4).

Computes the 4 canonical D3/D4/D5 redundancy features using exact blocked cosine
similarity on GPU (or CPU fallback) with zero FAISS dependency:
  1. `max_cosine_similarity`
  2. `mean_topk_cosine_similarity`
  3. `visual_redundancy_score` = max_weight * max_cos + mean_weight * mean_topk_cos
  4. `num_earlier_candidates`

Anti-leakage guarantee:
  For every article with `first_sale_date == d`, ONLY candidates strictly launched
  earlier (`candidate.first_sale_date < d`) enter the similarity pool. Same-day and
  future articles are strictly excluded.

Run from repo root (once `d3_image_features.parquet` and `weekly_panel.parquet` exist):
  python -m scripts.build_d3_redundancy --top-k 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluation import baselines as b
from src.models.dataset import (
    CANONICAL_REDUNDANCY_COLUMNS,
    DEFAULT_D3_IMAGE_PATH,
    DEFAULT_D3_REDUNDANCY_PATH,
    load_d3_image_features,
)


@torch.inference_mode()
def compute_leak_free_redundancy(
    article_ids: pd.Index | list[str] | np.ndarray,
    embeddings: np.ndarray,
    first_sale_dates: pd.Series | np.ndarray | list,
    *,
    top_k: int = 5,
    max_weight: float = 0.5,
    mean_weight: float = 0.5,
    device: str = "auto",
    query_block: int = 512,
    key_block: int = 16384,
) -> pd.DataFrame:
    """Compute exact 4-feature leak-free visual redundancy using blocked cosine similarity."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    if query_block < 1 or key_block < 1:
        raise ValueError("query_block and key_block must be >= 1.")
    if not np.isfinite([max_weight, mean_weight]).all() or max_weight < 0 or mean_weight < 0:
        raise ValueError("Redundancy weights must be finite and non-negative.")
    if not np.isclose(max_weight + mean_weight, 1.0):
        raise ValueError("max_weight and mean_weight must sum to 1.0.")

    ids = b.pad_id(pd.Series(article_ids)).reset_index(drop=True)
    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] != len(ids):
        raise ValueError(f"embeddings shape {emb.shape} does not match {len(ids)} article_ids.")
    if len(ids) == 0:
        raise ValueError("No D3 embeddings were supplied.")
    if ids.duplicated().any():
        raise ValueError("Duplicate article_id values found; redundancy requires one row per article.")
    if not np.isfinite(emb).all():
        raise ValueError("embeddings contain NaN or Inf values.")
    if len(first_sale_dates) != len(ids):
        raise ValueError("first_sale_dates and article_ids must have the same length.")

    dates = pd.to_datetime(pd.Series(first_sale_dates)).dt.normalize().reset_index(drop=True)
    if dates.isna().any():
        raise ValueError("first_sale_dates contains NaT; drop or fill articles without birth_date first.")

    # L2-normalize embeddings so dot product == exact cosine similarity
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = np.where(norms > 1e-6, emb / np.maximum(norms, 1e-6), 0.0).astype(np.float32)

    # Sort chronologically by first_sale_date (stable)
    order = np.argsort(dates.to_numpy(dtype="datetime64[ns]"), kind="mergesort")
    sorted_dates = dates.to_numpy(dtype="datetime64[ns]")[order]
    sorted_emb = emb_norm[order]

    n = len(ids)
    resolved_device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    emb_tensor = torch.from_numpy(sorted_emb).to(resolved_device)

    out_sorted = np.zeros((n, 4), dtype=np.float32)

    # Identify contiguous [start, end) slices per unique launch date
    _, group_starts, group_counts = np.unique(sorted_dates, return_index=True, return_counts=True)
    for start_raw, count_raw in zip(group_starts, group_counts):
        start = int(start_raw)
        end = start + int(count_raw)
        if start == 0:
            # Earliest launch date: strictly zero earlier candidates
            continue

        k_eff = min(top_k, start)
        out_sorted[start:end, 3] = float(start)

        for q0 in range(start, end, query_block):
            q1 = min(q0 + query_block, end)
            q_mat = emb_tensor[q0:q1]  # (B, D)

            running_top: torch.Tensor | None = None
            for k0 in range(0, start, key_block):
                k1 = min(k0 + key_block, start)
                k_mat = emb_tensor[k0:k1]  # (M, D)
                sims = q_mat @ k_mat.T  # (B, M)
                k_block = min(k_eff, k1 - k0)
                block_top, _ = torch.topk(sims, k=k_block, dim=1, largest=True, sorted=True)
                if running_top is None:
                    running_top = block_top
                else:
                    merged = torch.cat([running_top, block_top], dim=1)
                    running_top, _ = torch.topk(
                        merged, k=min(k_eff, merged.shape[1]), dim=1, largest=True, sorted=True
                    )

            assert running_top is not None
            max_cos = running_top[:, 0]
            mean_topk = running_top.mean(dim=1)
            visual_red = max_weight * max_cos + mean_weight * mean_topk

            out_sorted[q0:q1, 0] = max_cos.cpu().numpy()
            out_sorted[q0:q1, 1] = mean_topk.cpu().numpy()
            out_sorted[q0:q1, 2] = visual_red.cpu().numpy()

    # Restore original input ordering
    out = np.empty_like(out_sorted)
    out[order] = out_sorted

    df = pd.DataFrame(out, columns=list(CANONICAL_REDUNDANCY_COLUMNS))
    df.insert(0, "article_id", ids)
    return df


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build leak-free D3 redundancy parquet from D3 embeddings")
    p.add_argument("--image-features", type=Path, default=DEFAULT_D3_IMAGE_PATH)
    p.add_argument("--panel", type=Path, default=b.PROCESSED / "weekly_panel.parquet")
    p.add_argument("--output", type=Path, default=DEFAULT_D3_REDUNDANCY_PATH)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-weight", type=float, default=0.5)
    p.add_argument("--mean-weight", type=float, default=0.5)
    p.add_argument("--device", default="auto", help="'auto', 'cuda', or 'cpu'")
    p.add_argument("--query-block", type=int, default=512)
    p.add_argument("--key-block", type=int, default=16384)
    args = p.parse_args(argv)

    print(f"Loading D3 embeddings from {args.image_features} ...")
    img_idx, emb_mat, _ = load_d3_image_features(args.image_features)

    print(f"Loading article birth dates from {args.panel} ...")
    births = pd.read_parquet(args.panel, columns=["article_id", "birth_date"]).drop_duplicates("article_id")
    births["article_id"] = b.pad_id(births["article_id"])
    births = births.rename(columns={"birth_date": "first_sale_date"}).set_index("article_id")

    common_ids = img_idx.intersection(births.index)
    dropped = len(img_idx) - len(common_ids)
    if dropped > 0:
        print(f"Note: {dropped} embedded articles have no sales in weekly_panel (excluded from redundancy).")

    pos = img_idx.get_indexer(common_ids)
    aligned_emb = emb_mat[pos]
    aligned_dates = births.loc[common_ids, "first_sale_date"].to_numpy()

    print(
        f"Computing exact leak-free redundancy (first_sale_date < input_date) "
        f"for {len(common_ids)} articles (top_k={args.top_k}, device={args.device}) ..."
    )
    red_df = compute_leak_free_redundancy(
        common_ids,
        aligned_emb,
        aligned_dates,
        top_k=args.top_k,
        max_weight=args.max_weight,
        mean_weight=args.mean_weight,
        device=args.device,
        query_block=args.query_block,
        key_block=args.key_block,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    red_df.to_parquet(args.output, index=False)
    print(f"Saved {len(red_df)} rows to {args.output}")
    print(red_df.describe().T[["mean", "std", "min", "50%", "max"]].to_string())


if __name__ == "__main__":
    main()
