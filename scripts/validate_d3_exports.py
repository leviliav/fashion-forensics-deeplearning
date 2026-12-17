"""Pre-training validation gate for D3 full-catalog parquet exports.

Verifies schema, exact dimensions, canonical redundancy column order, NaN/Inf absence,
probability distribution sanity, monotonic leak-free `num_earlier_candidates`, and
full-catalog split coverage before D4 launches real-data training.

Run from repo root:
  python -m scripts.validate_d3_exports --expected-image-dim 512 --expected-type-dim 45 --expected-colour-dim 36
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import baselines as b
from src.models.dataset import (
    CANONICAL_REDUNDANCY_COLUMNS,
    DEFAULT_D3_IMAGE_PATH,
    DEFAULT_D3_REDUNDANCY_PATH,
    load_d3_image_features,
    load_d3_redundancy_features,
)


def validate_d3_arrays(
    *,
    img_idx: pd.Index,
    emb_mat: np.ndarray,
    attr_mat: np.ndarray | None,
    red_idx: pd.Index,
    red_mat: np.ndarray,
    red_cols: list[str],
    articles: pd.DataFrame | None = None,
    expected_image_dim: int = 512,
    expected_type_dim: int = 45,
    expected_colour_dim: int = 36,
    min_coverage: float = 0.95,
) -> tuple[list[str], list[str], dict[str, float]]:
    """Return `(errors, warnings, coverage_by_split)`."""
    errors: list[str] = []
    warns: list[str] = []
    coverage: dict[str, float] = {}

    if expected_image_dim < 1 or expected_type_dim < 1 or expected_colour_dim < 1:
        errors.append("Expected D3 feature dimensions must be positive.")
    if len(img_idx) == 0:
        errors.append("D3 image export is empty.")
    if len(red_idx) == 0:
        errors.append("D3 redundancy export is empty.")
    if not 0 <= min_coverage <= 1:
        errors.append("min_coverage must be between 0 and 1.")
    if img_idx.has_duplicates:
        errors.append("D3 image export contains duplicate article_id values.")
    if red_idx.has_duplicates:
        errors.append("D3 redundancy export contains duplicate article_id values.")

    if emb_mat.ndim != 2:
        errors.append(f"image embeddings must be a 2D matrix; got shape {emb_mat.shape}.")
    elif emb_mat.shape[0] != len(img_idx):
        errors.append("image embedding row count does not match image article_id count.")
    elif emb_mat.shape[1] != expected_image_dim:
        errors.append(f"image_dim mismatch: expected {expected_image_dim}, got {emb_mat.shape[1]}.")
    if emb_mat.size and not np.isfinite(emb_mat).all():
        errors.append("image embeddings contain NaN or Inf values.")

    expected_attr_dim = expected_type_dim + expected_colour_dim
    if expected_attr_dim > 0:
        if attr_mat is None:
            errors.append(f"Missing predicted attributes (expected {expected_attr_dim} dims).")
        else:
            if attr_mat.ndim != 2:
                errors.append(f"pred_attrs must be a 2D matrix; got shape {attr_mat.shape}.")
            elif attr_mat.shape[0] != len(img_idx):
                errors.append("pred_attrs row count does not match image article_id count.")
            elif attr_mat.shape[0] == 0:
                errors.append("pred_attrs export is empty.")
            elif attr_mat.shape[1] != expected_attr_dim:
                errors.append(
                    f"attr_dim mismatch: expected {expected_attr_dim} "
                    f"({expected_type_dim} type + {expected_colour_dim} colour), got {attr_mat.shape[1]}."
                )
            elif not np.isfinite(attr_mat).all():
                errors.append("pred_attrs contain NaN or Inf values.")
            else:
                type_slice = attr_mat[:, :expected_type_dim]
                col_slice = attr_mat[:, expected_type_dim:]
                if type_slice.min() < -1e-4 or col_slice.min() < -1e-4:
                    errors.append(
                        "pred_attrs contains negative values; D4 requires softmax probabilities, not raw logits."
                    )
                else:
                    type_sum_err = float(np.abs(type_slice.sum(axis=1) - 1.0).max())
                    col_sum_err = float(np.abs(col_slice.sum(axis=1) - 1.0).max())
                    if type_sum_err > 1e-2 or col_sum_err > 1e-2:
                        errors.append(
                            f"pred_attrs rows do not sum cleanly to 1.0 "
                            f"(max type err={type_sum_err:.3f}, colour err={col_sum_err:.3f})."
                        )

    if red_mat.ndim != 2:
        errors.append(f"redundancy features must be a 2D matrix; got shape {red_mat.shape}.")
    elif red_mat.shape[0] != len(red_idx):
        errors.append("redundancy row count does not match redundancy article_id count.")
    elif red_mat.shape[1] != len(CANONICAL_REDUNDANCY_COLUMNS):
        errors.append(
            f"redundancy feature dim mismatch: expected {len(CANONICAL_REDUNDANCY_COLUMNS)}, got {red_mat.shape[1]}."
        )
    if red_cols != list(CANONICAL_REDUNDANCY_COLUMNS):
        errors.append(
            f"redundancy columns mismatch: expected {list(CANONICAL_REDUNDANCY_COLUMNS)}, got {red_cols}."
        )
    if red_mat.size and not np.isfinite(red_mat).all():
        errors.append("redundancy features contain NaN or Inf values.")

    if articles is not None and not articles.empty:
        art = articles.copy()
        art["article_id"] = b.pad_id(art["article_id"])
        for split in ("train", "validation", "test"):
            split_ids = pd.Index(art.loc[art["split"] == split, "article_id"].unique())
            if len(split_ids) == 0:
                continue
            img_cov = float(split_ids.isin(img_idx).mean())
            red_cov = float(split_ids.isin(red_idx).mean())
            coverage[f"{split}_image"] = img_cov
            coverage[f"{split}_redundancy"] = red_cov
            if img_cov < min_coverage:
                errors.append(
                    f"Low D3 image coverage on split='{split}': {img_cov:.1%} (< {min_coverage:.0%}). "
                    "Ensure full-catalog export, not a subset/test file."
                )
            if red_cov < min_coverage:
                errors.append(
                    f"Low D3 redundancy coverage on split='{split}': {red_cov:.1%} (< {min_coverage:.0%}). "
                    "Ensure full-catalog export, not a subset/test file."
                )

        # Leak-free chronological monotonicity check on num_earlier_candidates
        if (
            "first_sale_date" in art.columns
            and red_cols == list(CANONICAL_REDUNDANCY_COLUMNS)
            and red_mat.ndim == 2
            and red_mat.shape[1] == len(CANONICAL_REDUNDANCY_COLUMNS)
        ):
            dates_map = art.drop_duplicates("article_id").set_index("article_id")["first_sale_date"]
            common = red_idx.intersection(dates_map.index)
            if len(common) > 1:
                pos = red_idx.get_indexer(common)
                check_df = pd.DataFrame(
                    {
                        "date": pd.to_datetime(dates_map.loc[common]).dt.normalize().to_numpy(),
                        "num_earlier": red_mat[pos, 3],
                    }
                )
                by_date = check_df.groupby("date")["num_earlier"].agg(["min", "max"]).sort_index()
                if (by_date["min"].to_numpy()[1:] < by_date["max"].to_numpy()[:-1] - 1e-6).any():
                    errors.append(
                        "num_earlier_candidates is NOT monotonically non-decreasing with first_sale_date "
                        "(potential leakage or date-filtering bug)."
                    )

    return errors, warns, coverage


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Validate D3 full-catalog exports before D4 real training")
    p.add_argument("--image-features", type=Path, default=DEFAULT_D3_IMAGE_PATH)
    p.add_argument("--redundancy", type=Path, default=DEFAULT_D3_REDUNDANCY_PATH)
    p.add_argument("--expected-image-dim", type=int, default=512)
    p.add_argument("--expected-type-dim", type=int, default=45)
    p.add_argument("--expected-colour-dim", type=int, default=36)
    p.add_argument("--min-coverage", type=float, default=0.95)
    args = p.parse_args(argv)

    img_idx, emb_mat, attr_mat = load_d3_image_features(args.image_features)
    red_idx, red_mat, red_cols = load_d3_redundancy_features(args.redundancy)
    duplicate_errors: list[str] = []
    for label, path in (("image", args.image_features), ("redundancy", args.redundancy)):
        raw_ids = pd.read_parquet(path, columns=["article_id"])["article_id"]
        if b.pad_id(raw_ids).duplicated().any():
            duplicate_errors.append(f"D3 {label} export contains duplicate article_id values.")

    articles: pd.DataFrame | None = None
    if (b.PROCESSED / "weekly_panel.parquet").is_file() and (b.PROCESSED / "article_splits.parquet").is_file():
        _, articles = b.load_data()
    else:
        print("[WARN] DVC weekly_panel/article_splits not found locally; skipping split coverage check.")

    errors, warns, coverage = validate_d3_arrays(
        img_idx=img_idx,
        emb_mat=emb_mat,
        attr_mat=attr_mat,
        red_idx=red_idx,
        red_mat=red_mat,
        red_cols=red_cols,
        articles=articles,
        expected_image_dim=args.expected_image_dim,
        expected_type_dim=args.expected_type_dim,
        expected_colour_dim=args.expected_colour_dim,
        min_coverage=args.min_coverage,
    )
    errors.extend(duplicate_errors)

    print(f"Image rows: {len(img_idx)} | emb dim: {emb_mat.shape[1]} | attr dim: {0 if attr_mat is None else attr_mat.shape[1]}")
    print(f"Redundancy rows: {len(red_idx)} | cols: {red_cols}")
    for key, val in sorted(coverage.items()):
        print(f"Coverage {key}: {val:.2%}")
    for w in warns:
        print(f"[WARN] {w}")
    for e in errors:
        print(f"[FAIL] {e}")

    if errors:
        sys.exit(1)

    print("\n[PASS] D3 exports verified! Ready for D4 real-data training:")
    print(
        "  python -m src.models.train --run-name d4_modeA_app_full --mode A "
        "--no-use-tabular-meta --use-image --use-redundancy --epochs 40 --patience 8 "
        "--model-version d4_modeA_app_full-v1 --wandb"
    )
    print(
        "  python -m src.models.ablation --epochs 40 --patience 8 --wandb"
    )


if __name__ == "__main__":
    main()
