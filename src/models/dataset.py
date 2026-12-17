"""D4 multimodal dataset, leak-free preprocessing, and PyTorch Lightning DataModule.

Reuses D2's exact split loading, left-censoring exclusion, cutoff truncation, and
`build_lifecycle_targets` so D4's validation/test cohorts align 1:1 with D2's baselines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import warnings

import lightning as L
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.evaluation import baselines as b
from src.evaluation.lgbm_baseline import META_COLUMNS
from src.evaluation.lifecycle_targets import build_lifecycle_targets
from src.models.survival import DEFAULT_SURVIVAL_BIN_EDGES, encode_survival_targets

DEFAULT_CUTOFFS: dict[str, str] = {
    **b.CUTOFFS,
    "test": "2020-09-21",  # exclusive cutoff after LAST_COMPLETE_DATE (2020-09-20)
}
FORECAST_HORIZON: int = len(b.TARGET_AGES)  # 6 weeks
DEFAULT_K_WEEKS: int = 4  # peak Spearman correlation (0.845) in D1 EDA

DEFAULT_D3_IMAGE_PATH = Path("data/processed/d3_image_features.parquet")
DEFAULT_D3_REDUNDANCY_PATH = Path("data/processed/d3_redundancy.parquet")

DATE_FEATURE_NAMES: tuple[str, ...] = (
    "launch_week_sin",
    "launch_week_cos",
    "launch_month_sin",
    "launch_month_cos",
    "season_winter",
    "season_spring",
    "season_summer",
    "season_autumn",
)

# Exact canonical order shared with D3 & D5 (`redundancy_features`, shape (B, 4))
CANONICAL_REDUNDANCY_COLUMNS: tuple[str, ...] = (
    "max_cosine_similarity",
    "mean_topk_cosine_similarity",
    "visual_redundancy_score",
    "num_earlier_candidates",
)


def split_complete_end(split: str, cutoffs: dict[str, str] = DEFAULT_CUTOFFS) -> pd.Timestamp:
    """First Monday week_start that is NOT fully observed before `cutoffs[split]`."""
    cutoff = pd.Timestamp(cutoffs[split]).normalize()
    return cutoff - pd.Timedelta(days=cutoff.dayofweek)


def extract_launch_date_features(dates: pd.Series) -> np.ndarray:
    """Encode launch date into 8 leak-free cyclical & seasonal float32 features."""
    ts = pd.to_datetime(dates)
    iso_week = ts.dt.isocalendar().week.astype(float).clip(1.0, 52.0).to_numpy()
    month = ts.dt.month.astype(float).to_numpy()

    week_angle = 2.0 * np.pi * (iso_week - 1.0) / 52.0
    month_angle = 2.0 * np.pi * (month - 1.0) / 12.0

    winter = np.isin(month, [12, 1, 2]).astype(np.float32)
    spring = np.isin(month, [3, 4, 5]).astype(np.float32)
    summer = np.isin(month, [6, 7, 8]).astype(np.float32)
    autumn = np.isin(month, [9, 10, 11]).astype(np.float32)

    return np.column_stack(
        [
            np.sin(week_angle),
            np.cos(week_angle),
            np.sin(month_angle),
            np.cos(month_angle),
            winter,
            spring,
            summer,
            autumn,
        ]
    ).astype(np.float32)


def _extract_vector_column(df: pd.DataFrame, col: str) -> np.ndarray:
    values = df[col].tolist()
    arr = np.asarray([np.asarray(v, dtype=np.float32) for v in values], dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Column '{col}' must hold fixed-length 1D vectors, got shape {arr.shape}.")
    return arr


def load_d3_image_features(
    path: Path | str,
    *,
    return_column_names: bool = False,
) -> (
    tuple[pd.Index, np.ndarray, np.ndarray | None]
    | tuple[pd.Index, np.ndarray, np.ndarray | None, list[str], list[str]]
):
    """Load D3 image embeddings and optional predicted numeric attributes.

    Supports either:
    - a list/array column named `image_embedding`, OR
    - wide numeric columns prefixed with `emb_` (sorted numerically by suffix).

    Optional predicted attribute probabilities/logits are auto-detected from:
    - list columns `pred_product_type_probs` / `pred_colour_probs`, OR
    - wide numeric columns starting with `pred_type_`, `pred_colour_`, `attr_type_`, `attr_colour_`.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(
            f"D3 image features not found at '{file_path}'. "
            "Run with use_image=False (tabular ablation) or provide --d3-image-path."
        )

    df = pd.read_parquet(file_path)
    if "article_id" not in df.columns:
        raise ValueError(f"Missing required 'article_id' column in '{file_path}'.")
    df["article_id"] = b.pad_id(df["article_id"])
    df = df.drop_duplicates("article_id").set_index("article_id")

    if "image_embedding" in df.columns:
        embeddings = _extract_vector_column(df, "image_embedding")
        emb_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
    else:
        emb_cols = [c for c in df.columns if c.startswith("emb_")]
        if not emb_cols:
            raise ValueError(
                f"No 'image_embedding' or 'emb_*' columns found in '{file_path}'."
            )
        emb_cols.sort(key=lambda name: int(name.split("_", 1)[1]) if name.split("_", 1)[1].isdigit() else name)
        embeddings = df[emb_cols].to_numpy(dtype=np.float32)

    attr_parts: list[np.ndarray] = []
    attr_col_names: list[str] = []
    list_attr_cols = ("pred_product_type_probs", "pred_colour_probs")
    for list_col in list_attr_cols:
        if list_col in df.columns:
            arr = _extract_vector_column(df, list_col)
            attr_parts.append(arr)
            attr_col_names.extend([f"{list_col}[{i}]" for i in range(arr.shape[1])])

    wide_attr_cols = sorted(
        c
        for c in df.columns
        if c not in list_attr_cols
        and c.startswith(("pred_type_", "pred_colour_", "attr_type_", "attr_colour_"))
        and pd.api.types.is_numeric_dtype(df[c])
    )
    if wide_attr_cols:
        attr_parts.append(df[wide_attr_cols].to_numpy(dtype=np.float32))
        attr_col_names.extend(wide_attr_cols)

    attrs = np.hstack(attr_parts).astype(np.float32) if attr_parts else None
    if return_column_names:
        return df.index, embeddings, attrs, emb_cols, attr_col_names
    return df.index, embeddings, attrs


def load_d3_redundancy_features(path: Path | str) -> tuple[pd.Index, np.ndarray, list[str]]:
    """Load D3 leak-free redundancy features indexed by zero-padded 10-digit `article_id`.

    Preserves the exact canonical D3/D4/D5 order when present:
      `[max_cosine_similarity, mean_topk_cosine_similarity, visual_redundancy_score, num_earlier_candidates]`
    Also supports a 4-element list column named `redundancy_features`, or fallback
    columns matching `redundancy_score` / `redundancy_*` / `sim_*` / `*_similarity`.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(
            f"D3 redundancy features not found at '{file_path}'. "
            "Run with use_redundancy=False (ablation) or provide --d3-redundancy-path."
        )

    df = pd.read_parquet(file_path)
    if "article_id" not in df.columns:
        raise ValueError(f"Missing required 'article_id' column in '{file_path}'.")
    df["article_id"] = b.pad_id(df["article_id"])
    df = df.drop_duplicates("article_id").set_index("article_id")

    if "redundancy_features" in df.columns and not pd.api.types.is_numeric_dtype(
        df["redundancy_features"]
    ):
        values = _extract_vector_column(df, "redundancy_features")
        if values.shape[1] == len(CANONICAL_REDUNDANCY_COLUMNS):
            return df.index, values, list(CANONICAL_REDUNDANCY_COLUMNS)
        return df.index, values, [f"redundancy_{i}" for i in range(values.shape[1])]

    canonical_present = [
        c
        for c in CANONICAL_REDUNDANCY_COLUMNS
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]
    extra_cols = sorted(
        c
        for c in df.columns
        if c not in canonical_present
        and pd.api.types.is_numeric_dtype(df[c])
        and (
            c == "redundancy_score"
            or c.startswith(("redundancy_", "sim_"))
            or c.endswith(("_similarity", "_redundancy_score"))
        )
    )
    red_cols = canonical_present + extra_cols
    if not red_cols:
        raise ValueError(
            f"No redundancy columns found in '{file_path}'. Expected {list(CANONICAL_REDUNDANCY_COLUMNS)}, "
            "a list column 'redundancy_features', or 'redundancy_*'/'sim_*' numeric columns."
        )
    values = df[red_cols].to_numpy(dtype=np.float32)
    return df.index, values, red_cols


def _align_matrix_to_ids(
    article_ids: pd.Index,
    source_index: pd.Index,
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Align `(M, D)` feature matrix to `article_ids`; missing rows get zeros + missing mask."""
    pos = source_index.get_indexer(article_ids)
    present = pos >= 0
    aligned = np.zeros((len(article_ids), matrix.shape[1]), dtype=np.float32)
    if np.any(present):
        aligned[present] = matrix[pos[present]]
    return aligned, present


@dataclass
class SplitArrays:
    """Leak-free arrays for one split (`train`, `validation`, or `test`)."""

    article_ids: np.ndarray
    date_features: np.ndarray  # (N, 8)
    meta_raw: pd.DataFrame  # (N, len(META_COLUMNS)) string categories
    early_sales_features: np.ndarray | None  # (N, k + 5) in Mode B else None
    image_embeddings: np.ndarray | None  # (N, D_img)
    pred_attrs: np.ndarray | None  # (N, D_attr)
    redundancy: np.ndarray | None  # (N, D_red)
    forecast_targets: np.ndarray  # (N, 6)
    forecast_masks: np.ndarray  # (N, 6) bool
    forecast_complete: np.ndarray  # (N,) bool
    durations: np.ndarray  # (N,) float32
    events: np.ndarray  # (N,) bool
    attr_columns: tuple[str, ...] = ()
    redundancy_columns: tuple[str, ...] = ()
    early_sales_columns: tuple[str, ...] = ()

    @property
    def num_samples(self) -> int:
        return int(len(self.article_ids))


def build_split_arrays(
    panel: pd.DataFrame,
    articles: pd.DataFrame,
    meta: pd.DataFrame,
    split: str,
    *,
    mode: str = "A",
    k_weeks: int = DEFAULT_K_WEEKS,
    cutoffs: dict[str, str] = DEFAULT_CUTOFFS,
    d3_image: tuple[pd.Index, np.ndarray, np.ndarray | None] | None = None,
    d3_redundancy: tuple[pd.Index, np.ndarray, list[str]] | None = None,
) -> SplitArrays:
    """Build strictly leak-free features and multi-task targets for one split.

    Guarantees:
    - Lifecycle labels come from `build_lifecycle_targets(..., cutoffs, split=split)`.
    - Every panel row used (both Mode B early-sales inputs and forecast targets)
      satisfies `week_start < complete_end(split)`.
    - In Mode A, `forecast_complete` reproduces the exact D2 forecast validation cohort.
    - In Mode B, only articles with all `k_weeks` early-sales weeks observed strictly
      before `complete_end(split)` are kept, and forecast targets are ages `k..k+5`.
    """
    mode = mode.upper()
    if mode not in ("A", "B"):
        raise ValueError(f"mode must be 'A' or 'B', got {mode!r}.")
    if mode == "B" and k_weeks < 1:
        raise ValueError("k_weeks must be >= 1 for Mode B.")

    cohort, _ = build_lifecycle_targets(panel, articles, cutoffs, split=split)
    end_ts = split_complete_end(split, cutoffs)

    # Filter panel once to eligible articles and strictly observable complete weeks
    sub_panel = panel.loc[
        panel["article_id"].isin(cohort.index) & (pd.to_datetime(panel["week_start"]) < end_ts),
        ["article_id", "age_week", "units_sold"],
    ].copy()

    early_features_df: pd.DataFrame | None = None
    if mode == "B":
        early_ages = list(range(0, k_weeks))
        early_rows = sub_panel.loc[sub_panel["age_week"].isin(early_ages)]
        early_piv = early_rows.pivot_table(
            index="article_id", columns="age_week", values="units_sold", aggfunc="first"
        ).reindex(columns=early_ages)
        complete_early = early_piv.notna().all(axis=1)
        valid_ids = cohort.index.intersection(early_piv.index[complete_early])
        cohort = cohort.loc[valid_ids]
        early_piv = early_piv.loc[cohort.index]
        early_raw = early_piv.to_numpy(dtype=np.float32)

        early_log = np.log1p(np.clip(early_raw, a_min=0.0, a_max=None))
        early_sum = np.log1p(np.clip(early_raw.sum(axis=1, keepdims=True), 0.0, None))
        early_mean = np.log1p(np.clip(early_raw.mean(axis=1, keepdims=True), 0.0, None))
        early_max = np.log1p(np.clip(early_raw.max(axis=1, keepdims=True), 0.0, None))
        early_zero = (early_raw <= 0.0).mean(axis=1, keepdims=True).astype(np.float32)
        early_trend = (early_log[:, -1:] - early_log[:, :1]).astype(np.float32)
        early_arr = np.hstack(
            [early_log, early_sum, early_mean, early_max, early_zero, early_trend]
        ).astype(np.float32)
        early_features_df = pd.DataFrame(early_arr, index=cohort.index)
        target_ages = list(range(k_weeks, k_weeks + FORECAST_HORIZON))
    else:
        target_ages = list(b.TARGET_AGES)

    # Forecast target matrix (N, 6) + exact observation mask (N, 6)
    target_rows = sub_panel.loc[
        sub_panel["article_id"].isin(cohort.index) & sub_panel["age_week"].isin(target_ages)
    ]
    target_piv = target_rows.pivot_table(
        index="article_id", columns="age_week", values="units_sold", aggfunc="first"
    ).reindex(index=cohort.index, columns=target_ages)

    forecast_masks = target_piv.notna().to_numpy(dtype=bool)
    forecast_targets = target_piv.fillna(0.0).to_numpy(dtype=np.float32)
    forecast_complete = forecast_masks.all(axis=1)

    # Launch date & catalog metadata (strictly launch-time)
    info = articles[["article_id", "first_sale_date"]].drop_duplicates("article_id").merge(
        meta[["article_id", *META_COLUMNS]].drop_duplicates("article_id"),
        on="article_id",
        how="left",
    )
    info = info.set_index("article_id").reindex(cohort.index)
    for col in META_COLUMNS:
        info[col] = info[col].fillna("Unknown").astype(str)

    date_features = extract_launch_date_features(info["first_sale_date"])
    meta_raw = info[META_COLUMNS].reset_index(drop=True)

    image_embeddings: np.ndarray | None = None
    pred_attrs: np.ndarray | None = None
    attr_columns: tuple[str, ...] = ()
    if d3_image is not None:
        if len(d3_image) == 5:
            img_index, emb_mat, attr_mat, _emb_cols, attr_cols_list = d3_image
            attr_columns = tuple(attr_cols_list)
        else:
            img_index, emb_mat, attr_mat = d3_image
        image_embeddings, img_present = _align_matrix_to_ids(cohort.index, img_index, emb_mat)
        img_cov = float(img_present.mean()) if len(img_present) else 1.0
        if img_cov < 0.95:
            warnings.warn(
                f"D3 image feature coverage for split='{split}' is only "
                f"{int(img_present.sum())}/{len(img_present)} ({img_cov:.1%}). "
                "Missing articles are zero-filled; ensure full-catalog D3 parquet is used for real training.",
                UserWarning,
                stacklevel=2,
            )
        if attr_mat is not None:
            pred_attrs, _ = _align_matrix_to_ids(cohort.index, img_index, attr_mat)
            if not attr_columns:
                attr_columns = tuple(f"attr_{i}" for i in range(pred_attrs.shape[1]))

    redundancy: np.ndarray | None = None
    redundancy_columns: tuple[str, ...] = ()
    if d3_redundancy is not None:
        red_index, red_mat, red_cols_list = d3_redundancy
        redundancy, red_present = _align_matrix_to_ids(cohort.index, red_index, red_mat)
        red_cov = float(red_present.mean()) if len(red_present) else 1.0
        if red_cov < 0.95:
            warnings.warn(
                f"D3 redundancy feature coverage for split='{split}' is only "
                f"{int(red_present.sum())}/{len(red_present)} ({red_cov:.1%}). "
                "Missing articles are zero-filled; ensure full-catalog D3 parquet is used for real training.",
                UserWarning,
                stacklevel=2,
            )
        redundancy_columns = tuple(red_cols_list)

    early_sales_columns: tuple[str, ...] = ()
    if mode == "B":
        early_sales_columns = tuple(
            [f"early_log1p_age_{i}" for i in range(k_weeks)]
            + [
                "early_log1p_sum",
                "early_log1p_mean",
                "early_log1p_max",
                "early_zero_week_fraction",
                "early_log1p_trend",
            ]
        )

    return SplitArrays(
        article_ids=cohort.index.to_numpy(dtype=str),
        date_features=date_features,
        meta_raw=meta_raw,
        early_sales_features=None if early_features_df is None else early_features_df.to_numpy(dtype=np.float32),
        image_embeddings=image_embeddings,
        pred_attrs=pred_attrs,
        redundancy=redundancy,
        forecast_targets=forecast_targets,
        forecast_masks=forecast_masks,
        forecast_complete=forecast_complete,
        durations=cohort["duration"].to_numpy(dtype=np.float32),
        events=cohort["event"].to_numpy(dtype=bool),
        attr_columns=attr_columns,
        redundancy_columns=redundancy_columns,
        early_sales_columns=early_sales_columns,
    )


@dataclass
class Standardizer:
    """Mean/std scaler fitted strictly on training arrays."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardizer":
        mean = x.mean(axis=0).astype(np.float32)
        std = x.std(axis=0).astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        return cls(mean=mean, std=std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> "Standardizer":
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
        )


@dataclass
class FeaturePreprocessor:
    """Fits all vocabularies, scalers, and feature schema strictly on training split (zero leakage)."""

    cat_vocabs: dict[str, dict[str, int]] = field(default_factory=dict)
    early_scaler: Standardizer | None = None
    redundancy_scaler: Standardizer | None = None
    attr_scaler: Standardizer | None = None
    forecast_loss_scale: float = 1.0
    bin_edges: tuple[float, ...] = DEFAULT_SURVIVAL_BIN_EDGES
    date_columns: tuple[str, ...] = DATE_FEATURE_NAMES
    image_dim: int = 0
    image_normalization: str = "l2"
    attr_columns: tuple[str, ...] = ()
    redundancy_columns: tuple[str, ...] = ()
    early_sales_columns: tuple[str, ...] = ()
    model_version: str = ""
    is_synthetic_dev: bool = False

    def fit(self, train: SplitArrays) -> "FeaturePreprocessor":
        self.cat_vocabs = {}
        for col in META_COLUMNS:
            uniques = sorted(train.meta_raw[col].astype(str).unique().tolist())
            # Index 0 is strictly reserved for <UNK> (unseen categories at val/test)
            self.cat_vocabs[col] = {val: idx + 1 for idx, val in enumerate(uniques)}

        self.date_columns = DATE_FEATURE_NAMES
        self.image_dim = 0 if train.image_embeddings is None else int(train.image_embeddings.shape[1])
        self.image_normalization = "l2"
        self.attr_columns = train.attr_columns
        self.redundancy_columns = train.redundancy_columns
        self.early_sales_columns = train.early_sales_columns

        if train.early_sales_features is not None:
            self.early_scaler = Standardizer.fit(train.early_sales_features)
        if train.redundancy is not None:
            self.redundancy_scaler = Standardizer.fit(train.redundancy)
        if train.pred_attrs is not None:
            self.attr_scaler = Standardizer.fit(train.pred_attrs)

        observed = train.forecast_targets[train.forecast_masks]
        mean_units = float(np.mean(np.abs(observed))) if observed.size > 0 else 1.0
        self.forecast_loss_scale = max(mean_units, 1.0)
        return self

    @property
    def cat_cardinalities(self) -> list[int]:
        return [len(self.cat_vocabs[col]) + 1 for col in META_COLUMNS]

    @property
    def feature_schema(self) -> dict[str, Any]:
        """Exact dimensions, column order, and preprocessing metadata for D5 adapter alignment."""
        return {
            "model_version": self.model_version,
            "is_synthetic_dev": self.is_synthetic_dev,
            "date_dim": len(self.date_columns),
            "date_columns": list(self.date_columns),
            "image_dim": self.image_dim,
            "image_normalization": self.image_normalization,
            "attr_dim": len(self.attr_columns),
            "attr_columns": list(self.attr_columns),
            "attr_format": "float32_softmax_probabilities_recommended_or_logits_not_class_ids",
            "attr_standardized": self.attr_scaler is not None,
            "redundancy_dim": len(self.redundancy_columns),
            "redundancy_columns": list(self.redundancy_columns),
            "redundancy_standardized": self.redundancy_scaler is not None,
            "early_sales_dim": len(self.early_sales_columns),
            "early_sales_columns": list(self.early_sales_columns),
            "early_sales_standardized": self.early_scaler is not None,
            "meta_columns": list(META_COLUMNS),
        }

    def encode_categories(self, meta_df: pd.DataFrame) -> np.ndarray:
        encoded = np.zeros((len(meta_df), len(META_COLUMNS)), dtype=np.int64)
        for j, col in enumerate(META_COLUMNS):
            vocab = self.cat_vocabs[col]
            encoded[:, j] = [vocab.get(str(v), 0) for v in meta_df[col].tolist()]
        return encoded

    @staticmethod
    def _l2_normalize(emb: np.ndarray) -> np.ndarray:
        arr = np.asarray(emb, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return np.where(norms > 1e-6, arr / np.maximum(norms, 1e-6), 0.0).astype(np.float32)

    @staticmethod
    def _compute_early_sales_features(early_raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(early_raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        early_log = np.log1p(np.clip(arr, a_min=0.0, a_max=None))
        early_sum = np.log1p(np.clip(arr.sum(axis=1, keepdims=True), 0.0, None))
        early_mean = np.log1p(np.clip(arr.mean(axis=1, keepdims=True), 0.0, None))
        early_max = np.log1p(np.clip(arr.max(axis=1, keepdims=True), 0.0, None))
        early_zero = (arr <= 0.0).mean(axis=1, keepdims=True).astype(np.float32)
        early_trend = (early_log[:, -1:] - early_log[:, :1]).astype(np.float32)
        return np.hstack(
            [early_log, early_sum, early_mean, early_max, early_zero, early_trend]
        ).astype(np.float32)

    def transform(self, split_arrays: SplitArrays) -> dict[str, np.ndarray]:
        surv_targets, surv_masks = encode_survival_targets(
            split_arrays.durations, split_arrays.events, self.bin_edges
        )
        out: dict[str, np.ndarray] = {
            "date": split_arrays.date_features.astype(np.float32),
            "meta_cat": self.encode_categories(split_arrays.meta_raw),
            "forecast_targets": split_arrays.forecast_targets.astype(np.float32),
            "forecast_masks": split_arrays.forecast_masks.astype(np.float32),
            "forecast_complete": split_arrays.forecast_complete.astype(bool),
            "surv_targets": surv_targets,
            "surv_masks": surv_masks,
            "durations": split_arrays.durations.astype(np.float32),
            "events": split_arrays.events.astype(bool),
        }
        if split_arrays.early_sales_features is not None:
            assert self.early_scaler is not None
            out["early_sales"] = self.early_scaler.transform(split_arrays.early_sales_features)
        if split_arrays.image_embeddings is not None:
            out["image_emb"] = self._l2_normalize(split_arrays.image_embeddings)
        if split_arrays.pred_attrs is not None:
            assert self.attr_scaler is not None
            out["pred_attrs"] = self.attr_scaler.transform(split_arrays.pred_attrs)
        if split_arrays.redundancy is not None:
            assert self.redundancy_scaler is not None
            out["redundancy"] = self.redundancy_scaler.transform(split_arrays.redundancy)
        return out

    def prepare_inference_batch(
        self,
        *,
        launch_dates: Any,
        image_embeddings: np.ndarray | list[float] | None = None,
        pred_attrs: np.ndarray | list[float] | None = None,
        redundancy: np.ndarray | list[float] | float | None = None,
        meta_df: pd.DataFrame | None = None,
        early_sales_raw: np.ndarray | list[float] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Build a preprocessed tensor batch from raw single-product or multi-product inputs.

        Applies the exact same launch-date encoding, L2 image normalization, and training-fit
        standardization used during training so D5's adapter cannot drift out of sync.
        """
        if isinstance(launch_dates, (str, pd.Timestamp)) or not hasattr(launch_dates, "__len__"):
            date_series = pd.Series([launch_dates])
        else:
            date_series = pd.Series(list(launch_dates))
        date_arr = extract_launch_date_features(date_series)
        batch_size = date_arr.shape[0]
        batch: dict[str, torch.Tensor] = {"date": torch.from_numpy(date_arr)}

        if meta_df is not None:
            if len(meta_df) != batch_size:
                raise ValueError(f"meta_df length ({len(meta_df)}) != batch_size ({batch_size}).")
            batch["meta_cat"] = torch.from_numpy(self.encode_categories(meta_df))

        if image_embeddings is not None:
            emb = np.asarray(image_embeddings, dtype=np.float32)
            if emb.ndim == 1:
                emb = emb[None, :]
            if emb.shape[0] != batch_size:
                raise ValueError(f"image_embeddings rows ({emb.shape[0]}) != batch_size ({batch_size}).")
            if self.image_dim > 0 and emb.shape[1] != self.image_dim:
                raise ValueError(
                    f"Expected image_embeddings dim {self.image_dim}, got {emb.shape[1]}."
                )
            batch["image_emb"] = torch.from_numpy(self._l2_normalize(emb))

        if pred_attrs is not None:
            attrs = np.asarray(pred_attrs, dtype=np.float32)
            if attrs.ndim == 1:
                attrs = attrs[None, :]
            if attrs.shape[0] != batch_size:
                raise ValueError(f"pred_attrs rows ({attrs.shape[0]}) != batch_size ({batch_size}).")
            if self.attr_scaler is not None:
                expected_dim = int(self.attr_scaler.mean.shape[0])
                if attrs.shape[1] != expected_dim:
                    raise ValueError(
                        f"Expected pred_attrs dim {expected_dim} ({list(self.attr_columns)}), got {attrs.shape[1]}."
                    )
                attrs = self.attr_scaler.transform(attrs)
            batch["pred_attrs"] = torch.from_numpy(attrs)

        if redundancy is not None:
            red = np.asarray(redundancy, dtype=np.float32)
            if red.ndim == 0:
                red = red.reshape(1, 1)
            elif red.ndim == 1:
                expected_red = int(self.redundancy_scaler.mean.shape[0]) if self.redundancy_scaler else len(red)
                if batch_size == 1 and red.shape[0] == expected_red:
                    red = red.reshape(1, expected_red)
                elif expected_red == 1 and red.shape[0] == batch_size:
                    red = red.reshape(batch_size, 1)
                else:
                    red = red[None, :]
            if red.shape[0] != batch_size:
                raise ValueError(f"redundancy rows ({red.shape[0]}) != batch_size ({batch_size}).")
            if self.redundancy_scaler is not None:
                expected_dim = int(self.redundancy_scaler.mean.shape[0])
                if red.shape[1] != expected_dim:
                    raise ValueError(
                        f"Expected redundancy dim {expected_dim} ({list(self.redundancy_columns)}), got {red.shape[1]}."
                    )
                red = self.redundancy_scaler.transform(red)
            batch["redundancy"] = torch.from_numpy(red)

        if early_sales_raw is not None:
            early_feats = self._compute_early_sales_features(np.asarray(early_sales_raw, dtype=np.float32))
            if early_feats.shape[0] != batch_size:
                raise ValueError(
                    f"early_sales_raw rows ({early_feats.shape[0]}) != batch_size ({batch_size})."
                )
            if self.early_scaler is not None:
                expected_dim = int(self.early_scaler.mean.shape[0])
                if early_feats.shape[1] != expected_dim:
                    raise ValueError(
                        f"Expected early_sales feature dim {expected_dim}, got {early_feats.shape[1]}."
                    )
                early_feats = self.early_scaler.transform(early_feats)
            batch["early_sales"] = torch.from_numpy(early_feats)

        return batch

    def to_dict(self) -> dict[str, Any]:
        return {
            "cat_vocabs": self.cat_vocabs,
            "early_scaler": None if self.early_scaler is None else self.early_scaler.to_dict(),
            "redundancy_scaler": None
            if self.redundancy_scaler is None
            else self.redundancy_scaler.to_dict(),
            "attr_scaler": None if self.attr_scaler is None else self.attr_scaler.to_dict(),
            "forecast_loss_scale": self.forecast_loss_scale,
            "bin_edges": list(self.bin_edges),
            "date_columns": list(self.date_columns),
            "image_dim": self.image_dim,
            "image_normalization": self.image_normalization,
            "attr_columns": list(self.attr_columns),
            "redundancy_columns": list(self.redundancy_columns),
            "early_sales_columns": list(self.early_sales_columns),
            "model_version": self.model_version,
            "is_synthetic_dev": self.is_synthetic_dev,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeaturePreprocessor":
        return cls(
            cat_vocabs=data["cat_vocabs"],
            early_scaler=None
            if data["early_scaler"] is None
            else Standardizer.from_dict(data["early_scaler"]),
            redundancy_scaler=None
            if data["redundancy_scaler"] is None
            else Standardizer.from_dict(data["redundancy_scaler"]),
            attr_scaler=None
            if data["attr_scaler"] is None
            else Standardizer.from_dict(data["attr_scaler"]),
            forecast_loss_scale=float(data["forecast_loss_scale"]),
            bin_edges=tuple(float(v) for v in data["bin_edges"]),
            date_columns=tuple(data.get("date_columns", DATE_FEATURE_NAMES)),
            image_dim=int(data.get("image_dim", 0)),
            image_normalization=str(data.get("image_normalization", "l2")),
            attr_columns=tuple(data.get("attr_columns", ())),
            redundancy_columns=tuple(data.get("redundancy_columns", ())),
            early_sales_columns=tuple(data.get("early_sales_columns", ())),
            model_version=str(data.get("model_version", "")),
            is_synthetic_dev=bool(data.get("is_synthetic_dev", False)),
        )


class MultimodalDataset(Dataset):
    """Map-style PyTorch Dataset backed by preprocessed split tensors."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        self._tensors = {k: torch.from_numpy(v) for k, v in arrays.items()}
        self._length = int(self._tensors["date"].shape[0])

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {k: tensor[idx] for k, tensor in self._tensors.items()}


class MultimodalDataModule(L.LightningDataModule):
    """PyTorch Lightning DataModule for Mode A / Mode B multimodal fusion."""

    def __init__(
        self,
        *,
        mode: str = "A",
        k_weeks: int = DEFAULT_K_WEEKS,
        use_image: bool = False,
        use_redundancy: bool = False,
        d3_image_path: Path | str | None = DEFAULT_D3_IMAGE_PATH,
        d3_redundancy_path: Path | str | None = DEFAULT_D3_REDUNDANCY_PATH,
        batch_size: int = 256,
        num_workers: int = 0,
        bin_edges: tuple[float, ...] = DEFAULT_SURVIVAL_BIN_EDGES,
        cutoffs: dict[str, str] = DEFAULT_CUTOFFS,
        preloaded_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
        preloaded_d3_image: tuple[pd.Index, np.ndarray, np.ndarray | None] | None = None,
        preloaded_d3_redundancy: tuple[pd.Index, np.ndarray, list[str]] | None = None,
    ):
        super().__init__()
        self.mode = mode.upper()
        self.k_weeks = k_weeks
        self.use_image = use_image
        self.use_redundancy = use_redundancy
        self.d3_image_path = d3_image_path
        self.d3_redundancy_path = d3_redundancy_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.bin_edges = bin_edges
        self.cutoffs = cutoffs
        self._preloaded_data = preloaded_data
        self._preloaded_d3_image = preloaded_d3_image
        self._preloaded_d3_redundancy = preloaded_d3_redundancy

        self.preprocessor: FeaturePreprocessor | None = None
        self.train_arrays: SplitArrays | None = None
        self.val_arrays: SplitArrays | None = None
        self.test_arrays: SplitArrays | None = None
        self.train_dataset: MultimodalDataset | None = None
        self.val_dataset: MultimodalDataset | None = None
        self.test_dataset: MultimodalDataset | None = None

    def _load_sources(self):
        if self._preloaded_data is not None:
            panel, articles, meta = self._preloaded_data
        else:
            panel, articles = b.load_data()
            meta = pd.read_csv(b.ARTICLES_CSV, usecols=["article_id", *META_COLUMNS])
            meta["article_id"] = b.pad_id(meta["article_id"])

        d3_image = self._preloaded_d3_image
        if self.use_image and d3_image is None:
            assert self.d3_image_path is not None
            d3_image = load_d3_image_features(self.d3_image_path, return_column_names=True)

        d3_redundancy = self._preloaded_d3_redundancy
        if self.use_redundancy and d3_redundancy is None:
            assert self.d3_redundancy_path is not None
            d3_redundancy = load_d3_redundancy_features(self.d3_redundancy_path)

        return panel, articles, meta, d3_image, d3_redundancy

    def setup(self, stage: str | None = None) -> None:
        if self.train_dataset is not None and stage in (None, "fit", "validate"):
            return

        panel, articles, meta, d3_image, d3_redundancy = self._load_sources()

        if self.train_arrays is None:
            self.train_arrays = build_split_arrays(
                panel,
                articles,
                meta,
                "train",
                mode=self.mode,
                k_weeks=self.k_weeks,
                cutoffs=self.cutoffs,
                d3_image=d3_image,
                d3_redundancy=d3_redundancy,
            )
            self.preprocessor = FeaturePreprocessor(bin_edges=self.bin_edges).fit(self.train_arrays)
            self.train_dataset = MultimodalDataset(self.preprocessor.transform(self.train_arrays))

        assert self.preprocessor is not None

        if stage in (None, "fit", "validate") and self.val_dataset is None:
            self.val_arrays = build_split_arrays(
                panel,
                articles,
                meta,
                "validation",
                mode=self.mode,
                k_weeks=self.k_weeks,
                cutoffs=self.cutoffs,
                d3_image=d3_image,
                d3_redundancy=d3_redundancy,
            )
            self.val_dataset = MultimodalDataset(self.preprocessor.transform(self.val_arrays))

        if stage in (None, "test") and "test" in self.cutoffs and self.test_dataset is None:
            if (articles["split"] == "test").any():
                self.test_arrays = build_split_arrays(
                    panel,
                    articles,
                    meta,
                    "test",
                    mode=self.mode,
                    k_weeks=self.k_weeks,
                    cutoffs=self.cutoffs,
                    d3_image=d3_image,
                    d3_redundancy=d3_redundancy,
                )
                self.test_dataset = MultimodalDataset(self.preprocessor.transform(self.test_arrays))

    @property
    def input_dims(self) -> dict[str, Any]:
        if self.train_arrays is None or self.preprocessor is None:
            raise RuntimeError("Call datamodule.setup() before inspecting input_dims.")
        return {
            "date_dim": int(self.train_arrays.date_features.shape[1]),
            "cat_cardinalities": self.preprocessor.cat_cardinalities,
            "image_dim": 0
            if self.train_arrays.image_embeddings is None
            else int(self.train_arrays.image_embeddings.shape[1]),
            "attr_dim": 0
            if self.train_arrays.pred_attrs is None
            else int(self.train_arrays.pred_attrs.shape[1]),
            "redundancy_dim": 0
            if self.train_arrays.redundancy is None
            else int(self.train_arrays.redundancy.shape[1]),
            "early_sales_dim": 0
            if self.train_arrays.early_sales_features is None
            else int(self.train_arrays.early_sales_features.shape[1]),
            "forecast_loss_scale": self.preprocessor.forecast_loss_scale,
            "num_survival_bins": len(self.bin_edges) - 1,
        }

    def train_dataloader(self) -> DataLoader:
        assert self.train_dataset is not None
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=False,
        )

    def val_dataloader(self) -> DataLoader:
        assert self.val_dataset is not None
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

    def test_dataloader(self) -> DataLoader:
        if self.test_dataset is None:
            raise RuntimeError("Test dataset is not available.")
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
