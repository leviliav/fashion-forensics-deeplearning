"""
Leakage and split-integrity tests for the DL weekly panel and lifecycle labels.

Skips cleanly until D1's DVC data has been pulled, so it can be committed
before the data lands. Adjust column names once the schema is confirmed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

PROCESSED = Path("data/processed")

WEEKLY_PANEL = PROCESSED / "weekly_panel.parquet"
LABELS_W4   = PROCESSED / "article_lifecycle_labels_w4_lc8.parquet"
LABELS_W8   = PROCESSED / "article_lifecycle_labels_w8_lc8.parquet"
SPLITS      = PROCESSED / "article_splits.parquet"

# Training must not see sales on/after this date (from the team's cutoff).
TRAIN_CUTOFF = pd.Timestamp("2019-09-09")

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in [WEEKLY_PANEL, LABELS_W4, SPLITS]),
    reason="DL data not pulled yet (run `dvc pull` for D1's panel, labels and splits)",
)


@pytest.fixture(scope="module")
def splits() -> pd.DataFrame:
    return pd.read_parquet(SPLITS)


@pytest.fixture(scope="module")
def labels() -> pd.DataFrame:
    return pd.read_parquet(LABELS_W4)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return pd.read_parquet(WEEKLY_PANEL)


def test_no_product_code_in_two_splits(splits: pd.DataFrame) -> None:
    """Each product_code must belong to exactly one split."""
    counts = splits.groupby("product_code")["split"].nunique()
    leaked = counts[counts > 1]
    assert leaked.empty, (
        f"{len(leaked)} product_code(s) appear in more than one split: "
        f"{leaked.index[:10].tolist()}"
    )


def test_splits_are_time_ordered(splits: pd.DataFrame, panel: pd.DataFrame) -> None:
    """Train must end before val, val before test, ordered by launch date."""
    launch = panel.groupby("product_code")["launch_date"].min()
    merged = splits.merge(launch, on="product_code", how="left")

    max_train = merged.loc[merged["split"] == "train", "launch_date"].max()
    min_val   = merged.loc[merged["split"] == "val",   "launch_date"].min()
    max_val   = merged.loc[merged["split"] == "val",   "launch_date"].max()
    min_test  = merged.loc[merged["split"] == "test",  "launch_date"].min()

    assert max_train < min_val, "Training launches overlap validation launches"
    assert max_val  < min_test, "Validation launches overlap test launches"


def test_no_future_sales_in_training_targets(panel: pd.DataFrame) -> None:
    """Training rows must only use weeks strictly before the cutoff."""
    train_rows = panel[panel["split"] == "train"] if "split" in panel.columns else panel
    future = train_rows[train_rows["week_start"] >= TRAIN_CUTOFF]
    assert future.empty, (
        f"{len(future)} training rows fall on/after {TRAIN_CUTOFF.date()}"
    )


def test_left_censored_excluded_from_training(labels: pd.DataFrame) -> None:
    """Left-censored products must not appear in training targets."""
    if "left_censored" not in labels.columns:
        pytest.skip("labels file has no left_censored column")
    assert not labels["left_censored"].any(), (
        f"{int(labels['left_censored'].sum())} left-censored rows in labels"
    )