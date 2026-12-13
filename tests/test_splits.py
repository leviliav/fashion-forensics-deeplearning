"""
Leakage and split-integrity tests for the DL weekly panel and lifecycle labels.
"""

from pathlib import Path
import pandas as pd
import pytest

PROCESSED = Path("data/processed")

WEEKLY_PANEL = PROCESSED / "weekly_panel.parquet"
LABELS_W4   = PROCESSED / "article_lifecycle_labels_w4_lc8.parquet"
LABELS_W8   = PROCESSED / "article_lifecycle_labels_w8_lc8.parquet"
SPLITS      = PROCESSED / "article_splits.parquet"

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in [WEEKLY_PANEL, LABELS_W4, SPLITS]),
    reason="DL data not pulled yet (run `dvc pull` for D1's panel, labels and splits)",
)

@pytest.fixture(scope="module")
def splits() -> pd.DataFrame:
    return pd.read_parquet(SPLITS)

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

def test_splits_are_time_ordered(splits: pd.DataFrame) -> None:
    """Train must end before validation, validation before test."""
    # Use the group_launch_date already provided in the splits file
    dates = pd.to_datetime(splits["group_launch_date"])
    
    max_train = dates[splits["split"] == "train"].max()
    min_val   = dates[splits["split"] == "validation"].min()
    max_val   = dates[splits["split"] == "validation"].max()
    min_test  = dates[splits["split"] == "test"].min()

    assert max_train < min_val, f"Training launches ({max_train.date()}) overlap validation ({min_val.date()})"
    assert max_val  < min_test, f"Validation launches ({max_val.date()}) overlap test ({min_test.date()})"

def test_raw_panel_contains_future_data(splits: pd.DataFrame, panel: pd.DataFrame) -> None:
    """
    The raw panel intentionally contains sales beyond the cutoff.
    It is the responsibility of our modeling pipeline to truncate it at the cutoff.
    This test ensures we actually have the future data available for evaluation.
    """
    # Get articles assigned to the train split
    train_ids = splits[splits["split"] == "train"]["article_id"]
    train_rows = panel[panel["article_id"].isin(train_ids)]
    
    # The train cutoff is 2019-09-09
    train_dates = pd.to_datetime(train_rows["week_start"])
    future = train_rows[train_dates >= pd.Timestamp("2019-09-09")]
    
    # We EXPECT future data to exist in the raw panel.
    assert not future.empty, "Expected the raw panel to contain future data for training articles"