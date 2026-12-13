"""Leakage tests on small synthetic data (no DVC pull needed)."""
import pandas as pd

from src.evaluation import baselines as b


def make_data(future_units):
    weeks = pd.date_range("2019-06-03", "2019-12-30", freq="7D")
    panel = pd.DataFrame({
        "article_id": "0000000001",
        "week_start": weeks,
        "age_week": range(len(weeks)),
        "units_sold": [5 if w < pd.Timestamp("2019-09-09") else future_units for w in weeks],
    })
    articles = pd.DataFrame({
        "article_id": ["0000000001"], "split": ["train"],
        "first_sale_date": [weeks[0]], b.CATEGORY: ["Dress"],
    })
    return panel, articles


def test_future_sales_do_not_change_training_labels():
    results = []
    for future_units in (0, 100):
        panel, articles = make_data(future_units)
        cohort, _ = b.build_lifecycle_targets(panel, articles, b.CUTOFFS, split="train")
        results.append(cohort[["event", "duration"]])
    pd.testing.assert_frame_equal(results[0], results[1])


def test_training_targets_stop_before_cutoff():
    panel, articles = make_data(future_units=100)
    panel["age_week"] = panel["age_week"] - (12 - b.TARGET_AGES[0])  # targets cross the cutoff
    rows = b.target_rows(panel, articles, "train")
    assert len(rows) > 0
    assert rows["units_sold"].max() == 5
