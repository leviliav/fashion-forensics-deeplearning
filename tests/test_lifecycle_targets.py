"""Death and censoring labels (W = 4 zero weeks) on hand-made sales histories."""
import pandas as pd

from src.evaluation.lifecycle_targets import build_lifecycle_targets

WEEKS = pd.date_range("2019-01-07", periods=30, freq="7D")
CUTOFF = {"train": str(WEEKS[20].date())}  # weeks 0-19 are observable


def label(sale_weeks):
    units = [1 if i in sale_weeks else 0 for i in range(len(WEEKS))]
    panel = pd.DataFrame({"article_id": "1", "week_start": WEEKS, "units_sold": units})
    articles = pd.DataFrame(
        {"article_id": ["1"], "first_sale_date": [WEEKS[0]], "split": ["train"]}
    )
    cohort, _ = build_lifecycle_targets(panel, articles, CUTOFF, split="train")
    row = cohort.iloc[0]
    return bool(row["event"]), int(row["duration"])


def test_product_that_stops_selling_is_dead():
    assert label({0, 1, 2}) == (True, 3)


def test_revival_moves_death_to_the_last_sale():
    assert label({0, 1, 7}) == (True, 8)


def test_product_still_selling_at_cutoff_is_censored():
    event, _ = label(set(range(20)))
    assert event is False


def test_sales_after_cutoff_are_ignored():
    assert label({0, 1, 2, 25}) == label({0, 1, 2})
