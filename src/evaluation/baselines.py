"""D2 baselines: category-average demand and Kaplan-Meier median lifespan.

Run from the repo root:  python -m src.evaluation.baselines
"""
from pathlib import Path

import pandas as pd
from sksurv.nonparametric import kaplan_meier_estimator

from src.evaluation.lifecycle_targets import build_lifecycle_targets
from src.evaluation.metrics import bias, concordance_index, mae, wape

PROCESSED = Path("data/processed")
ARTICLES_CSV = Path("data/raw/articles.csv")
CATEGORY = "product_type_name"
TARGET_AGES = range(0, 6)  # ages 0-5
CUTOFFS = {"train": "2019-09-09", "validation": "2020-03-15"}


def complete_end(split):
    """First week_start that is NOT fully observed before the split's cutoff."""
    cutoff = pd.Timestamp(CUTOFFS[split])
    return cutoff - pd.Timedelta(days=cutoff.dayofweek)


def pad_id(ids):
    return ids.astype("string").str.zfill(10)


def load_data():
    panel = pd.read_parquet(PROCESSED / "weekly_panel.parquet")
    splits = pd.read_parquet(PROCESSED / "article_splits.parquet")
    labels = pd.read_parquet(PROCESSED / "article_lifecycle_labels_w4_lc8.parquet")
    meta = pd.read_csv(ARTICLES_CSV, usecols=["article_id", CATEGORY])
    for frame in (panel, splits, labels, meta):
        frame["article_id"] = pad_id(frame["article_id"])
    panel["week_start"] = pd.to_datetime(panel["week_start"])

    births = panel[["article_id", "birth_date"]].drop_duplicates("article_id")
    articles = splits[["article_id", "split"]].merge(births, on="article_id")
    articles = articles.merge(meta, on="article_id", how="left")
    articles[CATEGORY] = articles[CATEGORY].fillna("Unknown")
    articles = articles.rename(columns={"birth_date": "first_sale_date"})

    # Launch date unknown for products already on sale when the data starts
    left = labels.loc[labels["lifecycle_status"].eq("left_censored"), "article_id"]
    articles = articles[~articles["article_id"].isin(left)]
    return panel, articles


def target_rows(panel, articles, split):
    """Target-age weeks of one split that are fully observed before its cutoff."""
    ids = articles.loc[articles["split"].eq(split), ["article_id", CATEGORY]]
    rows = panel.loc[
        panel["age_week"].isin(TARGET_AGES) & panel["week_start"].lt(complete_end(split)),
        ["article_id", "age_week", "units_sold"],
    ]
    return rows.merge(ids, on="article_id")


def forecast_baseline(panel, articles, stat="mean"):
    train = target_rows(panel, articles, "train")
    val = target_rows(panel, articles, "validation")
    # Only score products whose whole target window is observed
    n_weeks = val.groupby("article_id")["age_week"].transform("size")
    val = val[n_weeks.eq(len(TARGET_AGES))]

    by_cat = train.groupby([CATEGORY, "age_week"])["units_sold"].agg(stat).rename("pred")
    by_age = train.groupby("age_week")["units_sold"].agg(stat)
    val = val.join(by_cat, on=[CATEGORY, "age_week"])
    val["pred"] = val["pred"].fillna(val["age_week"].map(by_age))  # unseen category

    y = val["units_sold"].astype(float)
    totals = val.groupby("article_id")[["units_sold", "pred"]].sum()
    return {
        "products": len(totals),
        "wape_weekly": wape(y, val["pred"]),
        "wape_6week_total": wape(totals["units_sold"], totals["pred"]),
        "mae_weekly": mae(y, val["pred"]),
        "bias_weekly": bias(y, val["pred"]),
    }


def km_median(group):
    """Kaplan-Meier median; if survival never reaches 50%, the longest time seen."""
    times, surv = kaplan_meier_estimator(
        group["event"].to_numpy(bool), group["duration"].to_numpy(float)
    )
    below = times[surv <= 0.5]
    return float(below[0] if len(below) else times[-1])


def lifecycle_baseline(panel, articles):
    targets = {}
    for split in ("train", "validation"):
        cohort, _ = build_lifecycle_targets(panel, articles, CUTOFFS, split=split)
        category = articles.set_index("article_id")[CATEGORY]
        targets[split] = cohort.join(category)

    train, val = targets["train"], targets["validation"]
    medians = {name: km_median(g) for name, g in train.groupby(CATEGORY)}
    pred = val[CATEGORY].map(medians).fillna(km_median(train))
    return {
        "products": len(val),
        "events": int(val["event"].sum()),
        "c_index": concordance_index(val["duration"], pred, val["event"]),
    }


if __name__ == "__main__":
    panel, articles = load_data()
    for stat in ("mean", "median"):
        print(f"Forecast baseline, category {stat} (validation):",
              forecast_baseline(panel, articles, stat))
    print("Lifecycle baseline (validation), C-index takes a while...")
    print(lifecycle_baseline(panel, articles))
