"""D2 baseline: tabular-only LightGBM forecast, using only launch-time features.

Run from the repo root:  python -m src.evaluation.lgbm_baseline
"""
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from src.evaluation import baselines as b
from src.evaluation.metrics import bias, mae, wape

RESULTS = Path("reports/results/lgbm_validation.csv")
META_COLUMNS = [
    "product_type_name", "product_group_name", "graphical_appearance_name",
    "colour_group_name", "index_group_name", "garment_group_name",
]
FEATURES = META_COLUMNS + ["age_week", "launch_month"]
ROUNDS = 400  # fixed in advance, so validation is not used to pick it


def add_features(rows, articles, meta):
    info = articles[["article_id", "first_sale_date"]].merge(meta, on="article_id", how="left")
    info["launch_month"] = pd.to_datetime(info["first_sale_date"]).dt.month
    info = info.drop(columns="first_sale_date")
    # target_rows already carries the category column; take it from meta instead
    return rows.drop(columns=b.CATEGORY, errors="ignore").merge(info, on="article_id", how="left")


def encode(train, val):
    """Categories are learned from training only; unseen values become missing."""
    x_train, x_val = train[FEATURES].copy(), val[FEATURES].copy()
    for column in META_COLUMNS:
        kind = pd.CategoricalDtype(sorted(train[column].dropna().unique()))
        x_train[column] = x_train[column].astype(kind)
        x_val[column] = x_val[column].where(x_val[column].isin(kind.categories)).astype(kind)
    return x_train, x_val


def score(val, pred):
    scored = val[["article_id", "units_sold"]].assign(pred=pred)
    y = scored["units_sold"].astype(float)
    totals = scored.groupby("article_id")[["units_sold", "pred"]].sum()
    return {
        "products": len(totals),
        "wape_weekly": wape(y, scored["pred"]),
        "wape_6week_total": wape(totals["units_sold"], totals["pred"]),
        "mae_weekly": mae(y, scored["pred"]),
        "bias_weekly": bias(y, scored["pred"]),
    }


def main():
    panel, articles = b.load_data()
    meta = pd.read_csv(b.ARTICLES_CSV, usecols=["article_id"] + META_COLUMNS)
    meta["article_id"] = b.pad_id(meta["article_id"])

    train = b.target_rows(panel, articles, "train")
    val = b.target_rows(panel, articles, "validation")
    n_weeks = val.groupby("article_id")["age_week"].transform("size")
    val = val[n_weeks.eq(len(b.TARGET_AGES))]  # same products as the other baselines

    train, val = add_features(train, articles, meta), add_features(val, articles, meta)
    x_train, x_val = encode(train, val)

    results = []
    for objective in ("regression_l1", "tweedie"):
        params = {
            "objective": objective, "learning_rate": 0.03, "num_leaves": 31,
            "min_data_in_leaf": 100, "seed": 42, "deterministic": True,
            "force_row_wise": True, "verbosity": -1,
        }
        data = lgb.Dataset(x_train, label=train["units_sold"].astype(float))
        model = lgb.train(params, data, num_boost_round=ROUNDS)
        pred = model.predict(x_val).clip(min=0)
        results.append({"model": f"lgbm_{objective}", **score(val, pred)})

    table = pd.DataFrame(results)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
