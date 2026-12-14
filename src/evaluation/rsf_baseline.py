"""D2 baseline: Random Survival Forest on launch-time tabular features.

Run from the repo root:  python -m src.evaluation.rsf_baseline
"""
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv

from src.evaluation import baselines as b
from src.evaluation.lgbm_baseline import META_COLUMNS
from src.evaluation.metrics import concordance_index

RESULTS = Path("reports/results/rsf_validation.csv")
FEATURES = META_COLUMNS 


def make_cohort(panel, articles, meta, split):
    """Labels as of the split's cutoff, joined to what is known at launch."""
    cohort, _ = b.build_lifecycle_targets(panel, articles, b.CUTOFFS, split=split)
    info = articles[["article_id", "first_sale_date"]].merge(meta, on="article_id", how="left")
    info["launch_month"] = pd.to_datetime(info["first_sale_date"]).dt.month
    info[META_COLUMNS] = info[META_COLUMNS].fillna("Unknown")
    return cohort.join(info.set_index("article_id")[FEATURES])


def fit_and_score(train, val, n_estimators=200):
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoder.fit(train[META_COLUMNS])  # categories come from training only

    def matrix(frame):
        x = frame[FEATURES].copy()
        x[META_COLUMNS] = encoder.transform(frame[META_COLUMNS])
        return x.to_numpy(float)

    y = Surv.from_arrays(train["event"].astype(bool), train["duration"].astype(float))
    model = RandomSurvivalForest(
        n_estimators=n_estimators, min_samples_leaf=50, max_features="sqrt",
        max_samples=0.5, low_memory=True, n_jobs=-1, random_state=42,
    )
    model.fit(matrix(train), y)
    risk = model.predict(matrix(val))  # higher risk = shorter lifespan
    return concordance_index(val["duration"], risk, val["event"],
                             higher_is_longer_lifespan=False)


def main():
    panel, articles = b.load_data()
    meta = pd.read_csv(b.ARTICLES_CSV, usecols=["article_id"] + META_COLUMNS)
    meta["article_id"] = b.pad_id(meta["article_id"])

    train = make_cohort(panel, articles, meta, "train")
    val = make_cohort(panel, articles, meta, "validation")
    print(f"Training on {len(train)} products ({int(train['event'].sum())} events)...")

    result = {"model": "rsf", "products": len(val), "events": int(val["event"].sum()),
              "c_index": fit_and_score(train, val)}
    table = pd.DataFrame([result])
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()