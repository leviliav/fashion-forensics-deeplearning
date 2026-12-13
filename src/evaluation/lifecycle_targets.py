"""Lifecycle labels using only sales before each cutoff.

build_lifecycle_targets is copied unchanged from the MLOps repo,
src/coldstart/lifecycle.py (see docs/reuse.md).
"""
import pandas as pd


def build_lifecycle_targets(panel, articles, cutoffs, *, split, include_observed_partial_week=False):
    """Rebuild W4 and W8 labels using the sales available before each cutoff."""
    cutoff = pd.Timestamp(cutoffs[split]).normalize()
    complete_end = cutoff - pd.Timedelta(days=cutoff.dayofweek)
    cohort = articles.loc[articles["split"].eq(split), ["article_id", "first_sale_date"]].copy()
    cohort["article_id"] = cohort["article_id"].astype("string").str.zfill(10)
    cohort = cohort.set_index("article_id", verify_integrity=True)
    first_sale = pd.to_datetime(cohort["first_sale_date"])
    missing_first_sale = first_sale.isna()
    before_cutoff = first_sale.lt(cutoff)
    has_followup = (complete_end - first_sale).dt.days.ge(7)
    eligible = before_cutoff & has_followup
    cohort = cohort.loc[eligible].copy()

    # Use a terminal partial week for positive sales only when the source itself
    # ends at the cutoff. A mid-history aggregate could include later sales.
    sales_end = cutoff if include_observed_partial_week else complete_end
    sales = panel.loc[panel["units_sold"].gt(0), ["article_id", "week_start"]].copy()
    sales["article_id"] = sales["article_id"].astype("string").str.zfill(10)
    sales["week_start"] = pd.to_datetime(sales["week_start"])
    sales = sales.loc[sales["week_start"].lt(sales_end) & sales["article_id"].isin(cohort.index)]
    cohort["last_positive_sales_week"] = sales.groupby("article_id", sort=False)["week_start"].max()
    if cohort["last_positive_sales_week"].isna().any():
        raise ValueError(f"Missing pre-cutoff positive sales in eligible {split} lifecycle rows")

    first_sale = first_sale.loc[eligible]
    birth_week = first_sale - pd.to_timedelta(first_sale.dt.dayofweek, unit="D")
    last_positive = cohort["last_positive_sales_week"]
    zero_weeks = ((complete_end - last_positive).dt.days // 7 - 1).clip(lower=0)
    death_age = (last_positive - birth_week).dt.days // 7 + 1
    censor_age = (complete_end - birth_week).dt.days // 7
    cohort["complete_zero_weeks_after_last_sale"] = zero_weeks
    for confirmation_window in (4, 8):
        event = zero_weeks.ge(confirmation_window)
        suffix = f"w{confirmation_window}"
        cohort[f"event_observed_{suffix}"] = event
        cohort[f"death_age_week_{suffix}"] = death_age.where(event).astype("Int32")
        cohort[f"censor_age_week_{suffix}"] = censor_age.where(~event).astype("Int32")
    cohort["event"] = cohort["event_observed_w4"]
    cohort["duration"] = death_age.where(cohort["event"], censor_age).astype("int32")
    if not cohort["duration"].gt(0).all():
        raise ValueError(f"Nonpositive lifecycle durations in {split}")

    audit = {
        "split": split,
        "exclusive_cutoff": cutoff.date().isoformat(),
        "last_complete_week": (complete_end - pd.Timedelta(days=7)).date().isoformat(),
        "includes_terminal_partial_sales": bool(include_observed_partial_week and sales_end > complete_end),
        "split_articles": len(eligible),
        "excluded_missing_first_sale": int(missing_first_sale.sum()),
        "excluded_at_or_after_cutoff": int((~before_cutoff & ~missing_first_sale).sum()),
        "excluded_under_one_week": int((before_cutoff & ~has_followup).sum()),
        "eligible_articles": len(cohort),
    }
    for window in (4, 8):
        event_count = int(cohort[f"event_observed_w{window}"].sum())
        audit[f"events_w{window}"] = event_count
        audit[f"censored_w{window}"] = len(cohort) - event_count
        audit[f"censored_pct_w{window}"] = 100 * (1 - event_count / len(cohort)) if len(cohort) else None
    return cohort, audit