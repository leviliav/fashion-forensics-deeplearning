import polars as pl

def analyze_early_sales_history(
    panel: pl.LazyFrame,
    maximum_history_weeks: int = 8,
) -> pl.DataFrame:

    article_history = (
        panel
        .filter(
            pl.col("age_week") < maximum_history_weeks
        )
        .group_by("article_id")
        .agg([
            pl.len().alias("observed_history_weeks"),

            pl.col("units_sold")
            .sum()
            .alias("cumulative_early_sales"),

            pl.col("units_sold")
            .mean()
            .alias("mean_early_weekly_sales"),

            pl.col("units_sold")
            .filter(pl.col("age_week") == 0)
            .first()
            .alias("week_0_sales"),

            pl.col("units_sold")
            .filter(pl.col("age_week") == 1)
            .first()
            .alias("week_1_sales"),

            pl.col("units_sold")
            .filter(pl.col("age_week") == 2)
            .first()
            .alias("week_2_sales"),

            (pl.col("units_sold") == 0)
            .sum()
            .alias("zero_sales_weeks"),
        ])
        .collect()
    )

    return article_history


def summarize_early_sales_history(
    article_history: pl.DataFrame,
) -> pl.DataFrame:

    history_summary = (
        article_history
        .group_by("observed_history_weeks")
        .agg([
            pl.len().alias("article_count"),

            pl.col("cumulative_early_sales")
            .mean()
            .round(2)
            .alias("mean_cumulative_sales"),

            pl.col("cumulative_early_sales")
            .median()
            .alias("median_cumulative_sales"),

            pl.col("mean_early_weekly_sales")
            .mean()
            .round(2)
            .alias("mean_weekly_sales"),

            pl.col("zero_sales_weeks")
            .mean()
            .round(2)
            .alias("mean_zero_sales_weeks"),
        ])
        .sort("observed_history_weeks")
    )

    return history_summary


from scipy.stats import spearmanr

def compare_history_lengths(
    panel: pl.LazyFrame,
    labels: pl.DataFrame,
    maximum_history_weeks: int = 8,
) -> pl.DataFrame:

    required_max_age = maximum_history_weeks + 5

    eligible_ids = (
        labels
        .filter(
            (pl.col("weeks_since_start") >= 8)
            & (
                pl.col("observed_age_weeks")
                >= required_max_age
            )
        )
        .select("article_id")
        .lazy()
    )
    expressions = []

    for k in range(1, maximum_history_weeks + 1):
        expressions.extend([
            pl.col("units_sold")
            .filter(pl.col("age_week") < k)
            .sum()
            .alias(f"early_sales_k{k}"),

            pl.col("units_sold")
            .filter(
                (pl.col("age_week") >= k)
                & (pl.col("age_week") < k + 6)
            )
            .sum()
            .alias(f"future_sales_k{k}"),
        ])

    article_sales = (
        panel
        .group_by("article_id")
        .agg(expressions)
        .join(
            eligible_ids,
            on="article_id",
            how="inner",
        )
        .collect()
    )

    results = []

    for k in range(1, maximum_history_weeks + 1):
        early = article_sales[
            f"early_sales_k{k}"
        ].to_numpy()
        future = article_sales[
            f"future_sales_k{k}"
        ].to_numpy()
        correlation, p_value = spearmanr(
            early,
            future,
        )

        results.append({
            "k": k,
            "eligible_articles": len(early),
            "spearman_correlation": correlation,
            "p_value": p_value,
            "mean_early_sales": float(early.mean()),
            "mean_future_sales": float(future.mean()),
        })

    return pl.DataFrame(results)