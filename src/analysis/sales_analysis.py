import polars as pl


def analyze_sales_by_age(panel: pl.LazyFrame) -> pl.DataFrame:

    age_sales = (
        panel
        .group_by("age_week")
        .agg([
            pl.len().alias("article_observations"),

            pl.col("article_id")
            .n_unique()
            .alias("unique_articles"),

            pl.col("units_sold")
            .mean()
            .alias("mean_weekly_sales"),

            pl.col("units_sold")
            .median()
            .alias("median_weekly_sales"),

            (pl.col("units_sold") == 0)
            .mean()
            .alias("zero_sales_fraction"),

            pl.col("units_sold")
            .sum()
            .alias("total_units_sold"),
        ])
        .sort("age_week")
        .collect()
    )

    return age_sales


def summarize_early_sales_age(
    age_sales: pl.DataFrame,
    maximum_age: int = 11,
) -> dict:

    early_age_summary = (
        age_sales
        .filter(pl.col("age_week") <= maximum_age)
        .select([
            "age_week",
            "unique_articles",
            "mean_weekly_sales",
            "median_weekly_sales",
            "zero_sales_fraction",
            "total_units_sold",
        ])
    )

    early_age_changes = (
        early_age_summary
        .with_columns([
            pl.col("mean_weekly_sales")
            .pct_change()
            .mul(100)
            .round(2)
            .alias("mean_sales_change_pct"),

            pl.col("zero_sales_fraction")
            .mul(100)
            .round(2)
            .alias("zero_sales_percentage"),
        ])
    )

    return {
        "early_age_summary": early_age_summary,
        "early_age_changes": early_age_changes,
    }


def plot_sales_by_age(age_sales: pl.DataFrame) -> None:

    import matplotlib.pyplot as plt
    import seaborn as sns

    age_sales_pd = age_sales.to_pandas()

    plt.figure(figsize=(12, 5))

    sns.lineplot(
        data=age_sales_pd,
        x="age_week",
        y="mean_weekly_sales",
    )

    plt.title("Average Weekly Sales by Article Age")
    plt.xlabel("Weeks Since First Observed Sale")
    plt.ylabel("Average Units Sold")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 5))

    sns.lineplot(
        data=age_sales_pd,
        x="age_week",
        y="zero_sales_fraction",
    )

    plt.title("Zero-Sales Fraction by Article Age")
    plt.xlabel("Weeks Since First Observed Sale")
    plt.ylabel("Fraction of Article-Weeks with Zero Sales")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()