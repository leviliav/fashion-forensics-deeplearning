from datetime import date

import polars as pl

from src.data.paths import load_data_paths, validate_inputs

LAST_COMPLETE_WEEK_START = date(2020, 9, 14)
LAST_COMPLETE_DATE = date(2020, 9, 20)
PARTIAL_WEEK_START = date(2020, 9, 21)


def build_weekly_panel():
    """Build D1's article-level weekly sales panel."""

    paths = load_data_paths()
    validate_inputs(paths)

    paths["d1_processed"].mkdir(parents=True, exist_ok=True)

    panel_output = (
        paths["d1_processed"] / "weekly_panel.parquet"
    )

    partial_output = (
        paths["d1_processed"] / "partial_week_only_articles.parquet"
    )

    print("Reading transaction data...")

    transactions = pl.scan_csv(
        paths["transactions"],
        try_parse_dates=True
    )

    complete_transactions = transactions.filter(
        pl.col("t_dat") <= pl.lit(LAST_COMPLETE_DATE)
    )

    partial_transactions = transactions.filter(
        pl.col("t_dat") >= pl.lit(PARTIAL_WEEK_START)
    )

    article_births = (
        complete_transactions
        .group_by("article_id")
        .agg(
            pl.col("t_dat").min().alias("birth_date")
        )
        .with_columns(
            pl.col("birth_date")
            .dt.truncate("1w")
            .alias("birth_week")
        )
    )

    weekly_sales = (
        complete_transactions
        .with_columns(
            pl.col("t_dat")
            .dt.truncate("1w")
            .alias("week_start")
        )
        .group_by(["article_id", "week_start"])
        .agg(
            pl.len().cast(pl.UInt32).alias("units_sold")
        )
    )

    article_week_grid = (
        article_births
        .with_columns(
            pl.date_ranges(
                pl.col("birth_week"),
                pl.lit(LAST_COMPLETE_WEEK_START),
                interval="1w",
                closed="both"
            ).alias("week_start")
        )
        .explode("week_start")
    )

    weekly_panel = (
        article_week_grid
        .join(
            weekly_sales,
            on=["article_id", "week_start"],
            how="left"
        )
        .with_columns(
            pl.col("units_sold")
            .fill_null(0)
            .cast(pl.UInt32)
        )
        .with_columns(
            (
                (pl.col("week_start") - pl.col("birth_week"))
                .dt.total_days() // 7
            )
            .cast(pl.Int32)
            .alias("age_week")
        )
        .select([
            "article_id",
            "birth_date",
            "birth_week",
            "week_start",
            "age_week",
            "units_sold"
        ])
    )

    complete_article_ids = (
        complete_transactions
        .select("article_id")
        .unique()
    )

    partial_article_summary = (
        partial_transactions
        .group_by("article_id")
        .agg([
            pl.col("t_dat").min().alias(
                "first_partial_transaction"
            ),
            pl.len().alias("partial_week_transactions")
        ])
    )

    partial_only_articles = (
        partial_article_summary
        .join(
            complete_article_ids,
            on="article_id",
            how="anti"
        )
    )

    print("Building and saving weekly panel...")

    weekly_panel.sink_parquet(
        panel_output,
        compression="zstd"
    )

    print("Saving partial-week-only article audit...")

    partial_only_articles.sink_parquet(
        partial_output,
        compression="zstd"
    )

    panel_check = pl.scan_parquet(panel_output).select([
        pl.len().alias("panel_rows"),
        pl.col("article_id").n_unique().alias(
            "unique_articles"
        ),
        pl.col("units_sold").sum().alias(
            "total_units_sold"
        ),
        pl.col("units_sold").eq(0).sum().alias(
            "zero_sales_rows"
        ),
        pl.col("age_week").max().alias(
            "maximum_article_age"
        )
    ]).collect()

    partial_check = pl.scan_parquet(partial_output).select([
        pl.len().alias("partial_only_articles")
    ]).collect()

    print("\nWeekly panel successfully created.")
    print("\nPanel summary:")
    print(panel_check)

    print("\nPartial-week-only article summary:")
    print(partial_check)

    print("\nOutput files:")
    print(panel_output)
    print(partial_output)


if __name__ == "__main__":
    build_weekly_panel()