import polars as pl

def analyze_revival_gaps(panel: pl.LazyFrame) -> dict:

    panel_data = (
        panel
        .select(
            "article_id",
            "week_start",
            "units_sold",
        )
        .collect()
        .sort(["article_id", "week_start"])
    )

    total_articles = panel_data["article_id"].n_unique()

    runs = (
        panel_data
        .with_columns(
            (pl.col("units_sold") > 0)
            .cast(pl.Int8)
            .alias("has_sales")
        )
        .with_columns(
            (
                pl.col("has_sales")
                != pl.col("has_sales").shift(1).over("article_id")
            )
            .fill_null(True)
            .alias("status_change")
        )
        .with_columns(
            pl.col("status_change")
            .cast(pl.Int32)
            .cum_sum()
            .over("article_id")
            .alias("status_group")
        )
        .group_by(
            ["article_id", "status_group", "has_sales"]
        )
        .agg(
            pl.len().alias("gap_weeks"),
            pl.col("week_start").min().alias("gap_start"),
            pl.col("week_start").max().alias("gap_end"),
        )
        .sort(["article_id", "status_group"])
    )

    internal_gaps = (
        runs
        .with_columns(
            pl.col("has_sales")
            .shift(1)
            .over("article_id")
            .alias("previous_has_sales"),
            pl.col("has_sales")
            .shift(-1)
            .over("article_id")
            .alias("next_has_sales"),
        )
        .filter(
            (pl.col("has_sales") == 0)
            & (pl.col("previous_has_sales") == 1)
            & (pl.col("next_has_sales") == 1)
        )
        .select(
            "article_id",
            "gap_start",
            "gap_end",
            "gap_weeks",
        )
        .sort(["article_id", "gap_start"])
    )

    gap_summary = {
        "total_internal_gaps": internal_gaps.height,
        "articles_with_revival": internal_gaps["article_id"].n_unique(),
        "mean_gap_weeks": internal_gaps["gap_weeks"].mean(),
        "median_gap_weeks": internal_gaps["gap_weeks"].median(),
        "max_gap_weeks": internal_gaps["gap_weeks"].max(),
    }

    return {
        "internal_gaps": internal_gaps,
        "total_articles": total_articles,
        "gap_summary": gap_summary,
    }


def summarize_revival_gaps(
    internal_gaps: pl.DataFrame,
    total_articles: int,
) -> dict:

    total_gaps = internal_gaps.height
    articles_with_revival = internal_gaps["article_id"].n_unique()

    revival_rate = (
        articles_with_revival / total_articles * 100
        if total_articles > 0
        else 0
    )

    gap_distribution = (
        internal_gaps
        .with_columns(
            pl.when(pl.col("gap_weeks") == 1)
            .then(pl.lit("1 week"))
            .when(pl.col("gap_weeks") == 2)
            .then(pl.lit("2 weeks"))
            .when(pl.col("gap_weeks") == 3)
            .then(pl.lit("3 weeks"))
            .when(pl.col("gap_weeks") <= 7)
            .then(pl.lit("4-7 weeks"))
            .when(pl.col("gap_weeks") <= 12)
            .then(pl.lit("8-12 weeks"))
            .otherwise(pl.lit("13+ weeks"))
            .alias("gap_category")
        )
        .group_by("gap_category")
        .agg(pl.len().alias("gap_count"))
        .with_columns(
            (
                pl.col("gap_count") / total_gaps * 100
            ).alias("percentage")
        )
    )

    thresholds = [4, 8, 13]

    threshold_rows = []

    for threshold in thresholds:
        qualifying = internal_gaps.filter(
            pl.col("gap_weeks") >= threshold
        )

        threshold_rows.append(
            {
                "minimum_gap_weeks": threshold,
                "gap_count": qualifying.height,
                "unique_articles": qualifying["article_id"].n_unique(),
                "percentage_of_gaps": (
                    qualifying.height / total_gaps * 100
                    if total_gaps > 0
                    else 0
                ),
            }
        )

    threshold_analysis = pl.DataFrame(threshold_rows)

    return {
        "total_gaps": total_gaps,
        "articles_with_revival": articles_with_revival,
        "total_articles": total_articles,
        "revival_rate_percent": revival_rate,
        "gap_distribution": gap_distribution,
        "threshold_analysis": threshold_analysis,
    }