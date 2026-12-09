from datetime import date
import polars as pl
from src.data.paths import load_data_paths

DEATH_WINDOW_WEEKS = 4
LEFT_CENSORING_WEEKS = 8
OBSERVATION_START_WEEK = date(2018, 9, 17)

def build_lifecycle_labels(
    death_window_weeks=DEATH_WINDOW_WEEKS
):

    if death_window_weeks < 1:
        raise ValueError(
            "Death window must be at least one week."
        )

    paths = load_data_paths()

    panel_path = (
        paths["d1_processed"] / "weekly_panel.parquet"
    )

    output_path = (
        paths["d1_processed"]
        / f"article_lifecycle_labels_w{death_window_weeks}_lc{LEFT_CENSORING_WEEKS}.parquet"
    )

    if not panel_path.is_file():
        raise FileNotFoundError(
            f"Weekly panel not found: {panel_path}"
        )

    print("Reading D1 weekly panel...")

    panel = pl.scan_parquet(panel_path)

    article_lifecycle = (
        panel
        .group_by("article_id")
        .agg([
            pl.col("birth_date").first(),
            pl.col("birth_week").first(),

            pl.col("week_start").max().alias(
                "observed_end_week"
            ),

            pl.col("age_week").max().alias(
                "observed_age_weeks"
            ),

            pl.col("week_start")
            .filter(pl.col("units_sold") > 0)
            .max()
            .alias("last_positive_week"),

            pl.col("age_week")
            .filter(pl.col("units_sold") > 0)
            .max()
            .alias("last_positive_age_week"),
        ])
    )

    article_lifecycle = (
        article_lifecycle
        .with_columns(
            (
                (
                    pl.col("observed_end_week")
                    - pl.col("last_positive_week")
                ).dt.total_days() // 7
            )
            .cast(pl.Int32)
            .alias("terminal_zero_weeks")
        )
    )

    article_lifecycle = (
        article_lifecycle
        .with_columns(
            pl.when(
                pl.col("terminal_zero_weeks")
                >= death_window_weeks
            )
            .then(pl.lit("dead"))
            .otherwise(pl.lit("censored"))
            .alias("lifecycle_status")
        )
    )

    article_lifecycle = (
        article_lifecycle
        .with_columns(
            (
                (
                    pl.col("birth_week")
                    - pl.lit(OBSERVATION_START_WEEK)
                ).dt.total_days() // 7
            )
            .cast(pl.Int32)
            .alias("weeks_since_start")
        )
    )

    article_lifecycle = (
        article_lifecycle
        .with_columns(
            pl.col("lifecycle_status")
            .alias("lifecycle_status_before_left_censoring")
        )
    )

    article_lifecycle = (
        article_lifecycle
        .with_columns(
            pl.when(
                pl.col("weeks_since_start")
                < LEFT_CENSORING_WEEKS
            )
            .then(pl.lit("left_censored"))
            .otherwise(
                pl.col("lifecycle_status_before_left_censoring")
            )
            .alias("lifecycle_status")
        )
    )

    article_lifecycle = (
        article_lifecycle
        .with_columns([
            pl.when(
                pl.col("lifecycle_status_before_left_censoring") == "dead"
            )
            .then(
                pl.col("last_positive_week")
                + pl.duration(weeks=1)
            )
            .otherwise(None)
            .alias("death_onset_week"),

            pl.when(
                pl.col("lifecycle_status_before_left_censoring") == "dead"
            )
            .then(
                pl.col("last_positive_week")
                + pl.duration(weeks=death_window_weeks)
            )
            .otherwise(None)
            .alias("death_confirmation_week"),
        ])
    )

    article_lifecycle = (
        article_lifecycle
        .with_columns(
            pl.lit(death_window_weeks)
            .cast(pl.Int32)
            .alias("death_window_weeks")
        )
        .select([
            "article_id",
            "birth_date",
            "birth_week",
            "weeks_since_start",
            "last_positive_week",
            "last_positive_age_week",
            "observed_end_week",
            "observed_age_weeks",
            "terminal_zero_weeks",
            "lifecycle_status_before_left_censoring",
            "lifecycle_status",
            "death_onset_week",
            "death_confirmation_week",
            "death_window_weeks",
            pl.lit(LEFT_CENSORING_WEEKS)
            .cast(pl.Int32)
            .alias("left_censoring_weeks"),
        ])
    )

    print("Building lifecycle labels...")

    article_lifecycle.sink_parquet(
        output_path,
        compression="zstd"
    )

    lifecycle_summary = (
        pl.scan_parquet(output_path)
        .group_by("lifecycle_status")
        .agg([
            pl.len().alias("article_count"),
            pl.col("terminal_zero_weeks")
            .mean()
            .round(2)
            .alias("average_terminal_zero_weeks"),
            pl.col("terminal_zero_weeks")
            .median()
            .alias("median_terminal_zero_weeks"),
        ])
        .sort("lifecycle_status")
        .collect()
    )

    total_articles = (
        pl.scan_parquet(output_path)
        .select(pl.len().alias("total_articles"))
        .collect()
    )

    print("\nLifecycle labels successfully created.")

    print("\nTotal articles:")
    print(total_articles)

    print("\nLifecycle summary:")
    print(lifecycle_summary)

    print("\nOutput file:")
    print(output_path)


if __name__ == "__main__":
    build_lifecycle_labels()