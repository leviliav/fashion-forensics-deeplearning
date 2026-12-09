from datetime import date

import polars as pl
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


OBSERVATION_START_WEEK = date(2018, 9, 17)
LEFT_CENSORING_WEEKS = 8


def analyze_birth_distribution(paths):
    panel_path = paths["d1_processed"] / "weekly_panel.parquet"

    article_births = (
        pl.scan_parquet(panel_path)
        .select(["article_id", "birth_date", "birth_week"])
        .unique(subset=["article_id"])
        .collect()
    )

    weekly_birth_counts = (
        article_births
        .group_by("birth_week")
        .agg(pl.len().alias("new_articles"))
        .sort("birth_week")
    )

    indexed_births = weekly_birth_counts.with_row_index(
        "week_number"
    )

    first_eight_weeks = (
        weekly_birth_counts
        .filter(
            pl.col("birth_week") <= date(2018, 11, 5)
        )
    )

    first_16_weeks = (
        indexed_births
        .filter(pl.col("week_number") < 16)
        .drop("week_number")
    )

    birth_comparison = (
        indexed_births
        .with_columns(
            pl.when(pl.col("week_number") < 8)
            .then(pl.lit("First 8 weeks"))
            .otherwise(pl.lit("After first 8 weeks"))
            .alias("period")
        )
        .group_by("period")
        .agg([
            pl.len().alias("number_of_weeks"),
            pl.col("new_articles")
            .mean()
            .round(2)
            .alias("average_new_articles"),
            pl.col("new_articles")
            .median()
            .alias("median_new_articles"),
            pl.col("new_articles")
            .max()
            .alias("maximum_new_articles"),
        ])
    )

    birth_boundary_audit = (
        article_births
        .with_columns(
            (
                (
                    pl.col("birth_week")
                    - pl.lit(OBSERVATION_START_WEEK)
                ).dt.total_days() // 7
            ).alias("weeks_since_start")
        )
        .select([
            pl.len().alias("total_articles"),

            (pl.col("weeks_since_start") < 1)
            .sum().alias("first_1_week"),

            (pl.col("weeks_since_start") < 2)
            .sum().alias("first_2_weeks"),

            (pl.col("weeks_since_start") < 4)
            .sum().alias("first_4_weeks"),

            (pl.col("weeks_since_start") < 8)
            .sum().alias("first_8_weeks"),

            (pl.col("weeks_since_start") >= 8)
            .sum().alias("after_first_8_weeks"),
        ])
    )

    return {
        "article_births": article_births,
        "first_eight_weeks": first_eight_weeks,
        "first_16_weeks": first_16_weeks,
        "birth_comparison": birth_comparison,
        "birth_boundary_audit": birth_boundary_audit,
    }


def validate_adjusted_w4(paths):
    adjusted_path = (
        paths["d1_processed"]
        / "article_lifecycle_labels_w4_lc8.parquet"
    )

    adjusted = pl.read_parquet(adjusted_path)

    status_counts = (
        adjusted
        .group_by("lifecycle_status")
        .agg(pl.len().alias("article_count"))
        .sort("lifecycle_status")
    )

    validation = adjusted.select([
        pl.len().alias("total_articles"),
        pl.col("article_id").n_unique().alias(
            "unique_articles"
        ),

        (
            (pl.col("lifecycle_status") == "left_censored")
            & (pl.col("weeks_since_start") >= LEFT_CENSORING_WEEKS)
        ).sum().alias("left_censored_outside_boundary"),

        (
            (pl.col("lifecycle_status") != "left_censored")
            & (pl.col("weeks_since_start") < LEFT_CENSORING_WEEKS)
        ).sum().alias("eligible_inside_boundary"),

        (
            (pl.col("lifecycle_status") == "dead")
            & (
                pl.col("lifecycle_status_before_left_censoring")
                != "dead"
            )
        ).sum().alias("incorrect_dead_reclassification"),

        pl.col("lifecycle_status").is_null()
        .sum().alias("missing_adjusted_status"),

        pl.col("weeks_since_start").is_null()
        .sum().alias("missing_weeks_since_start"),

        (
            pl.col("left_censoring_weeks")
            != LEFT_CENSORING_WEEKS
        ).sum().alias("incorrect_boundary_metadata"),
    ])

    return status_counts, validation


def compare_w4_w8(paths):
    w4_path = (
        paths["d1_processed"]
        / "article_lifecycle_labels_w4_lc8.parquet"
    )

    w8_path = (
        paths["d1_processed"]
        / "article_lifecycle_labels_w8_lc8.parquet"
    )

    w4 = pl.read_parquet(w4_path).select([
        "article_id",
        pl.col("lifecycle_status").alias("status_w4"),
    ])

    w8 = pl.read_parquet(w8_path).select([
        "article_id",
        pl.col("lifecycle_status").alias("status_w8"),
    ])

    comparison = w4.join(
        w8,
        on="article_id",
        how="inner",
    )

    transitions = (
        comparison
        .group_by(["status_w4", "status_w8"])
        .agg(pl.len().alias("article_count"))
        .sort(["status_w4", "status_w8"])
    )

    validation = comparison.select([
        pl.len().alias("matched_articles"),

        (
            (pl.col("status_w4") == "dead")
            & (pl.col("status_w8") == "censored")
        ).sum().alias("dead_to_censored"),

        (
            (pl.col("status_w4") == "censored")
            & (pl.col("status_w8") == "dead")
        ).sum().alias("censored_to_dead"),

        (
            (pl.col("status_w4") == "left_censored")
            != (pl.col("status_w8") == "left_censored")
        ).sum().alias("left_censoring_mismatches"),
    ])

    return transitions, validation


def analyze_lifecycle_duration(paths):
    adjusted_path = (
        paths["d1_processed"]
        / "article_lifecycle_labels_w4_lc8.parquet"
    )

    lifecycle_eda = (
        pl.scan_parquet(adjusted_path)
        .filter(
            pl.col("lifecycle_status").is_in(
                ["dead", "censored"]
            )
        )
        .with_columns(
            pl.when(pl.col("lifecycle_status") == "dead")
            .then(pl.col("last_positive_age_week") + 1)
            .otherwise(pl.col("observed_age_weeks") + 1)
            .cast(pl.Int32)
            .alias("observed_duration_weeks")
        )
        .collect()
    )

    duration_summary = (
        lifecycle_eda
        .group_by("lifecycle_status")
        .agg([
            pl.len().alias("article_count"),

            pl.col("observed_duration_weeks")
            .mean()
            .round(2)
            .alias("mean_duration_weeks"),

            pl.col("observed_duration_weeks")
            .median()
            .alias("median_duration_weeks"),

            pl.col("observed_duration_weeks")
            .quantile(0.25)
            .alias("q1_duration_weeks"),

            pl.col("observed_duration_weeks")
            .quantile(0.75)
            .alias("q3_duration_weeks"),

            pl.col("observed_duration_weeks")
            .min()
            .alias("min_duration_weeks"),

            pl.col("observed_duration_weeks")
            .max()
            .alias("max_duration_weeks"),
        ])
        .sort("lifecycle_status")
    )

    return lifecycle_eda, duration_summary


def plot_lifecycle_duration(lifecycle_eda):
    lifecycle_plot = lifecycle_eda.to_pandas()

    plt.figure(figsize=(11, 6))

    sns.histplot(
        data=lifecycle_plot,
        x="observed_duration_weeks",
        hue="lifecycle_status",
        bins=30,
        element="step",
        stat="density",
        common_norm=False,
        alpha=0.25,
    )

    plt.title("Observed Lifecycle Duration Distribution")
    plt.xlabel("Observed duration (weeks)")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.show()

    durations = lifecycle_plot[
        "observed_duration_weeks"
    ].to_numpy()

    events = (
        lifecycle_plot["lifecycle_status"] == "dead"
    ).astype(int).to_numpy()

    event_times = np.sort(
        np.unique(durations[events == 1])
    )

    survival_probability = 1.0

    km_times = [0]
    km_survival = [1.0]

    for t in event_times:
        at_risk = np.sum(durations >= t)

        deaths = np.sum(
            (durations == t) & (events == 1)
        )

        if at_risk > 0:
            survival_probability *= (
                1 - deaths / at_risk
            )

        km_times.append(t)
        km_survival.append(survival_probability)

    plt.figure(figsize=(11, 6))

    plt.step(
        km_times,
        km_survival,
        where="post",
    )

    plt.title("Kaplan–Meier Estimate of Article Survival")
    plt.xlabel("Weeks since first observed sale")
    plt.ylabel(
        "Estimated probability of not yet reaching death"
    )
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()