
from datetime import date
import polars as pl

PARTIAL_WEEK_START = date(2020, 9, 21)

def load_articles(paths):
    return pl.read_csv(paths["articles"])

def audit_transaction_core(paths):
    transactions = pl.scan_csv(
        paths["transactions"],
        try_parse_dates=True,
    )
    summary = transactions.select([
        pl.len().alias("total_rows"),
        pl.col("t_dat").min().alias("first_transaction"),
        pl.col("t_dat").max().alias("last_transaction"),
        pl.col("article_id").n_unique().alias("unique_articles"),
        pl.col("customer_id").n_unique().alias("unique_customers"),
        pl.col("sales_channel_id").n_unique().alias("unique_channels"),

        pl.col("t_dat").null_count().alias("missing_dates"),
        pl.col("customer_id").null_count().alias("missing_customers"),
        pl.col("article_id").null_count().alias("missing_article_ids"),
        pl.col("price").null_count().alias("missing_prices"),
        pl.col("sales_channel_id").null_count().alias("missing_channels"),

        (pl.col("price") <= 0).sum().alias("non_positive_prices"),

        (~pl.col("sales_channel_id").is_in([1, 2]))
        .sum()
        .alias("unexpected_channels"),

        pl.col("price").min().alias("minimum_price"),
        pl.col("price").max().alias("maximum_price"),
        pl.col("price").mean().alias("average_price"),
        pl.col("price").median().alias("median_price"),
        pl.col("price").quantile(0.25).alias("price_q1"),
        pl.col("price").quantile(0.75).alias("price_q3"),

        (pl.col("t_dat") >= PARTIAL_WEEK_START)
        .sum()
        .alias("partial_week_transactions"),

        pl.col("article_id")
        .filter(pl.col("t_dat") >= PARTIAL_WEEK_START)
        .n_unique()
        .alias("articles_in_partial_week"),

        pl.col("customer_id")
        .filter(pl.col("t_dat") >= PARTIAL_WEEK_START)
        .n_unique()
        .alias("customers_in_partial_week"),
    ]).collect()

    return summary


def audit_extreme_prices(paths, limit=20):
    transactions = pl.scan_csv(
        paths["transactions"],
        try_parse_dates=True,
    )
    return (
        transactions
        .filter(
            (pl.col("price") <= 0.001)
            | (pl.col("price") >= 0.15)
        )
        .select([
            "t_dat",
            "article_id",
            "price",
            "sales_channel_id",
        ])
        .sort("price")
        .limit(limit)
        .collect()
    )


def audit_duplicate_transactions(paths):
    transactions = pl.scan_csv(
        paths["transactions"],
        try_parse_dates=True,
    )
    return (
        transactions
        .group_by([
            "t_dat",
            "customer_id",
            "article_id",
            "price",
            "sales_channel_id",
        ])
        .len()
        .filter(pl.col("len") > 1)
        .select([
            pl.len().alias("duplicated_groups"),
            (pl.col("len") - 1).sum().alias(
                "excess_duplicate_rows"
            ),
            pl.col("len").max().alias(
                "maximum_repetitions"
            ),
        ])
        .collect()
    )


def audit_price_sample(paths, every_n_rows=100):
    transactions = pl.scan_csv(
        paths["transactions"],
        try_parse_dates=True,
    )
    return (
        transactions
        .with_row_index("row_number")
        .filter(
            pl.col("row_number") % every_n_rows == 0
        )
        .select("price")
        .collect()
    )


def audit_article_metadata(articles, paths):
    transactions = pl.scan_csv(
        paths["transactions"],
        try_parse_dates=True,
    )
    transaction_articles = (
        transactions
        .group_by("article_id")
        .agg(
            pl.col("t_dat").min().alias("first_sale_date")
        )
        .collect()
    )

    metadata_ids = articles.select("article_id").unique()
    transaction_ids = transaction_articles.select("article_id")

    missing_metadata = (
        transaction_ids
        .join(
            metadata_ids,
            on="article_id",
            how="anti",
        )
        .select(
            pl.len().alias(
                "transaction_articles_missing_metadata"
            )
        )
    )

    metadata_only = (
        articles
        .join(
            transaction_ids,
            on="article_id",
            how="anti",
        )
    )

    metadata_only_summary = metadata_only.select([
        pl.len().alias("metadata_only_articles"),
        pl.col("product_code").n_unique().alias(
            "metadata_only_product_codes"
        ),
        pl.col("product_group_name").n_unique().alias(
            "metadata_only_product_groups"
        ),
    ])

    partial_only_births = (
        transaction_articles
        .filter(
            pl.col("first_sale_date") >= PARTIAL_WEEK_START
        )
        .select(
            pl.len().alias(
                "articles_first_sold_in_partial_week"
            )
        )
    )

    return {
        "transaction_articles": transaction_articles,
        "missing_metadata": missing_metadata,
        "metadata_only_summary": metadata_only_summary,
        "partial_only_births": partial_only_births,
    }


def audit_article_table(articles):
    missing_values = articles.select([
        pl.col(column).null_count().alias(column)
        for column in articles.columns
    ])
    duplicate_ids = (
        articles
        .group_by("article_id")
        .len()
        .filter(pl.col("len") > 1)
        .select([
            pl.len().alias("duplicated_article_ids"),
            (pl.col("len") - 1).sum().alias("excess_rows"),
        ])
    )
    category_distribution = (
        articles
        .group_by("product_group_name")
        .agg(
            pl.len().alias("article_count")
        )
        .sort("article_count", descending=True)
    )
    product_structure = articles.select([
        pl.col("article_id").n_unique().alias(
            "unique_article_variants"
        ),
        pl.col("product_code").n_unique().alias(
            "unique_product_codes"
        ),
        pl.col("product_group_name").n_unique().alias(
            "unique_product_groups"
        ),
    ])
    
    return {
        "missing_values": missing_values,
        "duplicate_ids": duplicate_ids,
        "category_distribution": category_distribution,
        "product_structure": product_structure,
    }