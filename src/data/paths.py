from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_data_paths():
    """Load local dataset paths from the local configuration."""

    config_path = PROJECT_ROOT / "configs" / "local_paths.yaml"

    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing local configuration: {config_path}"
        )

    with config_path.open("r", encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)

    m2_data = Path(config["m2_data_dir"]).expanduser()

    return {
        "project": PROJECT_ROOT,
        "m2_data": m2_data,
        "articles": m2_data / "raw" / "articles.csv",
        "transactions": m2_data / "raw" / "transactions_train.csv",
        "m2_weekly_panel": m2_data / "processed" / "weekly_panel.parquet",
        "m2_lifecycle_labels": (
            m2_data / "processed" / "article_lifecycle_labels.parquet"
        ),
        "m2_observation_boundaries": (
            m2_data / "interim" / "observation_boundaries.parquet"
        ),
        "m2_forecasting_dataset": (
            m2_data / "processed" / "forecasting_dataset.parquet"
        ),
        "d1_interim": PROJECT_ROOT / "data" / "interim",
        "d1_processed": PROJECT_ROOT / "data" / "processed",
        "d1_figures": PROJECT_ROOT / "reports" / "figures",
    }


def validate_inputs(paths):
    """Check availability of required datasets."""

    required = [
        "articles",
        "transactions",
        "m2_weekly_panel",
        "m2_lifecycle_labels",
        "m2_observation_boundaries",
    ]

    missing = [
        name for name in required
        if not paths[name].is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing datasets: " + ", ".join(missing)
        )

    return True
