from pathlib import Path
import polars as pl
import matplotlib.pyplot as plt

from src.data.paths import load_data_paths
from src.analysis.lifecycle_analysis import analyze_birth_distribution, analyze_lifecycle_duration, compare_w4_w8, validate_adjusted_w4, plot_lifecycle_duration
from src.analysis.revival_analysis import analyze_revival_gaps, summarize_revival_gaps
from src.analysis.sales_analysis import analyze_sales_by_age, summarize_early_sales_age, plot_sales_by_age
from src.analysis.early_sales_analysis import analyze_early_sales_history, summarize_early_sales_history, compare_history_lengths


def main():
    paths = load_data_paths()
    panel = pl.scan_parquet(paths["d1_processed"] / "weekly_panel.parquet")
    labels = pl.read_parquet(paths["d1_processed"] / "article_lifecycle_labels_w4_lc8.parquet")

    root = Path(__file__).resolve().parents[2]
    table_dir = root / "reports" / "tables"
    figure_dir = root / "reports" / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    def save_table(data, name):
        if isinstance(data, pl.DataFrame):
            data.write_csv(table_dir / f"{name}.csv")

    original_show = plt.show
    plot_name = "plot"
    plot_index = 0

    def capture_show():
        nonlocal plot_index
        for number in plt.get_fignums():
            fig = plt.figure(number)
            plot_index += 1
            fig.savefig(figure_dir / f"{plot_name}_{plot_index}.png", dpi=180, bbox_inches="tight")
            plt.close(fig)

    plt.show = capture_show

    try:
        print("Running lifecycle analysis...")
        births = analyze_birth_distribution(paths)
        for name, data in births.items():
            save_table(data, f"birth_{name}")

        lifecycle_eda, duration_summary = analyze_lifecycle_duration(paths)
        save_table(duration_summary, "lifecycle_duration_summary")
        status_counts, label_validation = validate_adjusted_w4(paths)
        save_table(status_counts, "w4_status_counts")
        save_table(label_validation, "w4_label_validation")
        transitions, w4_w8_validation = compare_w4_w8(paths)
        save_table(transitions, "w4_w8_transitions")
        save_table(w4_w8_validation, "w4_w8_validation")

        plot_name = "lifecycle"
        plot_lifecycle_duration(lifecycle_eda)

        print("Running revival analysis...")
        revival = analyze_revival_gaps(panel)
        revival_summary = summarize_revival_gaps(revival["internal_gaps"], revival["total_articles"])
        save_table(revival["internal_gaps"], "internal_revival_gaps")
        save_table(revival_summary["gap_distribution"], "revival_gap_distribution")
        save_table(revival_summary["threshold_analysis"], "revival_threshold_analysis")

        print("Running sales-by-age analysis...")
        age_sales = analyze_sales_by_age(panel)
        age_summary = summarize_early_sales_age(age_sales)
        save_table(age_sales, "sales_by_age")
        save_table(age_summary["early_age_summary"], "early_sales_summary")
        save_table(age_summary["early_age_changes"], "early_sales_changes")

        plot_name = "sales_by_age"
        plot_sales_by_age(age_sales)

        print("Running early-sales analysis...")
        history = analyze_early_sales_history(panel)
        history_summary = summarize_early_sales_history(history)
        history_comparison = compare_history_lengths(panel, labels)
        save_table(history_summary, "early_sales_history_summary")
        save_table(history_comparison, "early_sales_history_correlations")

        print("\nD1 EDA execution completed.")
        print("Tables:", table_dir)
        print("Figures:", figure_dir)
    finally:
        plt.show = original_show

if __name__ == "__main__":
    main()