"""D4 Ablation Suite Runner & Baseline Gap Reporter.

Runs all required D4 ablations (Mode A & Mode B, with/without image, with/without redundancy),
computes explicit gaps against D2's saved tabular baselines (LightGBM & RSF), and exports
`reports/results/d4_ablation_validation.csv` and `reports/results/d4_ablation_summary.md`.

Run from repo root:
  python -m src.models.ablation --epochs 40 --wandb
  python -m src.models.ablation --synthetic --epochs 3 --no-wandb
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation import baselines as b
from src.evaluation.lgbm_baseline import META_COLUMNS
from src.models.dataset import (
    DEFAULT_D3_IMAGE_PATH,
    DEFAULT_D3_REDUNDANCY_PATH,
    DEFAULT_K_WEEKS,
    load_d3_image_features,
    load_d3_redundancy_features,
)
from src.models.train import make_synthetic_dataset, run_training

LGBM_RESULTS_PATH = Path("reports/results/lgbm_validation.csv")
RSF_RESULTS_PATH = Path("reports/results/rsf_validation.csv")
DEFAULT_OUT_CSV = Path("reports/results/d4_ablation_validation.csv")
DEFAULT_OUT_MD = Path("reports/results/d4_ablation_summary.md")


@dataclass(frozen=True)
class AblationSpec:
    name: str
    mode: str
    use_tabular_meta: bool
    use_image: bool
    use_redundancy: bool


DEFAULT_ABLATIONS: tuple[AblationSpec, ...] = (
    # Mode A ablations
    AblationSpec("d4_modeA_tabular_mlp", "A", True, False, False),
    AblationSpec("d4_modeA_meta_redundancy", "A", True, False, True),
    AblationSpec("d4_modeA_meta_image", "A", True, True, False),
    AblationSpec("d4_modeA_meta_full", "A", True, True, True),
    AblationSpec("d4_modeA_app_full", "A", False, True, True),
    # Mode B ablations
    AblationSpec("d4_modeB_tabular_mlp", "B", True, False, False),
    AblationSpec("d4_modeB_meta_full", "B", True, True, True),
    AblationSpec("d4_modeB_app_full", "B", False, True, True),
)


def load_d2_baseline_benchmarks(
    lgbm_path: Path = LGBM_RESULTS_PATH,
    rsf_path: Path = RSF_RESULTS_PATH,
) -> dict[str, float]:
    """Read D2's best tabular validation benchmarks from reports/results/."""
    benchmarks: dict[str, float] = {}
    if lgbm_path.is_file():
        df = pd.read_csv(lgbm_path)
        if not df.empty and "wape_weekly" in df.columns:
            benchmarks["d2_best_lgbm_wape_weekly"] = float(df["wape_weekly"].min())
    if rsf_path.is_file():
        df = pd.read_csv(rsf_path)
        if not df.empty and "c_index" in df.columns:
            benchmarks["d2_rsf_c_index"] = float(df["c_index"].max())
    return benchmarks


def attach_baseline_gaps(df: pd.DataFrame, benchmarks: dict[str, float]) -> pd.DataFrame:
    """Add explicit gap columns vs. D2's LightGBM (WAPE) and RSF (C-index)."""
    out = df.copy()
    if "d2_best_lgbm_wape_weekly" in benchmarks:
        ref = benchmarks["d2_best_lgbm_wape_weekly"]
        # Negative value means D4 beats (has lower WAPE than) LightGBM
        out["gap_vs_lgbm_wape"] = out["wape_weekly"] - ref
    if "d2_rsf_c_index" in benchmarks:
        ref = benchmarks["d2_rsf_c_index"]
        # Positive value means D4 beats (has higher C-index than) RSF
        out["gap_vs_rsf_c_index"] = out["c_index"] - ref
    return out


def format_markdown_summary(df: pd.DataFrame, benchmarks: dict[str, float]) -> str:
    lines = [
        "# D4 Multimodal Fusion — Ablation Results",
        "",
        "## D2 Tabular Benchmarks (Validation)",
    ]
    if "d2_best_lgbm_wape_weekly" in benchmarks:
        lines.append(f"- Best LightGBM (`regression_l1`) weekly WAPE: **{benchmarks['d2_best_lgbm_wape_weekly']:.4f}** (lower is better)")
    if "d2_rsf_c_index" in benchmarks:
        lines.append(f"- Random Survival Forest C-index: **{benchmarks['d2_rsf_c_index']:.4f}** (higher is better)")
    lines.extend(
        [
            "",
            "## D4 Ablation Table",
            "",
            "| Model | Mode | Meta | Image | Redundancy | Weekly WAPE | Gap vs LGBM | 6w Total WAPE | C-index | Gap vs RSF |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, r in df.iterrows():
        gap_wape = f"{r['gap_vs_lgbm_wape']:+.4f}" if "gap_vs_lgbm_wape" in df.columns else "n/a"
        gap_c = f"{r['gap_vs_rsf_c_index']:+.4f}" if "gap_vs_rsf_c_index" in df.columns else "n/a"
        lines.append(
            f"| `{r['model']}` | {r['mode']} | {r['use_tabular_meta']} | {r['use_image']} | "
            f"{r['use_redundancy']} | {r['wape_weekly']:.4f} | {gap_wape} | "
            f"{r['wape_6week_total']:.4f} | {r['c_index']:.4f} | {gap_c} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_ablation_suite(
    *,
    specs: tuple[AblationSpec, ...] = DEFAULT_ABLATIONS,
    k_weeks: int = DEFAULT_K_WEEKS,
    d3_image_path: Path = DEFAULT_D3_IMAGE_PATH,
    d3_redundancy_path: Path = DEFAULT_D3_REDUNDANCY_PATH,
    out_csv: Path = DEFAULT_OUT_CSV,
    out_md: Path = DEFAULT_OUT_MD,
    synthetic: bool = False,
    exact_d2_cindex: bool = True,
    train_kwargs: dict[str, Any] | None = None,
) -> pd.DataFrame:
    kwargs = dict(train_kwargs or {})

    if synthetic:
        preloaded_data, d3_image, d3_redundancy = make_synthetic_dataset(seed=kwargs.get("seed", 42))
    else:
        panel, articles = b.load_data()
        meta = pd.read_csv(b.ARTICLES_CSV, usecols=["article_id", *META_COLUMNS])
        meta["article_id"] = b.pad_id(meta["article_id"])
        preloaded_data = (panel, articles, meta)
        d3_image = load_d3_image_features(d3_image_path) if d3_image_path.is_file() else None
        d3_redundancy = (
            load_d3_redundancy_features(d3_redundancy_path) if d3_redundancy_path.is_file() else None
        )

    rows: list[dict[str, Any]] = []
    for spec in specs:
        if spec.use_image and d3_image is None:
            print(f"[SKIP] {spec.name}: D3 image features not found at {d3_image_path}")
            continue
        if spec.use_redundancy and d3_redundancy is None:
            print(f"[SKIP] {spec.name}: D3 redundancy features not found at {d3_redundancy_path}")
            continue

        print(f"\n>>> Running ablation: {spec.name} (mode={spec.mode}, meta={spec.use_tabular_meta}, "
              f"image={spec.use_image}, redundancy={spec.use_redundancy})")
        _, res, _ = run_training(
            run_name=spec.name,
            mode=spec.mode,
            k_weeks=k_weeks,
            use_tabular_meta=spec.use_tabular_meta,
            use_image=spec.use_image,
            use_redundancy=spec.use_redundancy,
            exact_d2_cindex=exact_d2_cindex,
            preloaded_data=preloaded_data,
            preloaded_d3_image=d3_image if spec.use_image else None,
            preloaded_d3_redundancy=d3_redundancy if spec.use_redundancy else None,
            **kwargs,
        )
        rows.append(res)

    if not rows:
        raise RuntimeError("No ablations ran. Ensure data is available or pass --synthetic.")

    benchmarks = load_d2_baseline_benchmarks()
    table = attach_baseline_gaps(pd.DataFrame(rows), benchmarks)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(format_markdown_summary(table, benchmarks), encoding="utf-8")

    print(f"\nSaved ablation CSV to {out_csv}")
    print(f"Saved ablation summary to {out_md}")
    return table


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run D4 ablation study and compute gaps vs D2 baselines")
    p.add_argument("--k-weeks", type=int, default=DEFAULT_K_WEEKS)
    p.add_argument("--d3-image-path", type=Path, default=DEFAULT_D3_IMAGE_PATH)
    p.add_argument("--d3-redundancy-path", type=Path, default=DEFAULT_D3_REDUNDANCY_PATH)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--survival-weight", type=float, default=0.5)
    p.add_argument("--rank-weight", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--wandb-project", default="fashion-forensics-dl")
    p.add_argument("--fast-cindex", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    p.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = p.parse_args(argv)

    table = run_ablation_suite(
        k_weeks=args.k_weeks,
        d3_image_path=args.d3_image_path,
        d3_redundancy_path=args.d3_redundancy_path,
        out_csv=args.out_csv,
        out_md=args.out_md,
        synthetic=args.synthetic,
        exact_d2_cindex=not args.fast_cindex,
        train_kwargs={
            "max_epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "survival_weight": args.survival_weight,
            "rank_weight": args.rank_weight,
            "seed": args.seed,
            "use_wandb": args.wandb,
            "wandb_project": args.wandb_project,
        },
    )
    print(table[["model", "mode", "wape_weekly", "c_index"]].to_string(index=False))


if __name__ == "__main__":
    main()
