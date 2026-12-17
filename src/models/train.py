"""D4 training CLI for the PyTorch Lightning Multimodal Fusion Network.

Examples (run from repo root):
  # Smoke test on synthetic data (no DVC pull needed):
  python -m src.models.train --synthetic --epochs 3 --no-wandb

  # Tabular-only MLP Mode A (runnable right now on D1/D2 data before D3):
  python -m src.models.train --mode A --use-tabular-meta --no-use-image --no-use-redundancy

  # Full multimodal Mode A (once D3 exports parquet features):
  python -m src.models.train --mode A --use-tabular-meta --use-image --use-redundancy

  # App-ready Mode A (photo + launch date + redundancy only, for D5 Streamlit):
  python -m src.models.train --mode A --no-use-tabular-meta --use-image --use-redundancy
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import pandas as pd
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger

from src.evaluation.lgbm_baseline import META_COLUMNS
from src.models.dataset import (
    CANONICAL_REDUNDANCY_COLUMNS,
    DEFAULT_D3_IMAGE_PATH,
    DEFAULT_D3_REDUNDANCY_PATH,
    DEFAULT_K_WEEKS,
    MultimodalDataModule,
)
from src.models.fusion_net import FusionConfig, MultimodalFusionModule, evaluate_module


def make_synthetic_dataset(
    n_train: int = 240,
    n_val: int = 96,
    n_test: int = 64,
    img_dim: int = 32,
    attr_dim: int = 10,
    type_dim: int | None = None,
    colour_dim: int | None = None,
    seed: int = 42,
):
    """Generate a realistic synthetic dataset matching D1/D2/D3 schemas for smoke/unit tests."""
    rng = np.random.default_rng(seed)
    if type_dim is not None or colour_dim is not None:
        n_type = int(type_dim or 0)
        n_colour = int(colour_dim or 0)
    else:
        n_type = max(1, attr_dim // 2)
        n_colour = max(0, attr_dim - n_type)

    split_specs = [
        ("train", n_train, pd.Timestamp("2019-01-07"), 18),
        ("validation", n_val, pd.Timestamp("2019-10-07"), 12),
        ("test", n_test, pd.Timestamp("2020-04-06"), 12),
    ]

    panel_rows: list[dict[str, Any]] = []
    article_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    img_ids: list[str] = []
    img_embs: list[np.ndarray] = []
    img_attrs: list[np.ndarray] = []
    red_rows: list[list[float]] = []

    types = ["Dress", "Trousers", "T-shirt", "Sweater"]
    groups = ["Garment Full body", "Garment Lower body", "Garment Upper body"]
    colours = ["Black", "White", "Blue", "Beige"]
    appearances = ["Solid", "Stripe", "Denim"]
    indices = ["Ladieswear", "Menswear"]
    garments = ["Jersey Basic", "Knitwear", "Trousers"]

    art_counter = 1
    for split, count, start_date, max_offset_weeks in split_specs:
        for _ in range(count):
            aid = f"{art_counter:010d}"
            art_counter += 1

            # Latent demand/lifespan signal shared across modalities
            latent = float(rng.normal(0.0, 1.0))
            birth_offset = int(rng.integers(0, max_offset_weeks))
            birth = start_date + pd.Timedelta(weeks=birth_offset)
            # Some articles survive longer, some die quickly
            active_weeks = int(np.clip(round(8 + 5 * latent + rng.normal(0, 2)), 2, 24))
            base_sales = max(1.0, 12.0 + 6.0 * latent)

            for age in range(30):
                week_start = birth + pd.Timedelta(weeks=age)
                if age < active_weeks:
                    units = int(max(0, round(rng.poisson(max(0.5, base_sales * (0.94**age))))))
                    if age == 0:
                        units = max(units, 1)
                else:
                    units = 0
                panel_rows.append(
                    {
                        "article_id": aid,
                        "week_start": week_start,
                        "age_week": age,
                        "units_sold": units,
                    }
                )

            article_rows.append(
                {
                    "article_id": aid,
                    "split": split,
                    "first_sale_date": birth,
                    "product_type_name": types[0 if latent > 0 else 1],
                }
            )
            meta_rows.append(
                {
                    "article_id": aid,
                    "product_type_name": types[0 if latent > 0.4 else (1 if latent > -0.4 else 2)],
                    "product_group_name": groups[int(rng.integers(0, len(groups)))],
                    "graphical_appearance_name": appearances[int(rng.integers(0, len(appearances)))],
                    "colour_group_name": colours[0 if latent > 0 else 3],
                    "index_group_name": indices[int(rng.integers(0, len(indices)))],
                    "garment_group_name": garments[int(rng.integers(0, len(garments)))],
                }
            )

            emb = rng.normal(0.0, 0.5, size=img_dim).astype(np.float32)
            emb[:4] += latent
            # Softmax probability vectors for product_type and colour heads
            attr_chunks: list[np.ndarray] = []
            if n_type > 0:
                type_logits = rng.normal(0.0, 0.5, size=n_type)
                type_logits[0] += latent
                type_probs = np.exp(type_logits - type_logits.max())
                attr_chunks.append((type_probs / type_probs.sum()).astype(np.float32))
            if n_colour > 0:
                col_logits = rng.normal(0.0, 0.5, size=n_colour)
                col_logits[0] += 0.5 * latent
                col_probs = np.exp(col_logits - col_logits.max())
                attr_chunks.append((col_probs / col_probs.sum()).astype(np.float32))
            attrs = np.concatenate(attr_chunks).astype(np.float32)

            # 4 canonical redundancy features matching D3/D5 order:
            # [max_cosine_similarity, mean_topk_cosine_similarity, visual_redundancy_score, num_earlier_candidates]
            max_cos = float(np.clip(0.65 - 0.12 * latent + rng.normal(0, 0.05), 0.05, 0.99))
            mean_topk_cos = float(np.clip(max_cos - abs(rng.normal(0.06, 0.02)), 0.01, max_cos))
            visual_red = float(np.clip(0.5 * max_cos + 0.5 * mean_topk_cos, 0.0, 1.0))
            num_earlier = float(max(0, int(art_counter * 10 + rng.integers(0, 50))))

            img_ids.append(aid)
            img_embs.append(emb)
            img_attrs.append(attrs)
            red_rows.append([max_cos, mean_topk_cos, visual_red, num_earlier])

    panel = pd.DataFrame(panel_rows)
    articles = pd.DataFrame(article_rows)
    meta = pd.DataFrame(meta_rows)
    idx = pd.Index(img_ids, name="article_id")
    emb_cols = [f"emb_{i}" for i in range(img_dim)]
    attr_cols = [f"pred_product_type_probs[{i}]" for i in range(n_type)] + [
        f"pred_colour_probs[{i}]" for i in range(n_colour)
    ]
    d3_image = (idx, np.vstack(img_embs), np.vstack(img_attrs), emb_cols, attr_cols)
    d3_redundancy = (idx, np.asarray(red_rows, dtype=np.float32), list(CANONICAL_REDUNDANCY_COLUMNS))
    return (panel, articles, meta), d3_image, d3_redundancy


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_training(
    *,
    run_name: str = "d4_fusion",
    mode: str = "A",
    k_weeks: int = DEFAULT_K_WEEKS,
    use_tabular_meta: bool = True,
    use_image: bool = False,
    use_redundancy: bool = False,
    d3_image_path: Path | str | None = DEFAULT_D3_IMAGE_PATH,
    d3_redundancy_path: Path | str | None = DEFAULT_D3_REDUNDANCY_PATH,
    hidden_dim: int = 192,
    num_layers: int = 2,
    img_proj_dim: int = 96,
    dropout: float = 0.25,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    scheduler: str = "cosine",
    forecast_loss_type: str = "l1",
    survival_weight: float = 0.5,
    rank_weight: float = 0.1,
    rank_sigma: float = 5.0,
    batch_size: int = 256,
    max_epochs: int = 40,
    patience: int = 8,
    seed: int = 42,
    num_workers: int = 0,
    use_wandb: bool = False,
    wandb_project: str = "fashion-forensics-dl",
    checkpoint_dir: Path | str = Path("artifacts/checkpoints/d4"),
    eval_split: str = "validation",
    exact_d2_cindex: bool = True,
    synthetic: bool = False,
    synthetic_img_dim: int = 32,
    synthetic_attr_dim: int = 10,
    synthetic_type_dim: int | None = None,
    synthetic_colour_dim: int | None = None,
    model_version: str | None = None,
    preloaded_data=None,
    preloaded_d3_image=None,
    preloaded_d3_redundancy=None,
) -> tuple[MultimodalFusionModule, dict[str, Any], Path | None]:
    """Train a D4 fusion model and evaluate it strictly through D2's metric functions."""
    L.seed_everything(seed, workers=True)

    if synthetic and preloaded_data is None:
        preloaded_data, syn_img, syn_red = make_synthetic_dataset(
            img_dim=synthetic_img_dim,
            attr_dim=synthetic_attr_dim,
            type_dim=synthetic_type_dim,
            colour_dim=synthetic_colour_dim,
            seed=seed,
        )
        if use_image and preloaded_d3_image is None:
            preloaded_d3_image = syn_img
        if use_redundancy and preloaded_d3_redundancy is None:
            preloaded_d3_redundancy = syn_red

    datamodule = MultimodalDataModule(
        mode=mode,
        k_weeks=k_weeks,
        use_image=use_image,
        use_redundancy=use_redundancy,
        d3_image_path=d3_image_path,
        d3_redundancy_path=d3_redundancy_path,
        batch_size=batch_size,
        num_workers=num_workers,
        preloaded_data=preloaded_data,
        preloaded_d3_image=preloaded_d3_image,
        preloaded_d3_redundancy=preloaded_d3_redundancy,
    )
    datamodule.setup("fit")
    dims = datamodule.input_dims

    config = FusionConfig(
        mode=mode.upper(),
        use_tabular_meta=use_tabular_meta,
        use_image=use_image,
        use_redundancy=use_redundancy,
        date_dim=dims["date_dim"],
        cat_cardinalities=tuple(dims["cat_cardinalities"]),
        image_dim=dims["image_dim"],
        attr_dim=dims["attr_dim"],
        redundancy_dim=dims["redundancy_dim"],
        early_sales_dim=dims["early_sales_dim"],
        img_proj_dim=img_proj_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        forecast_loss_scale=dims["forecast_loss_scale"],
        forecast_loss_type=forecast_loss_type,
        survival_weight=survival_weight,
        rank_weight=rank_weight,
        rank_sigma=rank_sigma,
        lr=lr,
        weight_decay=weight_decay,
        scheduler=scheduler,
        max_epochs=max_epochs,
    )

    assert datamodule.preprocessor is not None
    resolved_version = model_version or (
        f"{run_name}-dev-synthetic-v0" if synthetic else f"{run_name}-v1"
    )
    datamodule.preprocessor.model_version = resolved_version
    datamodule.preprocessor.is_synthetic_dev = bool(synthetic)

    module = MultimodalFusionModule(
        config=config,
        preprocessor_state=datamodule.preprocessor.to_dict(),
    )

    ckpt_dir = Path(checkpoint_dir) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="best-{epoch:02d}",
        monitor="val/composite",
        mode="max",
        save_top_k=1,
    )
    early_cb = EarlyStopping(
        monitor="val/composite",
        mode="max",
        patience=patience,
        min_delta=1e-4,
    )
    callbacks: list[Any] = [ckpt_cb, early_cb]

    if use_wandb:
        logger: Any = WandbLogger(project=wandb_project, name=run_name, log_model=False)
        callbacks.append(LearningRateMonitor(logging_interval="epoch"))
    else:
        logger = CSVLogger(save_dir="artifacts/logs/d4", name=run_name)

    trainer = L.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        devices=1,
        logger=logger,
        callbacks=callbacks,
        gradient_clip_val=1.0,
        deterministic=False,
        enable_progress_bar=True,
        log_every_n_steps=max(1, min(20, len(datamodule.train_dataloader()))),
    )
    trainer.fit(module, datamodule=datamodule)

    best_ckpt = Path(ckpt_cb.best_model_path) if ckpt_cb.best_model_path else None
    if best_ckpt is not None and best_ckpt.is_file():
        module = MultimodalFusionModule.load_from_checkpoint(str(best_ckpt))

    if eval_split == "test":
        datamodule.setup("test")
        eval_loader = datamodule.test_dataloader()
    else:
        eval_loader = datamodule.val_dataloader()

    metrics = evaluate_module(module, eval_loader, use_exact_d2_cindex=exact_d2_cindex)
    result = {
        "model": run_name,
        "model_version": resolved_version,
        "is_synthetic_dev": bool(synthetic),
        "split": eval_split,
        "mode": mode.upper(),
        "k_weeks": k_weeks if mode.upper() == "B" else 0,
        "use_tabular_meta": use_tabular_meta,
        "use_image": use_image,
        "use_redundancy": use_redundancy,
        **metrics,
        "checkpoint": str(best_ckpt) if best_ckpt else "",
    }
    if best_ckpt is not None and best_ckpt.is_file():
        manifest = {
            "model_version": resolved_version,
            "is_synthetic_dev": bool(synthetic),
            "note": (
                "SYNTHETIC DEV INTEGRATION CHECKPOINT ONLY — not trained on real H&M data and must NOT be used for evaluation."
                if synthetic
                else "Trained on H&M chronological product-group split."
            ),
            "checkpoint_file": best_ckpt.name,
            "checkpoint_sha256": _sha256_file(best_ckpt),
            "feature_schema": module.feature_schema,
            "config": module.config.to_dict(),
            "metrics": metrics,
        }
        (ckpt_dir / "checkpoint_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
    return module, result, best_ckpt


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train D4 Multimodal Fusion Network (PyTorch Lightning)")
    p.add_argument("--run-name", "--run_name", dest="run_name", default="d4_fusion")
    p.add_argument("--mode", choices=["A", "B"], default="A")
    p.add_argument("--k-weeks", "--k_weeks", dest="k_weeks", type=int, default=DEFAULT_K_WEEKS)
    p.add_argument("--use-tabular-meta", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-image", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use-redundancy", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--d3-image-path", "--d3_image_path", dest="d3_image_path", type=Path, default=DEFAULT_D3_IMAGE_PATH)
    p.add_argument(
        "--d3-redundancy-path",
        "--d3_redundancy_path",
        dest="d3_redundancy_path",
        type=Path,
        default=DEFAULT_D3_REDUNDANCY_PATH,
    )

    p.add_argument("--hidden-dim", "--hidden_dim", dest="hidden_dim", type=int, default=192)
    p.add_argument("--num-layers", "--num_layers", dest="num_layers", type=int, default=2)
    p.add_argument("--img-proj-dim", "--img_proj_dim", dest="img_proj_dim", type=int, default=96)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", "--weight_decay", dest="weight_decay", type=float, default=1e-4)
    p.add_argument("--scheduler", choices=["cosine", "plateau", "none"], default="cosine")
    p.add_argument(
        "--forecast-loss-type",
        "--forecast_loss_type",
        dest="forecast_loss_type",
        choices=["l1", "smooth_l1"],
        default="l1",
    )
    p.add_argument("--survival-weight", "--survival_weight", dest="survival_weight", type=float, default=0.5)
    p.add_argument("--rank-weight", "--rank_weight", dest="rank_weight", type=float, default=0.1)
    p.add_argument("--rank-sigma", "--rank_sigma", dest="rank_sigma", type=float, default=5.0)
    p.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=256)
    p.add_argument("--epochs", "--max_epochs", dest="epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=0)

    p.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--wandb-project", "--wandb_project", dest="wandb_project", default="fashion-forensics-dl")
    p.add_argument(
        "--checkpoint-dir",
        "--checkpoint_dir",
        dest="checkpoint_dir",
        type=Path,
        default=Path("artifacts/checkpoints/d4"),
    )
    p.add_argument("--eval-split", "--eval_split", dest="eval_split", choices=["validation", "test"], default="validation")
    p.add_argument("--fast-cindex", action="store_true", help="Use fast sksurv C-index instead of D2 loop")
    p.add_argument("--output-csv", "--output_csv", dest="output_csv", type=Path, default=None)
    p.add_argument("--model-version", "--model_version", dest="model_version", default=None)
    p.add_argument("--synthetic", action="store_true", help="Run smoke test on synthetic data")
    p.add_argument("--synthetic-img-dim", type=int, default=32)
    p.add_argument("--synthetic-attr-dim", type=int, default=10)
    p.add_argument("--synthetic-type-dim", type=int, default=None, help="Explicit product_type prob dim (e.g. 45)")
    p.add_argument("--synthetic-colour-dim", type=int, default=None, help="Explicit colour prob dim (e.g. 36)")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    _, result, _ = run_training(
        run_name=args.run_name,
        mode=args.mode,
        k_weeks=args.k_weeks,
        use_tabular_meta=args.use_tabular_meta,
        use_image=args.use_image,
        use_redundancy=args.use_redundancy,
        d3_image_path=args.d3_image_path,
        d3_redundancy_path=args.d3_redundancy_path,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        img_proj_dim=args.img_proj_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        scheduler=args.scheduler,
        forecast_loss_type=args.forecast_loss_type,
        survival_weight=args.survival_weight,
        rank_weight=args.rank_weight,
        rank_sigma=args.rank_sigma,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        num_workers=args.num_workers,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        checkpoint_dir=args.checkpoint_dir,
        eval_split=args.eval_split,
        exact_d2_cindex=not args.fast_cindex,
        synthetic=args.synthetic,
        synthetic_img_dim=args.synthetic_img_dim,
        synthetic_attr_dim=args.synthetic_attr_dim,
        synthetic_type_dim=args.synthetic_type_dim,
        synthetic_colour_dim=args.synthetic_colour_dim,
        model_version=args.model_version,
    )

    print("\n=== D4 Evaluation Result ===")
    print(json.dumps(result, indent=2))

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([result]).to_csv(args.output_csv, index=False)
        print(f"Saved results to {args.output_csv}")


if __name__ == "__main__":
    main()
