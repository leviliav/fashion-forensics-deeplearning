"""D4 Multimodal Fusion Network & PyTorch Lightning Module.

Combines image embeddings, predicted visual attributes, launch-date features,
redundancy score(s), optional catalog metadata, and optional Mode B early sales
through a regularized residual MLP with two heads:
  1. 6-week demand forecast head (scale-normalized masked L1 loss -> aligned with WAPE)
  2. Discrete-time survival head (right-censored NLL + optional pairwise ranking -> C-index)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import lightning as L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.evaluation.metrics import (
    bias,
    concordance_index,
    mae,
    wape,
    zero_week_fraction,
)
from src.models.survival import (
    DEFAULT_SURVIVAL_BIN_EDGES,
    discrete_survival_nll,
    hazards_to_survival_curve,
    pairwise_ranking_loss,
    survival_curve_to_expected_weeks,
    survival_curve_to_median_weeks,
)

try:
    from sksurv.metrics import concordance_index_censored as _fast_c_index_censored
except ImportError:  # pragma: no cover
    _fast_c_index_censored = None


def fast_c_index(durations: np.ndarray, expected_lifespan: np.ndarray, events: np.ndarray) -> float:
    """Fast O(n log n) Harrell C-index for epoch validation; falls back to D2's implementation."""
    if _fast_c_index_censored is not None:
        # sksurv expects higher risk = shorter lifespan, so negate expected_lifespan
        c_idx = _fast_c_index_censored(
            np.asarray(events, dtype=bool),
            np.asarray(durations, dtype=float),
            -np.asarray(expected_lifespan, dtype=float),
        )[0]
        return float(c_idx)
    return concordance_index(durations, expected_lifespan, events, higher_is_longer_lifespan=True)


@dataclass
class FusionConfig:
    """Hyperparameters and ablation switches for D4 Multimodal Fusion Network."""

    # Mode & ablation switches
    mode: str = "A"
    use_tabular_meta: bool = True
    use_image: bool = False
    use_redundancy: bool = False

    # Input dimensions (auto-populated from MultimodalDataModule.input_dims)
    date_dim: int = 8
    cat_cardinalities: tuple[int, ...] = ()
    image_dim: int = 0
    attr_dim: int = 0
    redundancy_dim: int = 0
    early_sales_dim: int = 0

    # Architecture
    date_proj_dim: int = 32
    meta_proj_dim: int = 64
    img_proj_dim: int = 96
    attr_proj_dim: int = 32
    redundancy_proj_dim: int = 16
    early_proj_dim: int = 32
    hidden_dim: int = 192
    num_layers: int = 2
    dropout: float = 0.25
    forecast_horizon: int = 6
    bin_edges: tuple[float, ...] = DEFAULT_SURVIVAL_BIN_EDGES

    # Loss & optimization
    forecast_loss_scale: float = 15.0
    forecast_loss_type: str = "l1"  # "l1" (aligns directly with WAPE) or "smooth_l1"
    survival_weight: float = 0.5
    rank_weight: float = 0.1
    rank_sigma: float = 5.0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    scheduler: str = "cosine"  # "cosine" | "plateau" | "none"
    max_epochs: int = 40

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class MultimodalFusionNet(nn.Module):
    """Modular PyTorch fusion architecture supporting all D4 ablations and Mode A/B."""

    def __init__(self, config: FusionConfig):
        super().__init__()
        self.config = config
        num_bins = len(config.bin_edges) - 1

        fusion_in_dim = 0

        # 1. Launch-date encoder (always active)
        self.date_encoder = nn.Sequential(
            nn.Linear(config.date_dim, config.date_proj_dim),
            nn.LayerNorm(config.date_proj_dim),
            nn.GELU(),
        )
        fusion_in_dim += config.date_proj_dim

        # 2. Optional catalog metadata categorical embeddings
        self.cat_embeddings: nn.ModuleList | None = None
        self.meta_encoder: nn.Module | None = None
        if config.use_tabular_meta and len(config.cat_cardinalities) > 0:
            self.cat_embeddings = nn.ModuleList()
            emb_total = 0
            for cardinality in config.cat_cardinalities:
                emb_dim = min(32, max(4, int(round(cardinality**0.5 * 2))))
                self.cat_embeddings.append(nn.Embedding(cardinality, emb_dim, padding_idx=0))
                emb_total += emb_dim
            self.meta_encoder = nn.Sequential(
                nn.Linear(emb_total, config.meta_proj_dim),
                nn.LayerNorm(config.meta_proj_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            fusion_in_dim += config.meta_proj_dim

        # 3. Optional D3 image embedding + predicted visual attributes
        self.image_encoder: nn.Module | None = None
        self.attr_encoder: nn.Module | None = None
        if config.use_image and config.image_dim > 0:
            self.image_encoder = nn.Sequential(
                nn.LayerNorm(config.image_dim),
                nn.Linear(config.image_dim, config.img_proj_dim),
                nn.LayerNorm(config.img_proj_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            fusion_in_dim += config.img_proj_dim
        if config.use_image and config.attr_dim > 0:
            self.attr_encoder = nn.Sequential(
                nn.Linear(config.attr_dim, config.attr_proj_dim),
                nn.LayerNorm(config.attr_proj_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            fusion_in_dim += config.attr_proj_dim

        # 4. Optional D3 leak-free redundancy score(s)
        self.redundancy_encoder: nn.Module | None = None
        if config.use_redundancy and config.redundancy_dim > 0:
            self.redundancy_encoder = nn.Sequential(
                nn.Linear(config.redundancy_dim, config.redundancy_proj_dim),
                nn.LayerNorm(config.redundancy_proj_dim),
                nn.GELU(),
            )
            fusion_in_dim += config.redundancy_proj_dim

        # 5. Optional Mode B early-sales encoder
        self.early_encoder: nn.Module | None = None
        if config.mode.upper() == "B" and config.early_sales_dim > 0:
            self.early_encoder = nn.Sequential(
                nn.Linear(config.early_sales_dim, config.early_proj_dim),
                nn.LayerNorm(config.early_proj_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            fusion_in_dim += config.early_proj_dim

        # Shared fusion trunk
        self.input_proj = nn.Sequential(
            nn.Linear(fusion_in_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.blocks = nn.ModuleList(
            [_ResidualMLPBlock(config.hidden_dim, config.dropout) for _ in range(config.num_layers)]
        )
        self.final_norm = nn.LayerNorm(config.hidden_dim)

        # Head 1: 6-week forecast (non-negative units via Softplus)
        head_dim = max(32, config.hidden_dim // 2)
        self.forecast_head = nn.Sequential(
            nn.Linear(config.hidden_dim, head_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(head_dim, config.forecast_horizon),
        )

        # Head 2: Discrete-time survival hazards (K weekly bins)
        self.survival_head = nn.Sequential(
            nn.Linear(config.hidden_dim, head_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(head_dim, num_bins),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(forecast_units, hazard_logits)` of shapes `(B, 6)` and `(B, K)`."""
        parts: list[torch.Tensor] = [self.date_encoder(batch["date"])]

        if self.cat_embeddings is not None and self.meta_encoder is not None:
            meta_cat = batch["meta_cat"]
            cat_vecs = [emb(meta_cat[:, idx]) for idx, emb in enumerate(self.cat_embeddings)]
            parts.append(self.meta_encoder(torch.cat(cat_vecs, dim=-1)))

        if self.image_encoder is not None:
            parts.append(self.image_encoder(batch["image_emb"]))

        if self.attr_encoder is not None and "pred_attrs" in batch:
            parts.append(self.attr_encoder(batch["pred_attrs"]))

        if self.redundancy_encoder is not None:
            parts.append(self.redundancy_encoder(batch["redundancy"]))

        if self.early_encoder is not None:
            parts.append(self.early_encoder(batch["early_sales"]))

        h = self.input_proj(torch.cat(parts, dim=-1))
        for block in self.blocks:
            h = block(h)
        h = self.final_norm(h)

        forecast_units = F.softplus(self.forecast_head(h))
        hazard_logits = self.survival_head(h)
        return forecast_units, hazard_logits


class MultimodalFusionModule(L.LightningModule):
    """PyTorch Lightning training, validation, and inference wrapper for D4."""

    def __init__(
        self,
        config: FusionConfig | dict[str, Any],
        preprocessor_state: dict[str, Any] | None = None,
    ):
        super().__init__()
        if isinstance(config, dict):
            config = FusionConfig(**config)
        self.config = config
        self.preprocessor_state = preprocessor_state
        self.save_hyperparameters({"config": config.to_dict(), "preprocessor_state": preprocessor_state})

        self.net = MultimodalFusionNet(config)
        self.register_buffer("bin_edges", torch.tensor(config.bin_edges, dtype=torch.float32))
        self._val_outputs: list[dict[str, np.ndarray]] = []

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net(batch)

    def _compute_losses(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pred_units, hazard_logits = self(batch)

        # Masked forecast loss normalized by training-set mean demand (~batch WAPE scale)
        f_mask = batch["forecast_masks"]
        f_target = batch["forecast_targets"]
        denom = f_mask.sum().clamp(min=1.0)
        if self.config.forecast_loss_type == "smooth_l1":
            raw_err = F.smooth_l1_loss(pred_units, f_target, reduction="none", beta=1.0)
        else:
            raw_err = torch.abs(pred_units - f_target)
        forecast_loss = ((raw_err * f_mask).sum() / denom) / max(self.config.forecast_loss_scale, 1e-4)

        # Right-censored discrete-time survival NLL + optional pairwise ranking loss
        surv_nll = discrete_survival_nll(hazard_logits, batch["surv_targets"], batch["surv_masks"])
        surv_curve = hazards_to_survival_curve(hazard_logits)
        expected_weeks = survival_curve_to_expected_weeks(surv_curve, self.bin_edges)

        rank_loss = pred_units.new_tensor(0.0)
        if self.config.rank_weight > 0.0:
            rank_loss = pairwise_ranking_loss(
                expected_weeks,
                batch["durations"],
                batch["events"],
                sigma=self.config.rank_sigma,
            )

        total_loss = (
            forecast_loss
            + self.config.survival_weight * surv_nll
            + self.config.rank_weight * rank_loss
        )
        return {
            "loss": total_loss,
            "forecast_loss": forecast_loss,
            "survival_loss": surv_nll,
            "rank_loss": rank_loss,
            "pred_units": pred_units,
            "expected_weeks": expected_weeks,
            "surv_curve": surv_curve,
        }

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        out = self._compute_losses(batch)
        bs = batch["date"].shape[0]
        self.log("train/loss", out["loss"], on_step=False, on_epoch=True, prog_bar=True, batch_size=bs)
        self.log("train/forecast_loss", out["forecast_loss"], on_step=False, on_epoch=True, batch_size=bs)
        self.log("train/survival_loss", out["survival_loss"], on_step=False, on_epoch=True, batch_size=bs)
        return out["loss"]

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        out = self._compute_losses(batch)
        bs = batch["date"].shape[0]
        self.log("val/loss", out["loss"], on_step=False, on_epoch=True, prog_bar=True, batch_size=bs)
        self.log("val/forecast_loss", out["forecast_loss"], on_step=False, on_epoch=True, batch_size=bs)
        self.log("val/survival_loss", out["survival_loss"], on_step=False, on_epoch=True, batch_size=bs)

        self._val_outputs.append(
            {
                "pred_units": out["pred_units"].detach().cpu().numpy(),
                "forecast_targets": batch["forecast_targets"].detach().cpu().numpy(),
                "forecast_complete": batch["forecast_complete"].detach().cpu().numpy(),
                "expected_weeks": out["expected_weeks"].detach().cpu().numpy(),
                "durations": batch["durations"].detach().cpu().numpy(),
                "events": batch["events"].detach().cpu().numpy(),
            }
        )

    def on_validation_epoch_end(self) -> None:
        if not self._val_outputs:
            return
        metrics = aggregate_predictions(self._val_outputs, use_exact_d2_cindex=False)
        self._val_outputs.clear()

        self.log("val/wape_weekly", metrics["wape_weekly"], prog_bar=True)
        self.log("val/wape_6week_total", metrics["wape_6week_total"])
        self.log("val/mae_weekly", metrics["mae_weekly"])
        self.log("val/bias_weekly", metrics["bias_weekly"])
        self.log("val/pred_zero_week_fraction", metrics["pred_zero_week_fraction"])
        self.log("val/c_index", metrics["c_index"], prog_bar=True)
        self.log("val/composite", metrics["composite"], prog_bar=True)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        if self.config.scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(self.config.max_epochs, 1), eta_min=self.config.lr * 0.01
            )
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
        if self.config.scheduler == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=3
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "monitor": "val/composite"},
            }
        return optimizer

    @property
    def feature_schema(self) -> dict[str, Any]:
        """Return exact input dimensions, column order, and preprocessing contract for D5."""
        state = self.preprocessor_state or {}
        return {
            "mode": self.config.mode,
            "use_tabular_meta": self.config.use_tabular_meta,
            "use_image": self.config.use_image,
            "use_redundancy": self.config.use_redundancy,
            "model_version": state.get("model_version", ""),
            "is_synthetic_dev": bool(state.get("is_synthetic_dev", False)),
            "date_dim": self.config.date_dim,
            "date_columns": list(state.get("date_columns", ())),
            "image_dim": self.config.image_dim,
            "image_normalization": state.get("image_normalization", "l2"),
            "attr_dim": self.config.attr_dim,
            "attr_columns": list(state.get("attr_columns", ())),
            "attr_format": "float32_softmax_probabilities_recommended_or_logits_not_class_ids",
            "attr_standardized": state.get("attr_scaler") is not None,
            "redundancy_dim": self.config.redundancy_dim,
            "redundancy_columns": list(state.get("redundancy_columns", ())),
            "redundancy_standardized": state.get("redundancy_scaler") is not None,
            "early_sales_dim": self.config.early_sales_dim,
            "early_sales_columns": list(state.get("early_sales_columns", ())),
            "forecast_horizon": self.config.forecast_horizon,
            "survival_bin_edges": list(self.config.bin_edges),
        }

    @torch.no_grad()
    def predict_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
        """Run inference and return forecast + survival curve + expected/median lifespan (for D5)."""
        self.eval()
        device = self.device
        moved = {k: v.to(device) for k, v in batch.items()}
        pred_units, hazard_logits = self(moved)
        surv_curve = hazards_to_survival_curve(hazard_logits)
        expected_weeks = survival_curve_to_expected_weeks(surv_curve, self.bin_edges)

        surv_np = surv_curve.cpu().numpy()
        edges_np = self.bin_edges.cpu().numpy()
        median_weeks = survival_curve_to_median_weeks(surv_np, edges_np)
        forecast_np = pred_units.cpu().numpy()
        return {
            "forecast_weekly": forecast_np,
            "forecast_6week_total": forecast_np.sum(axis=1),
            "expected_lifespan_weeks": expected_weeks.cpu().numpy(),
            "median_lifespan_weeks": median_weeks,
            "survival_curve": surv_np,
            "survival_bin_edges": edges_np[1:],
        }

    @torch.no_grad()
    def predict_from_raw(
        self,
        *,
        launch_dates: Any,
        image_embeddings: np.ndarray | list[float] | None = None,
        pred_attrs: np.ndarray | list[float] | None = None,
        redundancy: np.ndarray | list[float] | float | None = None,
        meta_df: Any = None,
        early_sales_raw: np.ndarray | list[float] | None = None,
    ) -> dict[str, np.ndarray]:
        """Preprocess raw inputs using saved `preprocessor_state` and run `predict_batch`."""
        if self.preprocessor_state is None:
            raise RuntimeError(
                "Checkpoint has no saved `preprocessor_state`; call `predict_batch` with preprocessed tensors."
            )
        from src.models.dataset import FeaturePreprocessor

        prep = FeaturePreprocessor.from_dict(self.preprocessor_state)
        batch = prep.prepare_inference_batch(
            launch_dates=launch_dates,
            image_embeddings=image_embeddings,
            pred_attrs=pred_attrs,
            redundancy=redundancy,
            meta_df=meta_df,
            early_sales_raw=early_sales_raw,
        )
        return self.predict_batch(batch)


def aggregate_predictions(
    batches: list[dict[str, np.ndarray]],
    *,
    use_exact_d2_cindex: bool = True,
) -> dict[str, float]:
    """Evaluate accumulated predictions strictly through D2's metric functions."""
    pred_units = np.concatenate([b["pred_units"] for b in batches], axis=0)
    targets = np.concatenate([b["forecast_targets"] for b in batches], axis=0)
    complete = np.concatenate([b["forecast_complete"] for b in batches], axis=0).astype(bool)
    expected_weeks = np.concatenate([b["expected_weeks"] for b in batches], axis=0)
    durations = np.concatenate([b["durations"] for b in batches], axis=0)
    events = np.concatenate([b["events"] for b in batches], axis=0).astype(bool)

    if np.any(complete):
        y_true = targets[complete]
        y_pred = np.clip(pred_units[complete], 0.0, None)
        wape_weekly = wape(y_true, y_pred)
        wape_6week_total = wape(y_true.sum(axis=1), y_pred.sum(axis=1))
        mae_weekly = mae(y_true, y_pred)
        bias_weekly = bias(y_true, y_pred)
        pred_zero_frac = zero_week_fraction(y_pred)
        actual_zero_frac = zero_week_fraction(y_true)
        forecast_products = int(complete.sum())
    else:
        wape_weekly = float("nan")
        wape_6week_total = float("nan")
        mae_weekly = float("nan")
        bias_weekly = float("nan")
        pred_zero_frac = float("nan")
        actual_zero_frac = float("nan")
        forecast_products = 0

    if events.any() and len(np.unique(durations)) > 1:
        if use_exact_d2_cindex:
            c_idx = concordance_index(
                durations, expected_weeks, events, higher_is_longer_lifespan=True
            )
        else:
            c_idx = fast_c_index(durations, expected_weeks, events)
    else:
        c_idx = float("nan")

    composite = (c_idx - wape_weekly) if np.isfinite(c_idx) and np.isfinite(wape_weekly) else float("-inf")
    return {
        "forecast_products": forecast_products,
        "wape_weekly": float(wape_weekly),
        "wape_6week_total": float(wape_6week_total),
        "mae_weekly": float(mae_weekly),
        "bias_weekly": float(bias_weekly),
        "pred_zero_week_fraction": float(pred_zero_frac),
        "actual_zero_week_fraction": float(actual_zero_frac),
        "survival_products": int(len(durations)),
        "survival_events": int(events.sum()),
        "c_index": float(c_idx),
        "composite": float(composite),
    }


@torch.no_grad()
def evaluate_module(
    module: MultimodalFusionModule,
    dataloader: torch.utils.data.DataLoader,
    *,
    use_exact_d2_cindex: bool = True,
) -> dict[str, float]:
    """Evaluate a trained `MultimodalFusionModule` over a dataloader via D2's metric code."""
    module.eval()
    device = module.device
    collected: list[dict[str, np.ndarray]] = []
    for batch in dataloader:
        moved = {k: v.to(device) for k, v in batch.items()}
        pred_units, hazard_logits = module(moved)
        surv_curve = hazards_to_survival_curve(hazard_logits)
        expected_weeks = survival_curve_to_expected_weeks(surv_curve, module.bin_edges)
        collected.append(
            {
                "pred_units": pred_units.cpu().numpy(),
                "forecast_targets": batch["forecast_targets"].numpy(),
                "forecast_complete": batch["forecast_complete"].numpy(),
                "expected_weeks": expected_weeks.cpu().numpy(),
                "durations": batch["durations"].numpy(),
                "events": batch["events"].numpy(),
            }
        )
    return aggregate_predictions(collected, use_exact_d2_cindex=use_exact_d2_cindex)
