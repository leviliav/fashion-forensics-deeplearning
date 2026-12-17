"""Unit and integration-contract tests for D4 multimodal fusion model (no DVC pull needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluation.lgbm_baseline import META_COLUMNS
from src.evaluation.metrics import concordance_index
from src.models.ablation import attach_baseline_gaps, load_d2_baseline_benchmarks, run_ablation_suite, AblationSpec
from src.models.dataset import (
    CANONICAL_REDUNDANCY_COLUMNS,
    DEFAULT_CUTOFFS,
    FeaturePreprocessor,
    MultimodalDataModule,
    build_split_arrays,
    load_d3_image_features,
    load_d3_redundancy_features,
)
from src.models.fusion_net import FusionConfig, MultimodalFusionModule
from src.models.survival import (
    DEFAULT_SURVIVAL_BIN_EDGES,
    discrete_survival_nll,
    encode_survival_targets,
    hazards_to_survival_curve,
    pairwise_ranking_loss,
    survival_curve_to_expected_weeks,
    survival_curve_to_median_weeks,
)
from src.models.train import make_synthetic_dataset, run_training


def test_discrete_survival_encoding_event_and_censoring() -> None:
    edges = (1.0, 2.0, 4.0, 8.0, 16.0)
    durations = np.array([1.0, 3.0, 6.0, 12.0])
    events = np.array([True, False, True, False])

    targets, masks = encode_survival_targets(durations, events, edges)
    assert targets.shape == (4, 4)
    assert masks.shape == (4, 4)

    # Row 0: died in bin 0 ([1, 2))
    np.testing.assert_array_equal(targets[0], [1, 0, 0, 0])
    np.testing.assert_array_equal(masks[0], [1, 0, 0, 0])
    # Row 1: censored in bin 1 ([2, 4)) -> survived bins 0 and 1
    np.testing.assert_array_equal(targets[1], [0, 0, 0, 0])
    np.testing.assert_array_equal(masks[1], [1, 1, 0, 0])
    # Row 2: died in bin 2 ([4, 8))
    np.testing.assert_array_equal(targets[2], [0, 0, 1, 0])
    np.testing.assert_array_equal(masks[2], [1, 1, 1, 0])
    # Row 3: censored in bin 3 ([8, 16))
    np.testing.assert_array_equal(targets[3], [0, 0, 0, 0])
    np.testing.assert_array_equal(masks[3], [1, 1, 1, 1])

    logits = torch.zeros((4, 4), dtype=torch.float32)
    loss = discrete_survival_nll(logits, torch.from_numpy(targets), torch.from_numpy(masks))
    assert torch.isfinite(loss)
    assert float(loss) > 0.0


def test_survival_curve_monotonic_and_direction_matches_c_index() -> None:
    edges = torch.tensor(DEFAULT_SURVIVAL_BIN_EDGES, dtype=torch.float32)
    num_bins = len(DEFAULT_SURVIVAL_BIN_EDGES) - 1
    # Row 0: high hazard (dies fast), Row 1: medium, Row 2: very low hazard (long lifespan)
    logits = torch.tensor(
        [
            [2.0] * num_bins,
            [-1.5] * num_bins,
            [-5.0] * num_bins,
        ],
        dtype=torch.float32,
    )
    surv = hazards_to_survival_curve(logits)
    # Survival probability must be monotonically non-increasing across time bins
    assert torch.all(surv[:, 1:] <= surv[:, :-1] + 1e-6)

    expected = survival_curve_to_expected_weeks(surv, edges).numpy()
    medians = survival_curve_to_median_weeks(surv.numpy(), DEFAULT_SURVIVAL_BIN_EDGES)
    assert expected[0] < expected[1] < expected[2]
    assert medians[0] < medians[1] < medians[2]

    c_idx = concordance_index(
        durations=[2.0, 15.0, 50.0],
        predicted_risk_or_lifespan=expected,
        events=[True, True, False],
        higher_is_longer_lifespan=True,
    )
    assert c_idx == pytest.approx(1.0)

    rank_loss = pairwise_ranking_loss(
        torch.tensor(expected, dtype=torch.float32),
        torch.tensor([2.0, 15.0, 50.0], dtype=torch.float32),
        torch.tensor([True, True, False]),
    )
    assert torch.isfinite(rank_loss)


def _make_leakage_panel(future_units: int):
    weeks = pd.date_range("2019-07-01", "2019-12-30", freq="7D")
    panel = pd.DataFrame(
        {
            "article_id": "0000000001",
            "week_start": weeks,
            "age_week": range(len(weeks)),
            "units_sold": [6 if w < pd.Timestamp("2019-09-09") else future_units for w in weeks],
        }
    )
    articles = pd.DataFrame(
        {
            "article_id": ["0000000001"],
            "split": ["train"],
            "first_sale_date": [weeks[0]],
            "product_type_name": ["Dress"],
        }
    )
    meta = pd.DataFrame(
        [{"article_id": "0000000001", **{col: "Dress" for col in META_COLUMNS}}]
    )
    return panel, articles, meta


@pytest.mark.parametrize("mode", ["A", "B"])
def test_mode_a_and_mode_b_have_no_future_leakage(mode: str) -> None:
    """Sales on or after train cutoff must not change features, targets, masks, or labels."""
    p0, a0, m0 = _make_leakage_panel(future_units=0)
    p1, a1, m1 = _make_leakage_panel(future_units=9999)

    s0 = build_split_arrays(p0, a0, m0, "train", mode=mode, k_weeks=4, cutoffs=DEFAULT_CUTOFFS)
    s1 = build_split_arrays(p1, a1, m1, "train", mode=mode, k_weeks=4, cutoffs=DEFAULT_CUTOFFS)

    np.testing.assert_array_equal(s0.date_features, s1.date_features)
    np.testing.assert_array_equal(s0.forecast_targets, s1.forecast_targets)
    np.testing.assert_array_equal(s0.forecast_masks, s1.forecast_masks)
    np.testing.assert_array_equal(s0.durations, s1.durations)
    np.testing.assert_array_equal(s0.events, s1.events)
    if mode == "B":
        assert s0.early_sales_features is not None and s1.early_sales_features is not None
        np.testing.assert_array_equal(s0.early_sales_features, s1.early_sales_features)


def test_preprocessor_categories_learned_from_training_only() -> None:
    (panel, articles, meta), d3_img, d3_red = make_synthetic_dataset(n_train=30, n_val=10, n_test=0, seed=7)
    # Inject a brand-new unseen colour strictly in validation
    val_ids = set(articles.loc[articles["split"] == "validation", "article_id"])
    meta.loc[meta["article_id"].isin(val_ids), "colour_group_name"] = "UltraNeonUnseen"

    train_arr = build_split_arrays(panel, articles, meta, "train", d3_image=d3_img, d3_redundancy=d3_red)
    val_arr = build_split_arrays(panel, articles, meta, "validation", d3_image=d3_img, d3_redundancy=d3_red)

    prep = FeaturePreprocessor().fit(train_arr)
    assert "UltraNeonUnseen" not in prep.cat_vocabs["colour_group_name"]

    val_encoded = prep.encode_categories(val_arr.meta_raw)
    colour_col_idx = META_COLUMNS.index("colour_group_name")
    assert np.all(val_encoded[:, colour_col_idx] == 0)

    # Round-trip serialization for D5 checkpoint loading
    restored = FeaturePreprocessor.from_dict(prep.to_dict())
    assert restored.cat_vocabs == prep.cat_vocabs
    assert restored.forecast_loss_scale == pytest.approx(prep.forecast_loss_scale)


def test_d3_parquet_loaders_support_list_and_wide_formats(tmp_path) -> None:
    # Option 1: list column `image_embedding` + list attribute probs
    list_df = pd.DataFrame(
        {
            "article_id": [108775015, 108775044],
            "image_embedding": [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
            "pred_product_type_probs": [[0.8, 0.2], [0.1, 0.9]],
            "pred_colour_probs": [[0.7, 0.3], [0.4, 0.6]],
        }
    )
    list_path = tmp_path / "d3_list.parquet"
    list_df.to_parquet(list_path, index=False)
    idx, emb, attrs = load_d3_image_features(list_path)
    assert list(idx) == ["0108775015", "0108775044"]
    assert emb.shape == (2, 4)
    assert attrs is not None and attrs.shape == (2, 4)

    # Option 2: wide columns `emb_0..emb_2` + `pred_type_*`
    wide_df = pd.DataFrame(
        {
            "article_id": ["0108775015", "0108775044"],
            "emb_0": [0.1, 0.4],
            "emb_1": [0.2, 0.5],
            "emb_2": [0.3, 0.6],
            "pred_type_0": [0.9, 0.1],
            "pred_type_1": [0.1, 0.9],
        }
    )
    wide_path = tmp_path / "d3_wide.parquet"
    wide_df.to_parquet(wide_path, index=False)
    idx2, emb2, attrs2 = load_d3_image_features(wide_path)
    assert list(idx2) == ["0108775015", "0108775044"]
    assert emb2.shape == (2, 3)
    assert attrs2 is not None and attrs2.shape == (2, 2)

    # Redundancy file — canonical 4 columns given in scrambled order must be reordered canonically
    canon_df = pd.DataFrame(
        {
            "article_id": [108775015, 108775044],
            "num_earlier_candidates": [120, 450],
            "visual_redundancy_score": [0.71, 0.85],
            "max_cosine_similarity": [0.80, 0.92],
            "mean_topk_cosine_similarity": [0.62, 0.78],
        }
    )
    canon_path = tmp_path / "d3_red_canon.parquet"
    canon_df.to_parquet(canon_path, index=False)
    r_idx, r_mat, r_cols = load_d3_redundancy_features(canon_path)
    assert list(r_idx) == ["0108775015", "0108775044"]
    assert r_mat.shape == (2, 4)
    assert r_cols == list(CANONICAL_REDUNDANCY_COLUMNS)
    np.testing.assert_allclose(r_mat[0], [0.80, 0.62, 0.71, 120.0], atol=1e-5)

    # Redundancy file — 4-element list column `redundancy_features`
    red_list_df = pd.DataFrame(
        {
            "article_id": ["0108775015", "0108775044"],
            "redundancy_features": [[0.80, 0.62, 0.71, 120.0], [0.92, 0.78, 0.85, 450.0]],
        }
    )
    red_list_path = tmp_path / "d3_red_list.parquet"
    red_list_df.to_parquet(red_list_path, index=False)
    rl_idx, rl_mat, rl_cols = load_d3_redundancy_features(red_list_path)
    assert list(rl_idx) == ["0108775015", "0108775044"]
    assert rl_cols == list(CANONICAL_REDUNDANCY_COLUMNS)
    np.testing.assert_allclose(rl_mat, r_mat, atol=1e-5)

    # Legacy fallback redundancy file
    red_df = pd.DataFrame(
        {
            "article_id": [108775015, 108775044],
            "redundancy_score": [0.42, 0.88],
            "sim_top5_mean": [0.39, 0.81],
        }
    )
    red_path = tmp_path / "d3_red.parquet"
    red_df.to_parquet(red_path, index=False)
    leg_idx, leg_mat, leg_cols = load_d3_redundancy_features(red_path)
    assert list(leg_idx) == ["0108775015", "0108775044"]
    assert leg_mat.shape == (2, 2)
    assert set(leg_cols) == {"redundancy_score", "sim_top5_mean"}


@pytest.mark.parametrize(
    "mode,use_meta,use_image,use_red",
    [
        ("A", True, False, False),
        ("A", True, True, False),
        ("A", True, False, True),
        ("A", True, True, True),
        ("A", False, True, True),  # App-ready Mode A (photo + date + redundancy)
        ("B", True, True, True),
        ("B", False, True, True),  # App-ready Mode B
    ],
)
def test_all_ablation_combinations_forward_and_predict(
    mode: str, use_meta: bool, use_image: bool, use_red: bool
) -> None:
    preloaded, d3_img, d3_red = make_synthetic_dataset(n_train=40, n_val=20, n_test=0, seed=11)
    dm = MultimodalDataModule(
        mode=mode,
        k_weeks=4,
        use_image=use_image,
        use_redundancy=use_red,
        batch_size=16,
        preloaded_data=preloaded,
        preloaded_d3_image=d3_img if use_image else None,
        preloaded_d3_redundancy=d3_red if use_red else None,
    )
    dm.setup("fit")
    dims = dm.input_dims
    cfg = FusionConfig(
        mode=mode,
        use_tabular_meta=use_meta,
        use_image=use_image,
        use_redundancy=use_red,
        date_dim=dims["date_dim"],
        cat_cardinalities=tuple(dims["cat_cardinalities"]),
        image_dim=dims["image_dim"],
        attr_dim=dims["attr_dim"],
        redundancy_dim=dims["redundancy_dim"],
        early_sales_dim=dims["early_sales_dim"],
        hidden_dim=32,
        num_layers=1,
        forecast_loss_scale=dims["forecast_loss_scale"],
    )
    model = MultimodalFusionModule(cfg)
    batch = next(iter(dm.val_dataloader()))
    pred_units, hazard_logits = model(batch)
    bs = batch["date"].shape[0]
    assert pred_units.shape == (bs, 6)
    assert hazard_logits.shape == (bs, len(cfg.bin_edges) - 1)
    assert torch.all(pred_units >= 0.0)
    assert torch.isfinite(pred_units).all() and torch.isfinite(hazard_logits).all()

    preds = model.predict_batch(batch)
    assert preds["forecast_weekly"].shape == (bs, 6)
    assert preds["forecast_6week_total"].shape == (bs,)
    assert preds["expected_lifespan_weeks"].shape == (bs,)
    assert preds["median_lifespan_weeks"].shape == (bs,)
    assert np.all(preds["expected_lifespan_weeks"] > 0.0)


def test_end_to_end_training_and_ablation_suite(tmp_path) -> None:
    module, result, ckpt = run_training(
        run_name="smoke_modeA_full",
        mode="A",
        use_tabular_meta=True,
        use_image=True,
        use_redundancy=True,
        hidden_dim=32,
        num_layers=1,
        batch_size=32,
        max_epochs=2,
        patience=2,
        use_wandb=False,
        checkpoint_dir=tmp_path / "ckpts",
        exact_d2_cindex=True,
        synthetic=True,
    )
    assert ckpt is not None and ckpt.is_file()
    assert np.isfinite(result["wape_weekly"]) and result["wape_weekly"] >= 0.0
    assert np.isfinite(result["c_index"]) and 0.0 <= result["c_index"] <= 1.0
    assert module.preprocessor_state is not None

    # Verify ablation runner + D2 gap calculation end-to-end
    specs = (
        AblationSpec("syn_modeA_tab", "A", True, False, False),
        AblationSpec("syn_modeA_full", "A", True, True, True),
        AblationSpec("syn_modeB_full", "B", True, True, True),
    )
    out_csv = tmp_path / "ablation.csv"
    out_md = tmp_path / "ablation.md"
    table = run_ablation_suite(
        specs=specs,
        out_csv=out_csv,
        out_md=out_md,
        synthetic=True,
        exact_d2_cindex=True,
        train_kwargs={
            "hidden_dim": 32,
            "num_layers": 1,
            "batch_size": 32,
            "max_epochs": 2,
            "patience": 2,
            "checkpoint_dir": tmp_path / "ablation_ckpts",
            "use_wandb": False,
        },
    )
    assert out_csv.is_file() and out_md.is_file()
    assert len(table) == 3

    benchmarks = load_d2_baseline_benchmarks()
    gapped = attach_baseline_gaps(table, benchmarks)
    if "d2_best_lgbm_wape_weekly" in benchmarks:
        assert "gap_vs_lgbm_wape" in gapped.columns
    if "d2_rsf_c_index" in benchmarks:
        assert "gap_vs_rsf_c_index" in gapped.columns


def test_mode_a_app_full_checkpoint_schema_and_predict_from_raw(tmp_path) -> None:
    """Verify Mode A app_full checkpoint saves full preprocessor_state & schema for D5."""
    import json

    module, result, ckpt = run_training(
        run_name="d4_modeA_app_full",
        mode="A",
        use_tabular_meta=False,
        use_image=True,
        use_redundancy=True,
        hidden_dim=32,
        num_layers=1,
        batch_size=32,
        max_epochs=2,
        patience=2,
        use_wandb=False,
        checkpoint_dir=tmp_path / "ckpts",
        exact_d2_cindex=True,
        synthetic=True,
        synthetic_img_dim=64,
        synthetic_type_dim=45,
        synthetic_colour_dim=36,
    )
    assert ckpt is not None and ckpt.is_file()
    manifest_path = ckpt.parent / "checkpoint_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["is_synthetic_dev"] is True
    assert manifest["feature_schema"]["use_tabular_meta"] is False
    assert manifest["feature_schema"]["use_image"] is True
    assert manifest["feature_schema"]["use_redundancy"] is True
    assert manifest["feature_schema"]["image_dim"] == 64
    assert manifest["feature_schema"]["attr_dim"] == 81
    assert manifest["feature_schema"]["attr_columns"][0] == "pred_product_type_probs[0]"
    assert manifest["feature_schema"]["attr_columns"][44] == "pred_product_type_probs[44]"
    assert manifest["feature_schema"]["attr_columns"][45] == "pred_colour_probs[0]"
    assert manifest["feature_schema"]["attr_columns"][80] == "pred_colour_probs[35]"
    assert manifest["feature_schema"]["redundancy_dim"] == 4
    assert manifest["feature_schema"]["redundancy_columns"] == list(CANONICAL_REDUNDANCY_COLUMNS)

    # Reload strictly from checkpoint file (as D5 adapter will do)
    reloaded = MultimodalFusionModule.load_from_checkpoint(str(ckpt))
    schema = reloaded.feature_schema
    assert schema["image_dim"] == 64
    assert schema["attr_dim"] == 81
    assert schema["redundancy_dim"] == 4
    assert schema["redundancy_columns"] == list(CANONICAL_REDUNDANCY_COLUMNS)
    assert len(schema["date_columns"]) == 8
    assert reloaded.preprocessor_state is not None

    # Single-product raw inference (D5 Streamlit flow)
    rng = np.random.default_rng(123)
    raw_emb = rng.normal(size=64).astype(np.float32)
    raw_attr = rng.uniform(size=81).astype(np.float32)
    raw_red = [0.82, 0.71, 0.76, 150.0]
    single_out = reloaded.predict_from_raw(
        launch_dates="2020-04-15",
        image_embeddings=raw_emb,
        pred_attrs=raw_attr,
        redundancy=raw_red,
    )
    assert single_out["forecast_weekly"].shape == (1, 6)
    assert single_out["forecast_6week_total"].shape == (1,)
    assert single_out["expected_lifespan_weeks"].shape == (1,)
    assert single_out["median_lifespan_weeks"].shape == (1,)
    assert np.all(single_out["forecast_weekly"] >= 0.0)

    # Batch inference must match single-product prediction and reject wrong dimensions
    batch_out = reloaded.predict_from_raw(
        launch_dates=["2020-04-15", "2020-06-01"],
        image_embeddings=np.vstack([raw_emb, raw_emb * 2.0]),
        pred_attrs=np.vstack([raw_attr, raw_attr]),
        redundancy=[raw_red, [0.55, 0.48, 0.51, 320.0]],
    )
    assert batch_out["forecast_weekly"].shape == (2, 6)
    np.testing.assert_allclose(batch_out["forecast_weekly"][0], single_out["forecast_weekly"][0], atol=1e-5)

    with pytest.raises(ValueError, match="Expected image_embeddings dim 64"):
        reloaded.predict_from_raw(
            launch_dates="2020-04-15",
            image_embeddings=np.zeros(16, dtype=np.float32),
            pred_attrs=raw_attr,
            redundancy=raw_red,
        )

    with pytest.raises(ValueError, match="Expected redundancy dim 4"):
        reloaded.predict_from_raw(
            launch_dates="2020-04-15",
            image_embeddings=raw_emb,
            pred_attrs=raw_attr,
            redundancy=0.42,
        )

