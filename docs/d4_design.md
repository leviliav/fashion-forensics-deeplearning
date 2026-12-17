# D4 Multimodal Fusion Model — Design & Interface Contract

**Owner:** D4 (Multimodal Model)  
**Design Phase Co-owners:** D3, D4, D5  
**Course:** COSC6051001 Deep Learning — Life Cycle and Trend Prediction of H&M Products

---

## 1. Role Summary & Objectives

D4 owns the **Multimodal Fusion Network**, which is specific to the Deep Learning project (not in MLOps). It combines visual features and niche redundancy from **D3** with launch-time and early-sales features from **D1/D2** to predict two targets jointly:

1. **Lifespan (Survival Head):** Predicts how long an `article_id` will keep selling under right-censoring (`w = 4` terminal zero-sales weeks), evaluated by **Harrell's C-index**.
2. **6-Week Demand Forecast (Regression Head):** Predicts weekly `units_sold` over a 6-week product-age horizon, evaluated primarily by **weekly WAPE** (plus 6-week total WAPE, MAE, bias, and zero-week fraction).

### Benchmark Targets (D2 Validation Results)

All D4 models are evaluated on the exact same chronological `product_code`-grouped splits (`configs/splits.yaml`) and metric functions (`src/evaluation/metrics.py`) built by D2:

| Task | Simple Baseline (Must Beat) | Strong Tabular Baseline (Gap to Measure) | Validation Cohort |
| :--- | :--- | :--- | :--- |
| Forecast (weekly WAPE, ages 0–5, lower is better) | Category median: **89.7%** | LightGBM (`regression_l1`): **80.53%** | 8,516 products |
| Lifespan (C-index, higher is better) | Kaplan-Meier: **0.591** | Random Survival Forest: **0.7704** | 10,595 products (1,846 events) |

---

## 2. System & Model Architecture

```mermaid
flowchart LR
    subgraph Inputs["Inputs per article_id"]
        D3Img["D3: Fine-tuned CNN\nimage_embedding + predicted attrs"]
        D3Red["D3: Leak-free\nredundancy_score(s)"]
        D1Date["D1/D2: Launch-date features\n(week sin/cos, month sin/cos, season)"]
        D1Meta["Optional: Tabular metadata\n(6 catalog columns, train vocab only)"]
        D1Early["Mode B only: First k weeks sales\n(ages 0..k-1, strictly < cutoff)"]
    end

    subgraph Encoders["Modality Projection & Normalization"]
        EImg["LayerNorm -> Linear -> LayerNorm -> GELU -> Dropout"]
        ERed["StandardScaler (train-only) -> Linear -> LayerNorm -> GELU"]
        EDate["Linear -> LayerNorm -> GELU"]
        EMeta["Learned Categorical Embeddings -> Linear -> LayerNorm -> GELU"]
        EEarly["log1p + Summary Stats -> StandardScaler -> Linear -> LayerNorm -> GELU"]
    end

    subgraph Fusion["Multimodal Fusion Trunk (PyTorch Lightning)"]
        Concat["Concatenate Active Modalities\n(ablation toggles)"]
        MLP["Residual MLP Blocks\n(Linear -> LayerNorm -> GELU -> Dropout)"]
    end

    subgraph Heads["Multi-Task Output Heads"]
        HForecast["Forecast Head\n6 weekly outputs (Softplus >= 0)\nLoss: Scale-normalized Masked L1"]
        HSurv["Survival Head (Discrete-Time Hazard)\nK time-bin hazards -> S(t), median/expected weeks\nLoss: Censored NLL + optional Pairwise Rank"]
    end

    D3Img --> EImg --> Concat
    D3Red --> ERed --> Concat
    D1Date --> EDate --> Concat
    D1Meta --> EMeta --> Concat
    D1Early --> EEarly --> Concat

    Concat --> MLP
    MLP --> HForecast
    MLP --> HSurv
```

### Key Design Choices

1. **Modality Balancing:** High-dimensional image embeddings (e.g., 512-d or 1280-d) are projected down (e.g., to 64–128-d) with `LayerNorm` before concatenation so low-dimensional scalars (`redundancy_score`, launch-date features) are not drowned out.
2. **Forecast Loss (Scale-Normalized Masked L1):** D2's LightGBM experiment showed `regression_l1` (80.5% WAPE) beats `tweedie` (87.0% WAPE) by 6.5 points. Dividing masked L1 loss by the training-set mean weekly demand directly aligns gradients with WAPE and keeps loss scale ~O(1) alongside survival NLL.
3. **Mask-Based Multi-Task Cohort Alignment:** Validation has 10,595 survival-eligible products vs. 8,516 products with all 6 forecast weeks observed before the cutoff. By masking unobserved forecast weeks (`week_start >= complete_end(split)`), one multi-task model trains without leakage and evaluates on **both exact D2 validation cohorts** without dropping 2,079 survival products.
4. **Discrete-Time Survival Head (Nnet-Survival):** Predicts weekly-bin hazards $h_j = \sigma(z_j)$ across $K$ time bins covering ages 1–104 weeks.
   - Handles right-censoring exactly via masked binary cross-entropy (numerically stable, works at any batch size).
   - Directly outputs survival curve $S(t) = \prod_{m \le t}(1 - h_m)$, expected lifespan (used as ranking score for C-index), and median lifespan in weeks (directly consumable by D5's Streamlit app).
   - Optional differentiable pairwise ranking term (`rank_weight`) tuned via W&B Sweeps.
5. **Regularization & Optimization:** AdamW (weight decay), Dropout, LayerNorm, gradient clipping, CosineAnnealingLR / ReduceLROnPlateau, and EarlyStopping on validation composite score (`val_c_index - val_wape`).

---

## 3. Mode A vs. Mode B Definitions

| Property | Mode A (Pre-Launch) | Mode B (Early-Sales) |
| :--- | :--- | :--- |
| **When used** | Before launch (photo + launch date) | After first `k` weeks of sales (default `k = 4`, peak Spearman `0.845` in D1 EDA) |
| **Extra input** | None | Weekly `units_sold` for `age_week = 0 .. k-1` (`log1p` + sum, mean, max, zero-week fraction, slope) |
| **Forecast target ages** | `age_week = 0 .. 5` (6 weeks) | `age_week = k .. k+5` (next 6 weeks after history window) |
| **Leakage guard** | All target weeks `< complete_end(split)` | All `k` input weeks AND all target weeks `< complete_end(split)` |

---

## 4. D3 -> D4 Interface Contract

To allow D3 and D4 to work in parallel and integrate cleanly, D4 expects D3 to export parquet file(s) with the following contract (default paths under `data/processed/`, overridable via CLI flags):

### A. Image Embeddings & Predicted Attributes (`data/processed/d3_image_features.parquet`)
- **Required key column:** `article_id` (D4 zero-pads to 10-character strings automatically).
- **Embedding columns (either format supported automatically):**
  - **Option 1 (list column):** `image_embedding` containing a fixed-length float array per row; **OR**
  - **Option 2 (wide columns):** float columns named `emb_0`, `emb_1`, ..., `emb_{D-1}`.
- **Predicted attribute columns (optional, auto-detected if present):**
  - Numeric probability/logit columns prefixed with `pred_type_`, `pred_colour_`, `attr_type_`, or `attr_colour_`, **OR** list columns `pred_product_type_probs`, `pred_colour_probs`, **OR** string columns `pred_product_type_name`, `pred_colour_group_name`.

### B. Redundancy Scores (`data/processed/d3_redundancy.parquet`, or merged into the file above)
- **Required key column:** `article_id` (10-digit zero-padded string).
- **Canonical 4-feature order (locked across D3, D4, and D5):**
  1. `max_cosine_similarity`
  2. `mean_topk_cosine_similarity`
  3. `visual_redundancy_score`
  4. `num_earlier_candidates`
  *(Supported as 4 separate numeric columns in any column order — D4 reorders to this canonical order — OR as a 4-element list column `redundancy_features`.)*
- **Strict Anti-Leakage Requirement (D3 responsibility, verified before final ablations):**
  - For every `article_id`, similarity / redundancy MUST be computed strictly against products launched **earlier** (`first_sale_date < input_date`) and never from future launches or future sales.

### C. D4 -> D5 Inference Contract
D4 checkpoints save the full `FeaturePreprocessor` state (scalers, vocabularies, bin edges, exact feature schema, `model_version`, `is_synthetic_dev`) alongside model weights, and export a companion `checkpoint_manifest.json` next to `best-*.ckpt`.

#### Exact Input Feature Order & Preprocessing (`Mode A app_full`: `use_tabular_meta=False, use_image=True, use_redundancy=True`)
1. `batch["date"]` — shape `(B, 8)`, exact order:
   `[launch_week_sin, launch_week_cos, launch_month_sin, launch_month_cos, season_winter, season_spring, season_summer, season_autumn]`
2. `batch["image_emb"]` — shape `(B, 512)` *(confirmed from D3)*: L2-normalized (`emb / max(||emb||_2, 1e-6)`), ordered `emb_0 .. emb_511`.
3. `batch["pred_attrs"]` — shape `(B, 81)` *(confirmed from D3: **45** product type + **36** colour)*: dense **float32 softmax probabilities** — **NOT integer class IDs** — ordered `pred_product_type_probs[0..44]` followed by `pred_colour_probs[0..35]`, standardized with `preprocessor_state["attr_scaler"]`.
4. `batch["redundancy"]` — shape `(B, 4)`, exact canonical order:
   `[max_cosine_similarity, mean_topk_cosine_similarity, visual_redundancy_score, num_earlier_candidates]`, standardized with `preprocessor_state["redundancy_scaler"]`.
5. `batch["meta_cat"]` — not required when `use_tabular_meta=False`.

D5 can inspect `module.feature_schema` directly from any loaded checkpoint, and either:
- call `module.predict_batch(preprocessed_batch)` from D5's own adapter, **OR**
- call `module.predict_from_raw(launch_dates=..., image_embeddings=..., pred_attrs=..., redundancy=...)` to automatically apply the exact saved L2-normalization & scalers.

### D3 Full-Catalog Fallback Tooling

The `scripts/` helpers can export the full image-feature parquet, build chronological
redundancy features, and validate both exports before real-data D4 training. The
export loader must wrap D3's approved checkpoint/model and return `(embedding,
type_logits, colour_logits)` (or the documented probability mapping). Extraction
uses deterministic RGB resize to 224x224 and ImageNet normalization, matching the
current INFO D3 provider; confirm the D3 training preprocessing before using another
model. On CUDA it enables autocast for throughput. Keep the D3 checkpoint and data
out of Git.

```powershell
python -m scripts.extract_d3_full_catalog `
  --model-loader your_d3_loader:load_model `
  --checkpoint path\to\d3_checkpoint.pt `
  --images-dir data/processed/images `
  --image-mapping data/processed/article_processed_image_mapping.parquet `
  --output data/processed/d3_image_features.parquet
python -m scripts.build_d3_redundancy --device auto
python -m scripts.validate_d3_exports
```

The redundancy helper currently defines `visual_redundancy_score` as a weighted
blend of maximum and mean top-k cosine similarity (default 0.5 each). The supplied
INFO D3 inference provider currently sets that field to maximum cosine similarity.
Those formulas must be aligned between D3 extraction, D4 training, and D5 inference
before training or presenting a real checkpoint. The validator checks dimensions,
finite values, article coverage (when DVC panel/split data is available), duplicate
IDs, and chronological `num_earlier_candidates`; without local DVC data, its
coverage check is skipped. No full-catalog export or real-data training has been
performed by this repository snapshot.

#### Output Dictionary (`predict_batch` / `predict_from_raw`)
- `forecast_weekly`: `(B, 6)` array of predicted weekly unit sales
- `forecast_6week_total`: `(B,)` sum of the 6 weekly predictions
- `expected_lifespan_weeks`: `(B,)` area under predicted survival curve
- `median_lifespan_weeks`: `(B,)` interpolated week where survival probability reaches 0.5
- `survival_curve`: `(B, K)` survival probabilities $S(t)$ aligned to `survival_bin_edges`
- `survival_bin_edges`: `(K,)` upper weekly edges of the $K$ survival bins

---

## 5. Required Ablation Matrix

All ablations are controlled via flags on the same PyTorch Lightning model (`src/models/ablation.py`) and logged to `reports/results/d4_ablation_validation.csv` and Weights & Biases:

| Run Name | Mode | `use_tabular_meta` | `use_image` | `use_redundancy` | Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `d4_modeA_tabular_mlp` | A | True | False | False | Tabular-only MLP vs. D2 LightGBM & RSF (runnable before D3) |
| `d4_modeA_meta_redundancy` | A | True | False | True | Effect of adding redundancy without image embedding |
| `d4_modeA_meta_image` | A | True | True | False | Effect of adding fine-tuned CNN without redundancy |
| `d4_modeA_meta_full` | A | True | True | True | Full multimodal + catalog metadata (direct comparison to D2) |
| `d4_modeA_app_full` | A | False | True | True | Pure photo + launch date + redundancy (matches D5 Streamlit app) |
| `d4_modeB_tabular_mlp` | B | True | False | False | Mode B without visual/redundancy features (runnable before D3) |
| `d4_modeB_meta_full` | B | True | True | True | Full multimodal Mode B (with first `k` weeks of sales) |
| `d4_modeB_app_full` | B | False | True | True | App-ready Mode B (photo + date + redundancy + first `k` weeks) |

---

## 6. D3 Backbone Review Checklist (D4 Open-Item Responsibility)

Per Brief Section 11 (*"D3 proposes, D4 reviews"*), D4 checks these items when reviewing D3's backbone choice:
1. Embedding dimensionality fits available GPU memory and avoids overfitting on ~40k–60k training articles (e.g., ConvNeXt-Tiny / EfficientNet-B0 / ResNet-34 / ResNet-50 → 512–1280-d).
2. Fine-tuning was evaluated strictly on the chronological validation split (no product-code overlap with train).
3. Embeddings are extracted deterministically (eval mode, no random augmentation) for train, validation, and test splits, and L2-normalized or documented consistently for FAISS redundancy search.
