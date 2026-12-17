# D5 application implementation notes

## Implemented on `d5/streamlit-app`

- Streamlit Mode A form for product photo and first-sale date (D4 launch-date proxy).
- JPEG, PNG, and WebP validation; 8 MiB and 40-megapixel limits; decoded to RGB
  without changing D3 preprocessing.
- D4 checkpoint adapter validates Mode A `app_full`, calls `predict_from_raw`, and
  maps its forecast/survival outputs to the D5 response contract.
- UI marks synthetic development checkpoints prominently; synthetic predictions are
  not described as H&M results or evaluation evidence.
- D5 validates forecast totals, lifecycle/survival curve, model reference, and
  earlier-only similarity matches before rendering.

## Latest INFO3D4 handoff inspected

The supplied `info3d4` repository contains a checkpoint, manifest, D4 source, and D5
integration README. The checkpoint SHA-256 matches its manifest and is checked by
the adapter when the adjacent manifest is available. The model schema is Mode A
with `use_tabular_meta=False`, `use_image=True`, and `use_redundancy=True`.

The checkpoint is `d4_modeA_app_full-dev-synthetic-512-81-4-v0.2`, trained on
synthetic data solely to verify adapter wiring. It must not be used for model
evaluation, claims, or the final submission. D4's README says a real checkpoint
will be trained after D3 provides its full-catalog feature parquets.

The v0.2 handoff schema specifies:

- image embedding: 512 values, `emb_0` through `emb_511`; D4 applies L2 normalization;
- attributes: 81 values, product-type probabilities `[0..44]` followed by colour
  probabilities `[0..35]`; D4 applies its saved scaler;
- redundancy: four raw features in canonical D3 order; D4 applies its saved scaler.

The INFO5D4 full-catalog fallback helper currently defines the third redundancy
feature as a 0.5/0.5 blend of maximum and mean top-k cosine similarity. The current
INFO D3 inference provider defines it as maximum cosine similarity. D5 passes the
D3 vector unchanged; settle on one definition and use it in D3 export, D4 training,
and D5 inference before using a real checkpoint.

The checkpoint is copied locally under the Git-ignored
`artifacts/checkpoints/d4/d4_modeA_app_full/` path. The D5 adapter accepts
`D5_D4_SOURCE_ROOT` pointing to the INFO3D4 repository root containing `src/models`.
The older 16-attribute synthetic checkpoint is preserved under
`artifacts/checkpoints/d4/d4_modeA_app_full_v0_1/`.

## INFO D3 handoff inspected

The provided folder contains `d3_provider.py`, a ResNet18 checkpoint trained on a
subset, label mappings, and `d3_catalog_test.parquet`. The provider can produce a
512-value image embedding, 45 product-type probabilities, 36 colour probabilities,
four redundancy features, and earlier-product matches. D5 now has a built-in
factory at `src.d5_serving.d3_provider:create_provider`; set
`D5_D3_SOURCE_ROOT` to the folder containing these files. The default catalog is a
test catalog, and its `processed_image_path` values must resolve locally. Use the
team's approved full catalog and checkpoint before treating this as a real product
demo.

The current D4 checkpoint remains synthetic development-only, but its v0.2 schema
matches the D3 handoff: 81 attributes and four redundancy features. This allows the
adapter path to be wired end-to-end for development. The model's synthetic
predictions are not evidence of real-world performance. The previous v0.1 schema
was incompatible and has been kept separately.

## D3 provider interface

Set `D5_D3_FEATURE_FACTORY=module:function` to a zero-argument factory returning a
provider with `extract_features(image_rgb, first_sale_date)`. Return a mapping:

- `image_embedding`: 512 raw floats in D4 order;
- `pred_attrs`: the INFO D3 mapping with `type_probs` and `colour_probs`; D5
  concatenates them in that order and checks the total dimension against D4;
- `redundancy_features`: four values, or a scalar `visual_redundancy_score` when D4
  expects one redundancy input;
- `matches`: up to five `{article_id, first_sale_date, similarity}` records; D5 maps
  `similarity` to its response contract's `cosine_similarity`;
  the ID must be a 10-character string and every date strictly earlier than input;
- optional display fields `visual_redundancy_score`, `product_type`, and `colour`.

The supplied D3 handoff returns an L2-normalized image embedding, which D4's
`predict_from_raw` normalizes again using its saved preprocessing. Preserve the
provider's training-time preprocessing, and do not apply D4's attribute or
redundancy scalers in D3. D3 must prevent future-product leakage in retrieval and
redundancy calculations. D5 separately rejects any returned future match.
The D4 checkpoint's feature schema must match the D3 output dimensions and order.

For a future real D4 checkpoint, use its embedded `feature_schema` as the contract;
dimensions and feature order may differ from this development checkpoint.

## Local configuration

```powershell
$env:D5_D4_CHECKPOINT = "artifacts/checkpoints/d4/d4_modeA_app_full/best-epoch=09.ckpt"
$env:D5_D4_SOURCE_ROOT = "C:\path\to\info3d4\fashion-forensics-deeplearning"
$env:D5_D3_SOURCE_ROOT = "C:\path\to\INFOD3\Zippy\Zippy"
streamlit run app.py
```

`D5_D4_SOURCE_ROOT` can be omitted after D4 source is on the application Python
path. `D5_D4_MODEL_REF` optionally overrides the model version in the UI.

## Verification state

No tests or inference were run. The latest synthetic D4 checkpoint now matches the
D3 interface for wiring, but the D3 provider is a subset model and uses a test
catalog. A real D4 checkpoint and complete retrieval catalog are required for
meaningful predictions and final evidence.
