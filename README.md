# D5 · Deep Learning demo application

Streamlit demo for H&M product lifecycle and trend prediction. It accepts a product
photo and the first-sale date used by D4 as the launch-date proxy, then displays a
six-week sales forecast, predicted lifecycle, earlier similar products, and image
attributes when D3 returns them.

## Integration status

The D5 UI, image decoding, response validation, and D4 adapter are implemented on
branch `d5/streamlit-app`. The adapter follows D4's `predict_from_raw` API, so D4
applies the checkpoint's saved image normalization and attribute/redundancy scalers.

The latest INFO3D4 handoff provides D4 source and checkpoint `v0.2`. It is still a
**synthetic development checkpoint**, for checking integration wiring only; its
metrics and predictions are not H&M results and must not be used for evaluation or
the final submission. Its schema now matches the supplied D3 provider: 512 image
features, 45 product-type + 36 colour probabilities, and four redundancy features.
D5 checks those dimensions and passes the raw D3 features to D4's saved
preprocessor. A real D4 checkpoint and complete D3 catalog are still needed for
meaningful predictions.

The current checkpoint is copied to the Git-ignored path
`artifacts/checkpoints/d4/d4_modeA_app_full/best-epoch=09.ckpt`; the previous
synthetic checkpoint is preserved under `d4_modeA_app_full_v0_1/`. The latest D4
source is in the supplied INFO3D4 repository. For a deployed app, merge the D4
source or point `D5_D4_SOURCE_ROOT` at a D4 checkout.

## Run locally

Use Python 3.11 from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Set paths to the supplied D3 folder and start the app. The built-in factory uses
the checkpoint, mappings, and test catalog filenames shown below by default:

```powershell
$env:D5_D4_CHECKPOINT = "artifacts/checkpoints/d4/d4_modeA_app_full/best-epoch=09.ckpt"
$env:D5_D4_SOURCE_ROOT = "C:\path\to\info3d4\fashion-forensics-deeplearning"
$env:D5_D3_SOURCE_ROOT = "C:\path\to\INFOD3\Zippy\Zippy"
# Optional: replace d3_catalog_test.parquet with a full, locally resolvable catalog.
# $env:D5_D3_CATALOG_PARQUET = "C:\path\to\d3_catalog.parquet"
streamlit run app.py
```

`D5_D4_SOURCE_ROOT` is optional after D4 source is available on the app's Python
path. `D5_D3_SOURCE_ROOT` must contain `d3_provider.py`,
`dual_head_resnet18_subset.pt`, `label_mappings.json`, and
`d3_catalog_test.parquet`; each artifact path can be overridden with
`D5_D3_CHECKPOINT`, `D5_D3_MAPPINGS`, and `D5_D3_CATALOG_PARQUET`. Catalog image
paths in the parquet must resolve on the machine running D5. `D5_D3_DEVICE` can set
`cpu` or a supported accelerator. `D5_D4_MODEL_REF` can override the model version
shown in the UI. `D5_D3_FEATURE_FACTORY=module:function` can override the built-in
D3 factory. A custom adapter may instead be selected with
`D5_PREDICTOR_FACTORY=module:function`; it must return an object with
`predict_product(image_rgb, first_sale_date)`.

## D3 provider contract

The built-in factory loads the INFO D3 provider from `D5_D3_SOURCE_ROOT`. It returns
an object with `extract_features(image_rgb, first_sale_date)`. The image is a Pillow
RGB image and the date is a `datetime.date`. The supplied D3 provider returns:

| Key | Required value |
| --- | --- |
| `image_embedding` | 512 raw floats, in D4 training order `emb_0` through `emb_511`. D4 applies L2 normalization. |
| `pred_attrs` | Mapping with `type_probs` (45 values) and `colour_probs` (36 values). D5 concatenates type then colour probabilities; D4 v0.2 expects the same 81-value order. |
| `redundancy_features` | Four values in D3's canonical order: maximum cosine similarity, mean top-k cosine similarity, visual redundancy score, and number of earlier candidates. D4 v0.2 expects all four. |
| `matches` | Up to five records with 10-character string `article_id`, ISO `first_sale_date`, and `similarity`; D5 renames this field to `cosine_similarity`. Every candidate must predate the query. |
| `visual_redundancy_score` | Optional finite score for display. |
| `product_type`, `colour` | Optional human-readable labels for display. |

The D3 provider must keep its training-time preprocessing. This handoff returns an
L2-normalized image embedding; D4's raw-input path applies the saved L2 normalization
again. D3 must not apply D4's attribute or redundancy scalers. Follow each D4
checkpoint's embedded `feature_schema` for dimensions and feature order.
The provider owns the encoder and retrieval index and must exclude future products
from similarity/redundancy. D5 also rejects returned matches dated on or after the
query date. D5 validates the dimensions against D4's schema and does not reduce or
reorder features to force a match.

**Real-model compatibility item:** the current INFO D3 provider sets
`visual_redundancy_score` to maximum cosine similarity. The D4 full-catalog fallback
helper in the INFO5D4 handoff computes a 0.5/0.5 blend of maximum and mean top-k
similarity. D5 passes the provider's redundancy vector through unchanged, so align
this formula across D3 exports, D4 training, and D5 inference before using a real D4
checkpoint.

## D5 response contract

The adapter maps D4's `predict_from_raw` output to this validated schema:

```json
{
  "model_ref": "d4_modeA_app_full-dev-synthetic-512-81-4-v0.2",
  "first_sale_date": "2020-03-07",
  "sales": {
    "weekly_units": [1, 2, 3, 4, 5, 6],
    "total_units": 21,
    "model_ref": "d4_modeA_app_full-dev-synthetic-512-81-4-v0.2"
  },
  "lifecycle": {
    "median_weeks": 8.5,
    "beyond_week": null,
    "survival_curve": [
      {"week": 2, "survival_probability": 0.95},
      {"week": 3, "survival_probability": 0.88}
    ]
  },
  "similarity": {
    "matches": [
      {"article_id": "0289834016", "first_sale_date": "2020-03-02", "cosine_similarity": 0.91}
    ],
    "visual_redundancy_score": 0.23
  },
  "image_attributes": {"product_type": "T-shirt", "colour": "Black"}
}
```

D5 validates six finite, nonnegative weekly values and their sum, lifecycle values,
a nonincreasing survival curve, at most five earlier matches, finite cosine
similarity in `[-1, 1]`, the requested date, and a model reference. When the survival
curve does not reach 0.5, the UI shows the last supported week as a `beyond_week`
marker. A synthetic checkpoint warning is shown in the app and its numbers must not
be presented as model performance.

## Remaining for compatible, real D5 inference

- D3: the provided handoff is a subset model with a test catalog. Provide the
  project-approved checkpoint and a complete retrieval catalog whose image paths
  resolve in the D5 environment.
- D4: replace the synthetic development checkpoint with a real H&M Mode A `app_full`
  checkpoint trained using the same D3 attribute dimensions, order, embedding, and
  redundancy features.
- Team: provide a safe sample image and agree on hosting/deployment requirements.

No tests or inference have been run. See
[`docs/d5_application.md`](docs/d5_application.md) for the handoff notes.
