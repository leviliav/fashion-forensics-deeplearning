"""D5 adapter for D4's raw-input API and a D3 single-image feature provider."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any


class FeatureSchemaMismatchError(ValueError):
    """Raised when D3 feature dimensions do not match the loaded D4 checkpoint."""


def _load_factory(spec: str, env_name: str) -> Any:
    module_name, separator, factory_name = spec.partition(":")
    if not separator or not module_name.strip() or not factory_name.strip():
        raise ValueError(f"{env_name} harus memakai format `module:function`.")
    module = importlib.import_module(module_name.strip())
    factory = getattr(module, factory_name.strip())
    if not callable(factory):
        raise TypeError(f"{env_name} menunjuk ke objek yang bukan factory.")
    return factory()


def _feature_vector(value: Any, name: str, expected_dim: int | None):
    import numpy as np

    try:
        vector = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"D3 `{name}` harus berupa vektor numerik.") from exc
    if vector.ndim == 2 and vector.shape[0] == 1:
        vector = vector[0]
    if vector.ndim != 1 or (expected_dim is not None and vector.size != expected_dim):
        expected = "vektor 1D" if expected_dim is None else f"{expected_dim} nilai"
        raise ValueError(
            f"D3 `{name}` harus berupa {expected}; bentuk diterima {vector.shape}."
        )
    if not np.isfinite(vector).all():
        raise ValueError(f"D3 `{name}` berisi nilai non-finite.")
    return vector


def _load_manifest(checkpoint_path: Path) -> dict[str, Any]:
    manifest_path = checkpoint_path.with_name("checkpoint_manifest.json")
    if not manifest_path.is_file():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Manifest D4 tidak dapat dibaca: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Manifest D4 harus berupa JSON object.")

    expected_sha = manifest.get("checkpoint_sha256")
    if expected_sha:
        digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        if digest.lower() != str(expected_sha).lower():
            raise ValueError("SHA-256 checkpoint D4 tidak cocok dengan manifest.")
    return manifest


def _prepare_d4_import() -> None:
    """Allow a separately checked-out D4 source tree during local integration."""
    source_root = os.getenv("D5_D4_SOURCE_ROOT", "").strip()
    if not source_root:
        return
    root = Path(source_root).expanduser().resolve()
    if not (root / "src" / "models" / "fusion_net.py").is_file():
        raise FileNotFoundError(
            "`D5_D4_SOURCE_ROOT` harus menunjuk ke root repo D4 yang berisi "
            "`src/models/fusion_net.py`."
        )
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)


class D4Predictor:
    """Join D3 features with a D4 Mode A app-ready Lightning checkpoint."""

    def __init__(
        self,
        checkpoint_path: Path,
        d3_provider: Any,
        *,
        model_ref: str | None = None,
    ) -> None:
        import numpy as np
        import torch

        checkpoint_path = checkpoint_path.expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"D4 checkpoint tidak ditemukan: {checkpoint_path}")
        if not callable(getattr(d3_provider, "extract_features", None)):
            raise TypeError("D3 provider wajib menyediakan `extract_features(image_rgb, date)`. ")

        manifest = _load_manifest(checkpoint_path)
        _prepare_d4_import()
        try:
            from src.models.fusion_net import MultimodalFusionModule
        except ImportError as exc:
            raise RuntimeError(
                "Kode D4 `src.models` belum tersedia. Merge source D4 atau set "
                "`D5_D4_SOURCE_ROOT` ke root source D4."
            ) from exc

        self._np = np
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MultimodalFusionModule.load_from_checkpoint(
            str(checkpoint_path), map_location=self.device
        ).to(self.device)
        self.model.eval()
        self.d3_provider = d3_provider
        self.config = self.model.config
        self.manifest = manifest
        manifest_schema = manifest.get("feature_schema", {})
        self.feature_schema = getattr(self.model, "feature_schema", manifest_schema)
        if not isinstance(self.feature_schema, Mapping):
            self.feature_schema = manifest_schema
        preprocessor_state = getattr(self.model, "preprocessor_state", None)
        if not isinstance(preprocessor_state, dict):
            raise ValueError("Checkpoint D4 tidak menyimpan `preprocessor_state`.")

        if not callable(getattr(self.model, "predict_from_raw", None)):
            raise RuntimeError(
                "Source D4 harus menyediakan `predict_from_raw` agar preprocessing "
                "mengikuti checkpoint."
            )
        if self.config.mode.upper() != "A":
            raise ValueError("D5 Mode A memerlukan checkpoint D4 Mode A.")
        if self.config.use_tabular_meta:
            raise ValueError(
                "D5 hanya punya foto + tanggal; gunakan checkpoint D4 app_full "
                "dengan `use_tabular_meta=False`."
            )
        if not self.config.use_image or not self.config.use_redundancy:
            raise ValueError(
                "Checkpoint harus memakai image dan redundancy, sesuai ablation D4 app_full."
            )
        if self.config.image_dim < 1 or self.config.redundancy_dim < 1:
            raise ValueError(
                "Checkpoint D4 app_full harus menyimpan dimensi image dan redundancy positif."
            )
        if self.config.attr_dim and not preprocessor_state.get("attr_scaler"):
            raise ValueError("Checkpoint D4 mengharapkan scaler untuk atribut gambar.")
        if not preprocessor_state.get("redundancy_scaler"):
            raise ValueError("Checkpoint D4 tidak memiliki scaler redundancy.")

        manifest_version = manifest.get("model_version")
        schema_version = self.feature_schema.get("model_version")
        self.model_ref = (
            model_ref
            or schema_version
            or manifest_version
            or checkpoint_path.stem
        )
        self.is_synthetic_dev = bool(
            self.feature_schema.get(
                "is_synthetic_dev", manifest.get("is_synthetic_dev", False)
            )
        )

    def predict_product(self, image_rgb: Any, first_sale_date: date) -> dict[str, Any]:
        import numpy as np

        d3 = self.d3_provider.extract_features(image_rgb, first_sale_date)
        if not isinstance(d3, Mapping):
            raise ValueError("D3 `extract_features` harus mengembalikan mapping.")

        image_embedding = _feature_vector(
            d3.get("image_embedding"), "image_embedding", self.config.image_dim
        )
        raw_attrs = None
        if self.config.attr_dim:
            attrs_output = d3.get("pred_attrs")
            if isinstance(attrs_output, Mapping):
                type_probs = _feature_vector(
                    attrs_output.get("type_probs"), "pred_attrs.type_probs", None
                )
                colour_probs = _feature_vector(
                    attrs_output.get("colour_probs"), "pred_attrs.colour_probs", None
                )
                raw_attrs = np.concatenate([type_probs, colour_probs])
                if raw_attrs.size != self.config.attr_dim:
                    raise FeatureSchemaMismatchError(
                        "Skema atribut D3/D4 tidak cocok: D3 mengeluarkan "
                        f"{type_probs.size} probabilitas tipe + {colour_probs.size} "
                        f"probabilitas warna ({raw_attrs.size} total), tetapi checkpoint "
                        f"D4 mengharapkan {self.config.attr_dim}. Gunakan checkpoint D4 "
                        "yang dilatih dengan urutan keluaran D3 ini; probabilitas tidak "
                        "boleh dipotong atau diproyeksikan secara diam-diam."
                    )
            elif attrs_output is not None:
                raw_attrs = _feature_vector(
                    attrs_output, "pred_attrs", self.config.attr_dim
                )
            elif "pred_product_type_probs" in d3 and "pred_colour_probs" in d3:
                product_probs = _feature_vector(
                    d3.get("pred_product_type_probs"), "pred_product_type_probs", None
                )
                colour_probs = _feature_vector(
                    d3.get("pred_colour_probs"), "pred_colour_probs", None
                )
                raw_attrs = np.concatenate([product_probs, colour_probs])
                if raw_attrs.size != self.config.attr_dim:
                    raise FeatureSchemaMismatchError(
                        "Skema atribut D3/D4 tidak cocok: D3 mengeluarkan "
                        f"{product_probs.size} probabilitas tipe + {colour_probs.size} "
                        f"probabilitas warna ({raw_attrs.size} total), tetapi checkpoint "
                        f"D4 mengharapkan {self.config.attr_dim}. Gunakan checkpoint D4 "
                        "yang dilatih dengan urutan keluaran D3 ini; probabilitas tidak "
                        "boleh dipotong atau diproyeksikan secara diam-diam."
                    )
            else:
                raise ValueError(
                    "D3 harus menyediakan `pred_attrs` numerik atau `type_probs` dan "
                    "`colour_probs` dengan urutan fitur checkpoint D4."
                )

        if self.config.redundancy_dim == 1 and (
            "redundancy_score" in d3 or "visual_redundancy_score" in d3
        ):
            raw_redundancy = [
                d3.get("redundancy_score", d3.get("visual_redundancy_score"))
            ]
        elif "redundancy_features" in d3:
            raw_redundancy = d3["redundancy_features"]
        else:
            raw_redundancy = None
        redundancy = _feature_vector(
            raw_redundancy, "redundancy_features", self.config.redundancy_dim
        )
        outputs = self.model.predict_from_raw(
            launch_dates=[first_sale_date],
            image_embeddings=image_embedding.reshape(1, -1),
            pred_attrs=None if raw_attrs is None else raw_attrs.reshape(1, -1),
            redundancy=redundancy.reshape(1, -1),
        )

        weekly = np.asarray(outputs["forecast_weekly"], dtype=np.float64)
        totals = np.asarray(outputs["forecast_6week_total"], dtype=np.float64).reshape(-1)
        medians = np.asarray(outputs["median_lifespan_weeks"], dtype=np.float64).reshape(-1)
        curve = np.asarray(outputs["survival_curve"], dtype=np.float64)
        edges = np.asarray(outputs["survival_bin_edges"], dtype=np.float64).reshape(-1)
        if weekly.shape != (1, 6) or totals.size != 1 or medians.size != 1:
            raise ValueError("Keluaran D4 harus memuat satu forecast enam minggu dan lifecycle.")
        if (
            curve.ndim != 2
            or curve.shape[0] != 1
            or curve.shape[1] != edges.size
            or edges.size == 0
        ):
            raise ValueError("Kurva survival D4 tidak cocok dengan survival bin edges.")
        if (
            not np.isfinite(edges).all()
            or np.any(edges <= 0)
            or np.any(np.diff(edges) <= 0)
        ):
            raise ValueError("D4 survival bin edges harus finite, positif, dan meningkat.")
        if not np.equal(edges, np.floor(edges)).all():
            raise ValueError("D4 survival bin edges harus berupa minggu bulat untuk kontrak D5.")

        crossed_median = bool(np.any(curve[0] <= 0.5))
        median_weeks = float(medians[0]) if crossed_median else None
        beyond_week = None if crossed_median else int(edges[-1])

        raw_matches = d3.get("matches", [])
        if not isinstance(raw_matches, list):
            raise ValueError("D3 `matches` harus berupa list.")
        normalized_matches = []
        for match in raw_matches:
            if not isinstance(match, Mapping):
                raise ValueError("Setiap item D3 `matches` harus berupa mapping.")
            normalized_match = dict(match)
            if "cosine_similarity" not in normalized_match and "similarity" in normalized_match:
                normalized_match["cosine_similarity"] = normalized_match.pop("similarity")
            normalized_matches.append(normalized_match)
        redundancy_score = d3.get("visual_redundancy_score", d3.get("redundancy_score"))
        return {
            "model_ref": str(self.model_ref),
            "first_sale_date": first_sale_date.isoformat(),
            "sales": {
                "weekly_units": weekly[0].tolist(),
                "total_units": float(totals[0]),
                "model_ref": str(self.model_ref),
            },
            "lifecycle": {
                "median_weeks": median_weeks,
                "beyond_week": beyond_week,
                "survival_curve": [
                    {"week": int(week), "survival_probability": float(probability)}
                    for week, probability in zip(edges, curve[0], strict=True)
                ],
            },
            "similarity": {
                "matches": normalized_matches,
                "visual_redundancy_score": (
                    None if redundancy_score is None else float(redundancy_score)
                ),
            },
            "image_attributes": {
                "product_type": d3.get("product_type"),
                "colour": d3.get("colour"),
            },
        }


def create_predictor() -> D4Predictor:
    checkpoint_value = os.getenv("D5_D4_CHECKPOINT", "").strip()
    if not checkpoint_value:
        raise RuntimeError("Atur `D5_D4_CHECKPOINT` ke checkpoint D4 Mode A app_full.")

    d3_factory_spec = os.getenv(
        "D5_D3_FEATURE_FACTORY", "src.d5_serving.d3_provider:create_provider"
    ).strip()

    d3_provider = _load_factory(d3_factory_spec, "D5_D3_FEATURE_FACTORY")
    return D4Predictor(
        Path(checkpoint_value),
        d3_provider,
        model_ref=os.getenv("D5_D4_MODEL_REF", "").strip() or None,
    )
