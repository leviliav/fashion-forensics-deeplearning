"""Load the D3/D4 inference integration without coupling the UI to model internals."""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from typing import Any


class PredictorLoadError(RuntimeError):
    """Raised when no compatible D3/D4 predictor can be loaded."""


def load_predictor(factory_spec: str | None = None) -> tuple[Any, str | None]:
    """Load ``module:function`` that returns an object exposing ``predict_product``."""
    spec = factory_spec or os.getenv(
        "D5_PREDICTOR_FACTORY", "src.d5_serving.d4_predictor:create_predictor"
    ).strip()

    module_name, separator, factory_name = spec.partition(":")
    if not separator or not module_name.strip() or not factory_name.strip():
        raise PredictorLoadError(
            "Format factory harus `nama_modul:nama_fungsi`, misalnya "
            "`src.d4.inference:create_predictor`."
        )

    try:
        module = importlib.import_module(module_name.strip())
        factory: Callable[[], Any] = getattr(module, factory_name.strip())
        predictor = factory()
    except Exception as exc:
        raise PredictorLoadError(f"Factory model tidak dapat dimuat: {exc}") from exc

    if not callable(getattr(predictor, "predict_product", None)):
        raise PredictorLoadError(
            "Factory harus mengembalikan objek dengan method "
            "`predict_product(image_rgb, first_sale_date)`."
        )

    model_ref = getattr(predictor, "model_ref", None)
    return predictor, str(model_ref) if model_ref else None
