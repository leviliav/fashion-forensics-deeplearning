"""Validated D5 response schema shared by the UI and the D3/D4 adapter."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from math import isclose, isfinite
from numbers import Real
from typing import Any


class PredictionContractError(ValueError):
    """Raised when a model output is incomplete, invalid, or leaks future matches."""


@dataclass(frozen=True)
class SalesPrediction:
    weekly_units: tuple[float, ...]
    total_units: float
    model_ref: str | None


@dataclass(frozen=True)
class SurvivalPoint:
    week: int
    survival_probability: float


@dataclass(frozen=True)
class LifecyclePrediction:
    median_weeks: float | None
    beyond_week: int | None
    survival_curve: tuple[SurvivalPoint, ...]


@dataclass(frozen=True)
class SimilarProduct:
    article_id: str
    first_sale_date: date
    cosine_similarity: float


@dataclass(frozen=True)
class SimilarityPrediction:
    matches: tuple[SimilarProduct, ...]
    visual_redundancy_score: float | None


@dataclass(frozen=True)
class ImageAttributes:
    product_type: str | None
    colour: str | None


@dataclass(frozen=True)
class Prediction:
    model_ref: str
    first_sale_date: date
    sales: SalesPrediction
    lifecycle: LifecyclePrediction
    similarity: SimilarityPrediction
    image_attributes: ImageAttributes


def _object(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PredictionContractError(f"`{field}` harus berupa object.")
    return value


def _sequence(value: Any, field: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise PredictionContractError(f"`{field}` harus berupa list.")
    return value


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise PredictionContractError(f"`{field}` harus berupa angka.")
    result = float(value)
    if not isfinite(result):
        raise PredictionContractError(f"`{field}` harus finite.")
    return result


def _date(value: Any, field: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise PredictionContractError(f"`{field}` harus memakai format YYYY-MM-DD.") from exc
    raise PredictionContractError(f"`{field}` harus berupa tanggal ISO atau date.")


def _optional_text(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise PredictionContractError(f"`{field}` harus berupa teks atau null.")
    return value.strip()


def _optional_number(value: Any, field: str) -> float | None:
    return None if value is None else _number(value, field)


def _positive_integer(value: Any, field: str) -> int:
    number = _number(value, field)
    if not number.is_integer() or number < 1:
        raise PredictionContractError(f"`{field}` harus bilangan bulat positif.")
    return int(number)


def parse_prediction(raw: Any, expected_date: date) -> Prediction:
    """Validate the complete Mode A result before displaying any model output."""
    payload = _object(raw, "response")
    model_ref = _optional_text(payload.get("model_ref"), "model_ref")
    if model_ref is None:
        raise PredictionContractError("`model_ref` wajib menunjuk ke artifact DL.")

    first_sale_date = _date(payload.get("first_sale_date"), "first_sale_date")
    if first_sale_date != expected_date:
        raise PredictionContractError("Tanggal keluaran model berbeda dari tanggal input.")

    sales_raw = _object(payload.get("sales"), "sales")
    weekly_raw = _sequence(sales_raw.get("weekly_units"), "sales.weekly_units")
    if len(weekly_raw) != 6:
        raise PredictionContractError("`sales.weekly_units` harus berisi tepat enam nilai.")
    weekly_units = tuple(
        _number(value, f"sales.weekly_units[{index}]")
        for index, value in enumerate(weekly_raw)
    )
    if any(value < 0 for value in weekly_units):
        raise PredictionContractError("Ramalan penjualan tidak boleh negatif.")
    total_units = _number(sales_raw.get("total_units"), "sales.total_units")
    if total_units < 0:
        raise PredictionContractError("`sales.total_units` tidak boleh negatif.")
    if not isclose(total_units, sum(weekly_units), rel_tol=1e-5, abs_tol=1e-3):
        raise PredictionContractError(
            "`sales.total_units` harus sama dengan jumlah enam nilai mingguan."
        )
    sales = SalesPrediction(
        weekly_units=weekly_units,
        total_units=total_units,
        model_ref=_optional_text(sales_raw.get("model_ref"), "sales.model_ref"),
    )

    lifecycle_raw = _object(payload.get("lifecycle"), "lifecycle")
    median_weeks = _optional_number(
        lifecycle_raw.get("median_weeks"), "lifecycle.median_weeks"
    )
    beyond_week_value = lifecycle_raw.get("beyond_week")
    beyond_week = (
        None
        if beyond_week_value is None
        else _positive_integer(beyond_week_value, "lifecycle.beyond_week")
    )
    if median_weeks is not None and median_weeks < 0:
        raise PredictionContractError("`lifecycle.median_weeks` tidak boleh negatif.")
    if (median_weeks is None) == (beyond_week is None):
        raise PredictionContractError(
            "Lifecycle harus memberi `median_weeks` atau marker `beyond_week`."
        )

    curve_raw = _sequence(lifecycle_raw.get("survival_curve", []), "lifecycle.survival_curve")
    curve: list[SurvivalPoint] = []
    previous_week = 0
    previous_probability = 1.0
    for index, raw_point in enumerate(curve_raw):
        point = _object(raw_point, f"lifecycle.survival_curve[{index}]")
        week = _positive_integer(point.get("week"), f"survival_curve[{index}].week")
        probability = _number(
            point.get("survival_probability"),
            f"survival_curve[{index}].survival_probability",
        )
        if not 0 <= probability <= 1:
            raise PredictionContractError("Probabilitas survival harus berada di [0, 1].")
        if week <= previous_week:
            raise PredictionContractError("Minggu survival harus meningkat secara ketat.")
        if probability > previous_probability:
            raise PredictionContractError("Kurva survival tidak boleh meningkat.")
        curve.append(SurvivalPoint(week, probability))
        previous_week = week
        previous_probability = probability
    lifecycle = LifecyclePrediction(median_weeks, beyond_week, tuple(curve))

    similarity_raw = _object(payload.get("similarity"), "similarity")
    matches_raw = _sequence(similarity_raw.get("matches", []), "similarity.matches")
    if len(matches_raw) > 5:
        raise PredictionContractError("Similarity hanya boleh mengembalikan maksimal lima item.")
    matches: list[SimilarProduct] = []
    for index, raw_match in enumerate(matches_raw):
        match = _object(raw_match, f"similarity.matches[{index}]")
        article_id = _optional_text(match.get("article_id"), "similarity.article_id")
        if article_id is None:
            raise PredictionContractError("Setiap produk serupa harus memiliki article_id.")
        match_date = _date(
            match.get("first_sale_date"), f"similarity.matches[{index}].first_sale_date"
        )
        if match_date >= expected_date:
            raise PredictionContractError(
                f"Produk serupa {article_id} tidak lebih lama dari tanggal input."
            )
        cosine_similarity = _number(
            match.get("cosine_similarity"), f"similarity.matches[{index}].cosine_similarity"
        )
        if not -1 <= cosine_similarity <= 1:
            raise PredictionContractError("Cosine similarity harus berada di [-1, 1].")
        matches.append(SimilarProduct(article_id, match_date, cosine_similarity))
    redundancy = _optional_number(
        similarity_raw.get("visual_redundancy_score"),
        "similarity.visual_redundancy_score",
    )
    similarity = SimilarityPrediction(tuple(matches), redundancy)

    attributes_raw = _object(payload.get("image_attributes", {}), "image_attributes")
    image_attributes = ImageAttributes(
        product_type=_optional_text(attributes_raw.get("product_type"), "image_attributes.product_type"),
        colour=_optional_text(attributes_raw.get("colour"), "image_attributes.colour"),
    )

    return Prediction(
        model_ref=model_ref,
        first_sale_date=first_sale_date,
        sales=sales,
        lifecycle=lifecycle,
        similarity=similarity,
        image_attributes=image_attributes,
    )
