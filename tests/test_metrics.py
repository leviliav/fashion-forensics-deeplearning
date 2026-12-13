import numpy as np
import pytest

from src.evaluation.metrics import (
    bias,
    concordance_index,
    evaluate_forecast,
    mae,
    wape,
    zero_week_fraction,
)


def test_forecast_metrics_known_values():
    y_true = np.array([10.0, 0.0, 5.0])
    y_pred = np.array([8.0, 0.0, 5.0])

    assert wape(y_true, y_pred) == pytest.approx(2.0 / 15.0)
    assert mae(y_true, y_pred) == pytest.approx(2.0 / 3.0)
    assert bias(y_true, y_pred) == pytest.approx(-2.0 / 3.0)
    assert zero_week_fraction(y_pred) == pytest.approx(1.0 / 3.0)

    summary = evaluate_forecast(y_true, y_pred)
    assert set(summary.keys()) == {
        "wape",
        "mae",
        "bias",
        "pred_zero_week_fraction",
        "actual_zero_week_fraction",
    }
    assert summary["actual_zero_week_fraction"] == pytest.approx(1.0 / 3.0)


def test_concordance_index_with_censoring():
    durations = [2.0, 5.0, 8.0]
    scores = [2.0, 6.0, 9.0]
    events = [True, True, False]

    assert concordance_index(durations, scores, events) == pytest.approx(1.0)


def test_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError):
        wape([0.0, 0.0], [1.0, 2.0])

    with pytest.raises(ValueError):
        wape([1.0, 2.0], [1.0])

    with pytest.raises(ValueError):
        concordance_index([1.0, 2.0], [1.0, 2.0], [False, False])
