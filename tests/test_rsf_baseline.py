import pandas as pd

from src.evaluation import rsf_baseline as m


def cohort():
    # "short" products die early, "long" products survive
    frame = pd.DataFrame({column: ["x"] * 400 for column in m.META_COLUMNS})
    frame["colour_group_name"] = ["short"] * 200 + ["long"] * 200
    frame["launch_month"] = 1
    frame["event"] = True
    frame["duration"] = [2, 3] * 100 + [20, 21] * 100
    return frame


def test_risk_direction_matches_lifespan():
    data = cohort()
    assert m.fit_and_score(data, data, n_estimators=20) > 0.6
