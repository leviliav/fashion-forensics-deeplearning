import pandas as pd

from src.evaluation import lgbm_baseline as m


def frame(colour):
    row = {column: "x" for column in m.META_COLUMNS}
    row.update(colour_group_name=colour, age_week=0, launch_month=1, units_sold=5)
    return pd.DataFrame([row])


def test_sales_are_not_a_feature():
    assert "units_sold" not in m.FEATURES


def test_categories_come_from_training_only():
    x_train, x_val = m.encode(frame("Black"), frame("Neon"))
    assert list(x_train["colour_group_name"].cat.categories) == ["Black"]
    assert x_val["colour_group_name"].isna().all()
