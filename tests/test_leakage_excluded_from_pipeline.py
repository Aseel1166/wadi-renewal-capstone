from capstone.data import LEAKY_COLS, load, dev_test_split, TARGET_COL
from capstone.models import make_linear_pipeline, make_hgb_pipeline


def test_linear_pipeline_never_sees_leaky_columns():
    df, _ = load()
    dev, _ = dev_test_split(df)
    pipe = make_linear_pipeline()
    pipe.fit(dev, dev[TARGET_COL])
    feature_names = pipe.named_steps["preprocess"].get_feature_names_out()
    for leaky in LEAKY_COLS:
        assert not any(leaky in name for name in feature_names)


def test_hgb_pipeline_never_sees_leaky_columns():
    df, _ = load()
    dev, _ = dev_test_split(df)
    pipe = make_hgb_pipeline()
    pipe.fit(dev, dev[TARGET_COL])
    model = pipe.named_steps["model"]
    for leaky in LEAKY_COLS:
        assert leaky not in list(model.feature_names_in_)
