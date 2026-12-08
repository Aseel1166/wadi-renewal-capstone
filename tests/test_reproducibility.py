from sklearn.base import clone

from capstone.data import TARGET_COL, dev_test_split, load
from capstone.models import make_linear_pipeline


def test_same_seed_gives_identical_predictions():
    df, _ = load()
    dev, test = dev_test_split(df)

    pipe_a = clone(make_linear_pipeline())
    pipe_a.fit(dev, dev[TARGET_COL])
    proba_a = pipe_a.predict_proba(test)[:, 1]

    pipe_b = clone(make_linear_pipeline())
    pipe_b.fit(dev, dev[TARGET_COL])
    proba_b = pipe_b.predict_proba(test)[:, 1]

    assert (proba_a == proba_b).all()
