import pytest

from capstone.data import TIME_COL, chronological_folds, dev_test_split, load


@pytest.mark.parametrize("n_folds", [3, 5, 8])
def test_every_fold_trains_strictly_before_it_validates(n_folds):
    df, _ = load()
    dev, _ = dev_test_split(df)
    folds = list(chronological_folds(dev, n_folds))
    assert len(folds) == n_folds
    for train_idx, val_idx in folds:
        assert dev[TIME_COL].iloc[train_idx].max() < dev[TIME_COL].iloc[val_idx].min()
        assert set(train_idx).isdisjoint(val_idx)


def test_test_start_can_be_moved():
    df, _ = load()
    dev, test = dev_test_split(df, "2026-03-01")
    assert dev[TIME_COL].max() < test[TIME_COL].min()
    assert str(test[TIME_COL].min().date()) >= "2026-03-01"
    with pytest.raises(ValueError):
        dev_test_split(df, "2030-01-01")
