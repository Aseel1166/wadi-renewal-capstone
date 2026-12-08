from capstone.data import EXCLUDED_COLS, LEAKY_COLS, TEST_START, dev_test_split, feature_cols, load


def test_dev_test_split_has_no_time_overlap():
    df, _ = load()
    dev, test = dev_test_split(df)
    assert dev["period_end"].max() < TEST_START
    assert test["period_end"].min() >= TEST_START
    assert len(dev) + len(test) == len(df)


def test_feature_cols_exclude_identifiers_time_target_and_leaks():
    df, _ = load()
    cols = feature_cols(df)
    for leaky in LEAKY_COLS:
        assert leaky not in cols
    for col in EXCLUDED_COLS:
        assert col not in cols
