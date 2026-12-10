import pandas as pd

from apex.evaluate import compare


def _results(spearman, mae):
    rows = [
        {"season": 2019, "round": r, "spearman": spearman, "mae": mae} for r in range(1, 31)
    ]
    return pd.DataFrame(rows)


def test_detects_a_consistent_improvement():
    base = _results(spearman=0.5, mae=4.0)
    better = _results(spearman=0.6, mae=3.5)

    spearman = compare.paired_bootstrap(base, better, "spearman", higher_is_better=True)
    mae = compare.paired_bootstrap(base, better, "mae", higher_is_better=False)

    assert spearman["ci_low"] > 0
    assert mae["ci_low"] > 0  # lower MAE counts as an improvement


def test_identical_results_show_no_improvement():
    base = _results(spearman=0.5, mae=4.0)

    r = compare.paired_bootstrap(base, base, "spearman", higher_is_better=True)

    assert r["mean_improvement"] == 0
    assert r["ci_low"] <= 0 <= r["ci_high"]