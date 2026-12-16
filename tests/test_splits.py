import pandas as pd

from apex.evaluate import splits


def test_dev_and_holdout_partition_the_seasons():
    results = pd.DataFrame({"season": [2019, 2023, 2024, 2026], "round": [1, 1, 1, 1]})

    dev, held = splits.dev(results), splits.holdout(results)

    assert set(dev["season"]) == {2019, 2023}
    assert set(held["season"]) == {2024, 2026}
    assert len(dev) + len(held) == len(results)