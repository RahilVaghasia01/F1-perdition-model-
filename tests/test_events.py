import pandas as pd

from apex.processing.events import normalize_circuits


def test_alias_names_are_merged_into_one_circuit():
    names = pd.Series([" Monte Carlo", "Monaco", "Marina Bay", "Singapore", "Silverstone"])

    result = normalize_circuits(names).tolist()

    assert result == ["Monaco", "Monaco", "Singapore", "Singapore", "Silverstone"]