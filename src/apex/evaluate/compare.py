import numpy as np
import pandas as pd


def paired_bootstrap(
    baseline: pd.DataFrame,
    model: pd.DataFrame,
    column: str,
    higher_is_better: bool,
    n_resamples: int = 5000,
    seed: int = 0,
) -> dict:
    """Per-race improvement of model over baseline, with a 95% bootstrap interval.

    A positive difference always means the model is better.
    """
    merged = baseline.merge(model, on=["season", "round"], suffixes=("_base", "_model"))
    base = merged[f"{column}_base"].to_numpy()
    new = merged[f"{column}_model"].to_numpy()
    diff = (new - base) if higher_is_better else (base - new)

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    means = diff[picks].mean(axis=1)
    return {
        "races": len(diff),
        "mean_improvement": float(diff.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "share_of_races_better": float((diff > 0).mean()),
    }