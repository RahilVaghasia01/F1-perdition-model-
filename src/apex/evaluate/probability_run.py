import argparse
from datetime import datetime, timezone

import pandas as pd

from apex import config
from apex.evaluate import compare, probabilities, splits

LOG = config.ROOT / "reports" / "holdout_log.txt"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true", help="score the protected seasons")
    args = parser.parse_args(argv)

    features = pd.read_parquet(config.PROCESSED / "features.parquet")
    pick = splits.holdout if args.holdout else splits.dev
    print("HOLD-OUT SEASONS" if args.holdout else "DEVELOPMENT SEASONS")

    log_parts = []
    for target in probabilities.TARGETS:
        preds = pick(probabilities.walk_forward_proba(features, target))
        base = probabilities.per_race_brier(preds, "baseline")
        model = probabilities.per_race_brier(preds, "model")
        gain = compare.paired_bootstrap(base, model, "brier", higher_is_better=False)

        b, m = base["brier"].mean(), model["brier"].mean()
        print(f"\n{target.upper()}  ({gain['races']} races)")
        print(f"  Brier     baseline {b:.4f}   model {m:.4f}   skill {1 - m / b:+.1%}")
        print(
            f"  Log loss  baseline {probabilities.log_loss(preds, 'baseline'):.4f}"
            f"   model {probabilities.log_loss(preds, 'model'):.4f}"
        )
        print(
            f"  Brier improvement {gain['mean_improvement']:+.4f}  "
            f"95% CI [{gain['ci_low']:+.4f}, {gain['ci_high']:+.4f}]  "
            f"better in {gain['share_of_races_better']:.0%} of races"
        )
        print("  Calibration (model):")
        print(probabilities.calibration(preds).round(3).to_string(index=False))
        log_parts.append(f"{target}_brier model={m:.4f} baseline={b:.4f}")

    if args.holdout:
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("a") as f:
            f.write(f"{datetime.now(timezone.utc).isoformat()} probabilities: {'; '.join(log_parts)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())