from datetime import datetime, timezone

from apex import config
from apex.evaluate import run, splits

LOG = config.ROOT / "reports" / "holdout_log.txt"


def main() -> int:
    results = {name: splits.holdout(r) for name, r in run.all_results().items()}
    run.report(results, f"HOLD-OUT SEASONS ({splits.DEV_LAST_SEASON + 1} onwards)")

    scores = ", ".join(f"{name}={r['spearman'].mean():.3f}" for name, r in results.items())
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat()} spearman: {scores}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())