"""Write aggregate descriptive results for the development period only."""

import argparse
import json
from pathlib import Path

import pandas as pd

from market_risk.data import SOURCE_SHA256, SOURCE_URL, load_industry_returns, sha256
from market_risk.portfolio import portfolio_losses, portfolio_statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/10_Industry_Portfolios_daily_CSV.zip"))
    parser.add_argument("--output", type=Path, default=Path("results/development"))
    parser.add_argument("--allow-other-release", action="store_true", help="Use a different official source file and record its hash")
    args = parser.parse_args()
    returns = load_industry_returns(args.data, end="2015-12-31", expected_sha256=None if args.allow_other_release else SOURCE_SHA256)
    losses = portfolio_losses(returns)
    stats = portfolio_statistics(returns)
    args.output.mkdir(parents=True, exist_ok=True)
    scalar_keys = ("observations", "mean_daily_return", "daily_volatility", "direct_daily_volatility", "daily_variance", "weighted_standalone_volatility", "diversification_reduction")
    summary = {k: stats[k] for k in scalar_keys}
    summary.update({
        "source_url": SOURCE_URL,
        "source_sha256": sha256(args.data),
        "period_start": str(returns.index[0].date()),
        "period_end": str(returns.index[-1].date()),
        "notional_usd": 100_000,
        "mean_daily_loss_usd": float(losses.loss_usd.mean()),
        "daily_loss_volatility_usd": float(losses.loss_usd.std(ddof=1)),
    })
    (args.output / "portfolio_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    stats["covariance"].to_csv(args.output / "covariance.csv", float_format="%.12f")
    stats["correlation"].to_csv(args.output / "correlation.csv", float_format="%.10f")
    contributions = stats["volatility_contributions"]
    sector_table = pd.DataFrame({"weight": stats["weights"], "mean_daily_return": returns.mean(), "daily_volatility": stats["sector_volatility"], "volatility_contribution": contributions, "volatility_share": contributions / stats["daily_volatility"] if contributions is not None else None})
    sector_table.to_csv(args.output / "sector_statistics.csv", float_format="%.10f")
    print(json.dumps(summary, indent=2))
    print("\nSector statistics (decimal returns):\n", sector_table.round(6).to_string())
    print("\nCorrelation matrix:\n", stats["correlation"].round(3).to_string())


if __name__ == "__main__":
    main()
