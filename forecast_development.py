"""Generate and audit rolling development forecasts without evaluating breaches."""

import argparse
from pathlib import Path

from market_risk.data import SOURCE_SHA256, load_industry_returns
from market_risk.portfolio import portfolio_losses
from market_risk.risk import rolling_forecasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/10_Industry_Portfolios_daily_CSV.zip"))
    parser.add_argument("--window", type=int, default=500, choices=(250, 500, 1000))
    parser.add_argument("--private-output", type=Path, default=Path("results/private"))
    parser.add_argument("--summary-output", type=Path, default=Path("results/development"))
    parser.add_argument("--allow-other-release", action="store_true")
    args = parser.parse_args()
    returns = load_industry_returns(args.data, end="2015-12-31", expected_sha256=None if args.allow_other_release else SOURCE_SHA256)
    losses = portfolio_losses(returns)["loss"]
    forecasts = rolling_forecasts(losses, window=args.window)
    expected = (len(returns) - args.window) * 4
    assert len(forecasts) == expected
    assert forecasts.date.nunique() == len(returns) - args.window
    assert forecasts.date.min() == returns.index[args.window]
    assert forecasts.date.max() == returns.index[-1]
    assert not forecasts.duplicated(["date", "model", "confidence"]).any()
    assert (forecasts.window_end < forecasts.date).all()
    args.private_output.mkdir(parents=True, exist_ok=True)
    args.summary_output.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(args.private_output / f"forecasts_development_{args.window}.csv", index=False, float_format="%.12f")
    summary = forecasts.groupby(["model", "confidence"], as_index=False).agg(
        count=("date", "size"), first_date=("date", "min"), last_date=("date", "max"),
        mean_var=("var", "mean"), min_var=("var", "min"), max_var=("var", "max"),
        mean_es=("es", "mean"), min_es=("es", "min"), max_es=("es", "max"),
    )
    summary.to_csv(args.summary_output / f"risk_forecast_statistics_{args.window}.csv", index=False, float_format="%.12f")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nFirst forecast (decimal loss units):")
    print(forecasts[forecasts.date == forecasts.date.min()].to_string(index=False))
    print(f"\nVerified {len(forecasts):,} forecast rows; no realized losses exported.")


if __name__ == "__main__":
    main()
