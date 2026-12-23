"""Run the primary backtest only on the development period."""

from pathlib import Path

import pandas as pd

from market_risk.backtest import compare_quantile_scores, evaluate_group, join_realized_losses, stress_description
from market_risk.data import load_industry_returns
from market_risk.portfolio import portfolio_losses
from market_risk.protocol import PROTOCOL
from market_risk.risk import rolling_forecasts


def main():
    root = Path(__file__).resolve().parent
    protocol = PROTOCOL
    fconf = protocol["forecast"]
    settings = protocol["evaluation"]["bootstrap"]
    bootstrap = {name: settings[name] for name in ("block_length", "repetitions", "seed", "interval_confidence")}
    returns = load_industry_returns(root / "data/raw/10_Industry_Portfolios_daily_CSV.zip", end=protocol["returns"]["development_end"], expected_sha256=protocol["source"]["archive_sha256"])
    if len(returns) != protocol["returns"]["development_rows"]:
        raise ValueError("Development observation count differs from the protocol")
    weights = pd.Series(protocol["portfolio"]["sector_weights"], index=returns.columns)
    losses = portfolio_losses(returns, weights, notional=protocol["portfolio"]["notional_usd"])["loss"]
    forecasts = rolling_forecasts(losses, window=fconf["primary_window"], confidence_levels=fconf["confidence_levels"])
    joined = join_realized_losses(forecasts, losses)
    if joined.date.max().year != 2015 or joined.date.nunique() != len(returns) - fconf["primary_window"]:
        raise ArithmeticError("Unexpected development forecast dates")
    summary = pd.DataFrame([evaluate_group(g, **bootstrap) for _, g in joined.groupby(["model", "confidence", "window"], sort=True)])
    scores = compare_quantile_scores(joined, **bootstrap)
    stress = stress_description(joined, protocol["evaluation"]["crisis_windows"]["development_year"])
    out = root / "results/development"
    private = root / "results/private"
    out.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "backtest_metrics_500.csv", index=False, float_format="%.12g")
    scores.to_csv(out / "paired_quantile_scores_500.csv", index=False, float_format="%.12g")
    stress.to_csv(out / "crisis_description_500.csv", index=False, float_format="%.12g")
    joined.to_csv(private / "development_backtest_500.csv", index=False, float_format="%.12g")
    cols = ["model", "confidence", "observations", "breaches", "expected_breaches", "breach_rate", "binomial_p", "ind_p", "cc_p", "mean_quantile_loss", "mean_es_residual", "mean_es_residual_ci_low", "mean_es_residual_ci_high"]
    print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nPaired score comparisons (historical minus Gaussian):")
    print(scores.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nCrisis year vs complement (descriptive only):")
    print(stress[["model", "confidence", "period", "observations", "breaches", "expected_breaches", "breach_rate"]].to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nDevelopment-only evaluation complete; final test not evaluated.")


if __name__ == "__main__":
    main()
