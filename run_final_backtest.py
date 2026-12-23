"""Evaluate the frozen market-risk protocol on the untouched 2016–2025 test.

No model choice, tuning or recalibration is performed from the test results.
Detailed outcome-aligned forecasts remain in the private, ignored directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from market_risk.backtest import compare_quantile_scores, evaluate_group, join_realized_losses, stress_description
from market_risk.data import load_industry_returns, sha256
from market_risk.portfolio import portfolio_losses
from market_risk.protocol import verify_frozen_protocol
from market_risk.risk import rolling_forecasts


def forecast_evaluation_dates(losses: pd.Series, start: int, stop: int, window: int, levels) -> pd.DataFrame:
    """Produce forecasts for positional interval [start, stop), with exact warmup.

    All earlier required observations are retained. The rolling engine may
    see previously realized evaluation-period losses but never t or later.
    """
    if not window <= start < stop <= len(losses):
        raise ValueError("Invalid evaluation interval or insufficient warmup")
    expected_dates = losses.index[start:stop]
    segment = losses.iloc[start - window:stop]
    forecasts = rolling_forecasts(segment, window=window, confidence_levels=levels)
    joined = join_realized_losses(forecasts, losses.iloc[start:stop])
    if not pd.DatetimeIndex(joined.date.unique()).sort_values().equals(expected_dates):
        raise ArithmeticError("Forecast dates do not exactly match the evaluation dates")
    expected_count = len(expected_dates) * 2 * len(levels)
    if len(joined) != expected_count or not (joined.window == window).all():
        raise ArithmeticError("Forecast count or window differs from protocol")
    positions = losses.index.get_indexer(joined.date)
    if (positions < start).any() or (positions >= stop).any():
        raise ArithmeticError("Found dates outside selected evaluation interval")
    if not np.array_equal(joined.window_start.to_numpy(), losses.index[positions - window].to_numpy()):
        raise ArithmeticError("Window start not aligned with full history")
    if not np.array_equal(joined.window_end.to_numpy(), losses.index[positions - 1].to_numpy()):
        raise ArithmeticError("Window end not aligned with full history")
    return joined


def evaluate_window_set(losses: pd.Series, start: int, stop: int, windows, levels, bootstrap: dict, label: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    joined_frames, metric_frames, comparison_frames = [], [], []
    for window in windows:
        print(f"{label}: forecasting {stop - start:,} dates with a {window}-session window...", flush=True)
        joined = forecast_evaluation_dates(losses, start, stop, window, levels)
        metrics = pd.DataFrame([evaluate_group(g, **bootstrap) for _, g in joined.groupby(["model", "confidence", "window"], sort=True)])
        comparison = compare_quantile_scores(joined, **bootstrap)
        joined_frames.append(joined)
        metric_frames.append(metrics)
        comparison_frames.append(comparison)
        print(f"{label}: window {window} complete; {len(joined):,} aligned forecast rows.", flush=True)
    return (pd.concat(joined_frames, ignore_index=True), pd.concat(metric_frames, ignore_index=True), pd.concat(comparison_frames, ignore_index=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce", action="store_true", help="Reproduce an existing final evaluation using identical frozen settings")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    protocol = verify_frozen_protocol(root)
    freeze_path = root / "results/frozen_protocol.json"
    frozen_sha = sha256(freeze_path)
    out = root / "results/test"
    private = root / "results/private"
    audit_path = out / "final_evaluation_audit.json"
    if audit_path.exists() and not args.reproduce:
        raise FileExistsError("Final evaluation already exists. Use --reproduce only to regenerate identical frozen results.")
    if audit_path.exists():
        previous = json.loads(audit_path.read_text(encoding="utf-8"))
        if previous["frozen_protocol_sha256"] != frozen_sha:
            raise ValueError("Stored final evaluation used a different frozen protocol")
    fconf = protocol["forecast"]
    source = root / "data/raw/10_Industry_Portfolios_daily_CSV.zip"
    returns = load_industry_returns(source, start=protocol["returns"]["start"], end=protocol["returns"]["end"], expected_sha256=protocol["source"]["archive_sha256"])
    weights = pd.Series(protocol["portfolio"]["sector_weights"], index=returns.columns)
    losses = portfolio_losses(returns, weights, notional=protocol["portfolio"]["notional_usd"])["loss"]
    split = int(returns.index.searchsorted(pd.Timestamp(protocol["returns"]["test_start"])))
    stop = int(returns.index.searchsorted(pd.Timestamp(protocol["returns"]["test_end"]), side="right"))
    if split != protocol["returns"]["development_rows"] or stop - split != protocol["returns"]["test_rows"] or stop != len(returns):
        raise ValueError("Data counts or split dates differ from frozen protocol")
    primary = fconf["primary_window"]
    windows = (primary, *fconf["sensitivity_windows"])
    levels = fconf["confidence_levels"]
    params = protocol["evaluation"]["bootstrap"]
    bootstrap = {name: params[name] for name in ("block_length", "repetitions", "seed", "interval_confidence")}
    print(f"Frozen protocol verified: {frozen_sha}", flush=True)
    print(f"Final test: {returns.index[split].date()} to {returns.index[stop-1].date()}, {stop - split:,} trading days.", flush=True)
    joined, metrics, scores = evaluate_window_set(losses, split, stop, windows, levels, bootstrap, "Final test")
    stress = stress_description(joined, protocol["evaluation"]["crisis_windows"]["test_year"])
    # Development sensitivity on a common sample. No parameters are selected
    # or changed; these are supplementary comparisons using the frozen windows.
    dev_start = max(windows)
    dev_joined, dev_metrics, dev_scores = evaluate_window_set(losses.iloc[:split], dev_start, split, windows, levels, bootstrap, "Development sensitivity")
    # Make the final evaluation auditable, including the exact freeze and
    # orchestration source, and keep the forecast dates aligned across models.
    verify_frozen_protocol(root)
    if sha256(freeze_path) != frozen_sha:
        raise ArithmeticError("Protocol changed while evaluation was running")
    out.mkdir(parents=True, exist_ok=True)
    devout = root / "results/development"
    devout.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    tables = (
        ("backtest_metrics_500.csv", metrics[metrics.window == primary]),
        ("paired_quantile_scores_500.csv", scores[scores.window == primary]),
        ("crisis_description_500.csv", stress[stress.window == primary]),
        ("window_sensitivity_metrics.csv", metrics),
        ("window_sensitivity_scores.csv", scores),
        ("window_sensitivity_crisis.csv", stress),
    )
    serialized = {name: table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode("utf-8") for name, table in tables}
    result_hashes = {name: hashlib.sha256(data).hexdigest() for name, data in serialized.items()}
    if audit_path.exists() and previous.get("public_results_sha256") != result_hashes:
        raise ArithmeticError("A reproduced run differs from the original output hashes; originals preserved")
    for name, data in serialized.items():
        (out / name).write_bytes(data)
    dev_metrics.to_csv(devout / "window_sensitivity_metrics.csv", index=False, float_format="%.12g")
    dev_scores.to_csv(devout / "window_sensitivity_scores.csv", index=False, float_format="%.12g")
    joined.to_csv(private / "final_backtest_all_windows.csv", index=False, float_format="%.12g")
    dev_joined.to_csv(private / "development_sensitivity_all_windows.csv", index=False, float_format="%.12g")
    audit = {"frozen_protocol_sha256": frozen_sha, "source_archive_sha256": sha256(source),
             "runner_sha256_normalized_lf": hashlib.sha256(Path(__file__).read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
             "test_start": str(returns.index[split].date()), "test_end": str(returns.index[stop-1].date()), "test_dates": stop - split,
             "development_sensitivity_start": str(returns.index[dev_start].date()), "development_sensitivity_end": str(returns.index[split-1].date()), "development_sensitivity_dates": split - dev_start,
             "forecast_windows": list(windows), "models": fconf["models"], "levels": levels,
             "final_forecast_rows": len(joined), "development_sensitivity_forecast_rows": len(dev_joined),
             "test_selection_or_retuning": False, "full_protocol_reverified": True,
             "public_results_sha256": result_hashes}
    if any(sha256(out / name) != fingerprint for name, fingerprint in result_hashes.items()):
        raise IOError("Written results differ from validated bytes")
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    cols = ["window", "model", "confidence", "observations", "breaches", "expected_breaches", "breach_rate", "binomial_p", "ind_p", "cc_p", "mean_quantile_loss", "mean_es_residual", "mean_es_residual_ci_low", "mean_es_residual_ci_high"]
    print("\nPrimary final backtest:")
    print(metrics.loc[metrics.window == primary, cols].to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nPaired final score comparison (historical minus Gaussian):")
    print(scores.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nFinal test sensitivity:")
    print(metrics[cols].to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nFinal crisis-year description, primary window:")
    print(stress.loc[stress.window == primary, ["model", "confidence", "period", "observations", "breaches", "expected_breaches", "breach_rate", "mean_var", "mean_es"]].to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nCommon-date development sensitivity:")
    print(dev_metrics[cols].to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nFinal evaluation complete; frozen methodology unchanged.", flush=True)


if __name__ == "__main__":
    main()
