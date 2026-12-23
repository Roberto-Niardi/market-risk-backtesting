"""Constant-weight sector portfolio and descriptive risk statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_returns(returns: pd.DataFrame) -> None:
    if returns.empty or not returns.columns.is_unique or not returns.index.is_unique or not returns.index.is_monotonic_increasing:
        raise ValueError("Return data must be nonempty with unique columns and ordered unique dates")
    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < -1).any():
        raise ValueError("Expected finite decimal simple returns >= -1")


def portfolio_weights(returns: pd.DataFrame, weights: pd.Series | None = None) -> pd.Series:
    """Validate fully invested long-only weights, aligned by asset label."""
    _validate_returns(returns)
    if weights is None:
        return pd.Series(1.0 / returns.shape[1], index=returns.columns, name="weight")
    if not weights.index.is_unique or set(weights.index) != set(returns.columns):
        raise ValueError("Weights must identify each return column exactly once")
    weights = weights.reindex(returns.columns).astype(float)
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0):
        raise ValueError("Weights must be finite, nonnegative and sum to one")
    return weights.rename("weight")


def portfolio_losses(returns: pd.DataFrame, weights: pd.Series | None = None, notional: float = 100_000.0) -> pd.DataFrame:
    """Daily rebalanced returns and loss at a fixed hypothetical USD notional."""
    if not np.isfinite(notional) or notional <= 0:
        raise ValueError("Notional must be positive and finite")
    w = portfolio_weights(returns, weights)
    r = (returns @ w).rename("portfolio_return")
    return pd.DataFrame({"portfolio_return": r, "loss": -r, "loss_usd": -notional * r})


def portfolio_statistics(returns: pd.DataFrame, weights: pd.Series | None = None) -> dict:
    """Sample covariance and Euler contributions to the daily portfolio volatility."""
    if len(returns) < 2:
        raise ValueError("At least two observations are required")
    w = portfolio_weights(returns, weights)
    cov = returns.cov(ddof=1)
    corr = returns.corr()
    r = portfolio_losses(returns, w)["portfolio_return"]
    vari = float(w @ cov @ w)
    if vari < -1e-15:
        raise ValueError("Negative portfolio variance")
    vol = np.sqrt(max(0.0, vari))
    direct_vol = float(r.std(ddof=1))
    if not np.isclose(vol, direct_vol, rtol=1e-12, atol=1e-15):
        raise ArithmeticError("Portfolio variance identity did not hold")
    sector_vol = returns.std(ddof=1)
    weighted_standalone_vol = float(w @ sector_vol)
    contributions = (w * (cov @ w) / vol).rename("volatility_contribution") if vol > 0 else None
    return {
        "observations": len(returns),
        "mean_daily_return": float(r.mean()),
        "daily_volatility": float(vol),
        "direct_daily_volatility": direct_vol,
        "daily_variance": vari,
        "weighted_standalone_volatility": weighted_standalone_vol,
        "diversification_reduction": 1 - vol / weighted_standalone_vol if weighted_standalone_vol > 0 else None,
        "weights": w,
        "covariance": cov,
        "correlation": corr,
        "sector_volatility": sector_vol,
        "volatility_contributions": contributions,
    }
