"""One-day upper-tail loss VaR and ES estimators and rolling forecasts."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass(frozen=True)
class RiskEstimate:
    var: float
    es: float


def _level(confidence: float) -> Fraction:
    """Use the written decimal level, not its binary floating representation."""
    try:
        value = Fraction(str(confidence))
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        raise ValueError("Confidence must be a finite number in (0, 1)") from exc
    if not 0 < value < 1:
        raise ValueError("Confidence must be in (0, 1)")
    return value


def _sample(losses, minimum_size: int = 1) -> np.ndarray:
    """Check that losses form a finite, nonempty univariate numerical sample."""
    values = np.asarray(losses, dtype=float)
    if values.ndim != 1 or values.size < minimum_size or not np.isfinite(values).all():
        raise ValueError(f"Expected a finite one-dimensional loss sample with at least {minimum_size} observations")
    return values


def gaussian_var_es(losses, confidence: float = 0.99) -> RiskEstimate:
    """Gaussian plug-in estimates using the loss mean and sample SD (ddof=1).

    For fixed portfolio weights, the sample variance of portfolio losses is
    exactly w.T @ sample_sector_covariance @ w. No zero floor is applied.
    """
    values = _sample(losses, minimum_size=2)
    level = _level(confidence)
    alpha = float(level)
    mu = float(values.mean())
    sigma = float(values.std(ddof=1))
    if not np.isfinite(mu) or not np.isfinite(sigma) or not 0 < alpha < 1:
        raise ValueError("Nonfinite sample moments or confidence beyond numeric precision")
    z = float(norm.ppf(alpha))
    return RiskEstimate(mu + sigma * z, mu + sigma * float(norm.pdf(z)) / float(1 - level))


def historical_var_es(losses, confidence: float = 0.99) -> RiskEstimate:
    """Inverse empirical CDF VaR and exact integral-of-quantiles ES.

    The order statistic rank uses ceil(n * alpha), with decimal arithmetic
    to avoid rounding an integer rank upward. ES allows a fractional tail
    mass and handles ties at the VaR without imposing an arbitrary tie rule.
    """
    values = _sample(losses)
    level = _level(confidence)
    n = len(values)
    rank_fraction = n * level
    rank = -(-rank_fraction.numerator // rank_fraction.denominator)
    q = float(np.partition(values, rank - 1)[rank - 1])
    tail_mass = float(n * (1 - level))
    excess = float(np.maximum(values - q, 0).sum())
    return RiskEstimate(q, q + excess / tail_mass)


def rolling_forecasts(losses: pd.Series, window: int = 500, confidence_levels=(0.95, 0.99)) -> pd.DataFrame:
    """Produce one-day forecasts using strictly preceding observations.

    Row t contains only estimates based on iloc[t-window:t]. The realized
    loss at t is deliberately omitted and must be joined for evaluation.
    """
    if not isinstance(losses, pd.Series) or not isinstance(losses.index, pd.DatetimeIndex):
        raise ValueError("losses must be a Series with a DatetimeIndex")
    if losses.index.hasnans or not losses.index.is_unique or not losses.index.is_monotonic_increasing:
        raise ValueError("Loss dates must be nonmissing, unique and chronological")
    values = _sample(losses, minimum_size=3)
    if isinstance(window, bool) or not isinstance(window, Integral) or not 2 <= window < len(values):
        raise ValueError("Window must be an integer >= 2 and smaller than the sample")
    levels = tuple(_level(c) for c in confidence_levels)
    if not levels or len(set(levels)) != len(levels):
        raise ValueError("Confidence levels must be nonempty and distinct")
    records = []
    models = (("gaussian", gaussian_var_es), ("historical", historical_var_es))
    for t in range(window, len(values)):
        sample = values[t - window:t]
        for model, estimate in models:
            for level in levels:
                risk = estimate(sample, level)
                records.append((losses.index[t], model, float(level), window,
                                losses.index[t - window], losses.index[t - 1], risk.var, risk.es))
    forecasts = pd.DataFrame.from_records(records, columns=["date", "model", "confidence", "window", "window_start", "window_end", "var", "es"])
    if not (forecasts.window_end < forecasts.date).all() or not (forecasts.es >= forecasts["var"]).all():
        raise ArithmeticError("Invalid forecast: window alignment or ES >= VaR failed")
    if not np.isfinite(forecasts[["var", "es"]].to_numpy()).all():
        raise ArithmeticError("Nonfinite forecast")
    return forecasts
