"""Out-of-sample diagnostics for one-day upper-tail loss VaR and ES."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import binomtest, chi2

from market_risk.risk import _level, _sample


def join_realized_losses(forecasts: pd.DataFrame, losses: pd.Series) -> pd.DataFrame:
    """Align forecasts with realized losses by date, never by row position."""
    required = {"date", "model", "confidence", "window", "window_start", "window_end", "var", "es"}
    if not required.issubset(forecasts.columns) or forecasts.empty or "loss" in forecasts.columns:
        raise ValueError("Expected nonempty forecast table without realized losses")
    if not isinstance(losses, pd.Series) or not isinstance(losses.index, pd.DatetimeIndex):
        raise ValueError("Expected a loss Series indexed by dates")
    if losses.index.hasnans or not losses.index.is_unique or not losses.index.is_monotonic_increasing:
        raise ValueError("Loss dates must be unique, chronological and nonmissing")
    _sample(losses)
    frame = forecasts.copy()
    for column in ("date", "window_start", "window_end"):
        frame[column] = pd.to_datetime(frame[column], errors="raise")
        if frame[column].isna().any():
            raise ValueError(f"Missing date: {column}")
    if frame.duplicated(["date", "model", "confidence", "window"]).any():
        raise ValueError("Duplicate forecasts")
    if not ((frame.window_start <= frame.window_end) & (frame.window_end < frame.date)).all():
        raise ValueError("Forecast window includes present/future observations or is invalid")
    if not np.isfinite(frame[["var", "es"]].to_numpy(dtype=float)).all() or not (frame.es >= frame["var"]).all():
        raise ValueError("Invalid forecast values")
    joined = frame.merge(losses.rename("loss"), left_on="date", right_index=True, how="left", validate="many_to_one")
    if joined.loss.isna().any():
        raise ValueError("Missing realized loss for a forecast date")
    return joined.sort_values(["window", "model", "confidence", "date"]).reset_index(drop=True)


def _aligned(*values) -> tuple[np.ndarray, ...]:
    arrays = tuple(_sample(x) for x in values)
    if len({len(a) for a in arrays}) != 1:
        raise ValueError("Expected corresponding observations of equal length")
    return arrays


def quantile_loss(losses, var, confidence: float) -> np.ndarray:
    """Pinball loss for an upper-tail loss quantile, in original loss units."""
    a = float(_level(confidence))
    y, q = _aligned(losses, var)
    error = y - q
    return a * np.maximum(error, 0) + (1 - a) * np.maximum(-error, 0)


def es_residual(losses, var, es, confidence: float) -> np.ndarray:
    """Joint VaR/ES moment: q + (L-q)_+/(1-alpha) - ES.

    Has conditional mean zero under a correctly specified pair. A positive
    sample mean is evidence of underestimation relative to the forecast VaR.
    It is not a standalone or exhaustive test of ES conditional calibration.
    """
    p = float(1 - _level(confidence))
    y, q, e = _aligned(losses, var, es)
    if (e < q).any():
        raise ValueError("ES must be >= VaR")
    return q + np.maximum(y - q, 0) / p - e


def _ll(n0: int, n1: int, p: float) -> float:
    """Bernoulli log likelihood; xlogy makes 0*log(0) equal zero."""
    return float(xlogy(n0, 1 - p) + xlogy(n1, p))


def _lr(alternative: float, null: float) -> float:
    return max(0.0, 2 * (alternative - null))


def coverage_statistics(breaches, confidence: float) -> dict:
    """Exact binomial/Kupiec full-sample coverage and Christoffersen tests.

    Christoffersen transition likelihoods all condition on the first hit,
    so LR_CC = LR_UC(transitions) + LR_IND exactly. Full-sample Kupiec LR_UC
    and exact binomial inference are reported separately. If either initial
    state is unobserved, Markov tests are unavailable rather than misleading.
    """
    p = float(1 - _level(confidence))
    raw = _sample(breaches)
    if not np.isin(raw, [0, 1]).all():
        raise ValueError("Breaches must be binary")
    hit = raw.astype(np.int8)
    n = len(hit)
    x = int(hit.sum())
    uc = _lr(_ll(n - x, x, x / n), _ll(n - x, x, p))
    transitions = np.bincount(2 * hit[:-1] + hit[1:], minlength=4)
    n00, n01, n10, n11 = (int(k) for k in transitions)
    row0, row1 = n00 + n01, n10 + n11
    p01 = n01 / row0 if row0 else np.nan
    p11 = n11 / row1 if row1 else np.nan
    uc_trans, ind, cc = np.nan, np.nan, np.nan
    if row0 and row1:
        x1 = n01 + n11
        x0 = n00 + n10
        pooled = x1 / (n - 1)
        restricted = _ll(x0, x1, pooled)
        unrestricted = _ll(n00, n01, p01) + _ll(n10, n11, p11)
        fixed = _ll(x0, x1, p)
        uc_trans = _lr(restricted, fixed)
        ind = _lr(unrestricted, restricted)
        cc = _lr(unrestricted, fixed)
        if not np.isclose(cc, uc_trans + ind, atol=1e-10):
            raise ArithmeticError("Conditional-coverage likelihood identity failed")
    return {
        "observations": n, "breaches": x, "expected_breaches": n * p,
        "breach_rate": x / n, "target_rate": p,
        "binomial_p": float(binomtest(x, n, p, alternative="two-sided").pvalue),
        "kupiec_lr": uc, "kupiec_p": float(chi2.sf(uc, 1)),
        "n00": n00, "n01": n01, "n10": n10, "n11": n11,
        "p01": p01, "p11": p11, "lr_uc_transitions": uc_trans,
        "lr_ind": ind, "ind_p": float(chi2.sf(ind, 1)),
        "lr_cc": cc, "cc_p": float(chi2.sf(cc, 2)),
    }


def circular_block_bootstrap_means(values, block_length: int = 20, repetitions: int = 2000, seed: int = 42) -> np.ndarray:
    """Bootstrap column means from synchronized circular time-series blocks.

    Forecasts are held fixed; this measures uncertainty of sample statistics,
    not parameter-estimation or model-selection uncertainty. The same indices
    are applied to all columns, preserving cross-model pairing.
    """
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or not array.shape[0] or not array.shape[1] or not np.isfinite(array).all():
        raise ValueError("Expected a finite nonempty vector or matrix")
    n = len(array)
    if isinstance(block_length, bool) or not isinstance(block_length, Integral) or not 1 <= block_length <= n:
        raise ValueError("Block length must be an integer between 1 and n")
    if isinstance(repetitions, bool) or not isinstance(repetitions, Integral) or repetitions < 2:
        raise ValueError("At least two bootstrap replications required")
    rng = np.random.default_rng(seed)
    offsets = np.arange(block_length)
    n_blocks = (n + block_length - 1) // block_length
    result = np.empty((repetitions, array.shape[1]))
    for i in range(repetitions):
        starts = rng.integers(0, n, size=n_blocks)
        indices = ((starts[:, None] + offsets) % n).ravel()[:n]
        result[i] = array[indices].mean(axis=0)
    return result


def bootstrap_mean_intervals(values, block_length: int = 20, repetitions: int = 2000, seed: int = 42, confidence: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    tail = float(1 - _level(confidence)) / 2
    boot = circular_block_bootstrap_means(values, block_length, repetitions, seed)
    lo, hi = np.quantile(boot, [tail, 1 - tail], axis=0)
    return lo, hi


def _ordered_group(group: pd.DataFrame) -> pd.DataFrame:
    if group.empty or group.date.isna().any() or group.date.duplicated().any():
        raise ValueError("Expected a nonempty group with unique forecast dates")
    if any(group[c].nunique() != 1 for c in ("model", "confidence", "window")):
        raise ValueError("Expected one model, confidence and window per group")
    return group.sort_values("date")


def evaluate_group(group: pd.DataFrame, *, bootstrap: bool = True, block_length: int = 20, repetitions: int = 2000, seed: int = 42, interval_confidence: float = 0.95) -> dict:
    """Evaluate one chronological model/confidence/window group."""
    group = _ordered_group(group)
    y, q, e = _aligned(group.loss, group["var"], group.es)
    alpha = float(group.confidence.iloc[0])
    hit = y > q  # strict exceedance; ties are separately counted
    score = quantile_loss(y, q, alpha)
    residual = es_residual(y, q, e, alpha)
    out = coverage_statistics(hit, alpha)
    out.update({"model": group.model.iloc[0], "confidence": alpha, "window": int(group.window.iloc[0]),
                "start": str(group.date.iloc[0].date()), "end": str(group.date.iloc[-1].date()),
                "ties_at_var": int((y == q).sum()), "mean_var": float(q.mean()), "mean_es": float(e.mean()),
                "mean_quantile_loss": float(score.mean()), "mean_es_residual": float(residual.mean()),
                "mean_loss_on_breaches": float(y[hit].mean()) if hit.any() else np.nan,
                "mean_es_on_breaches": float(e[hit].mean()) if hit.any() else np.nan})
    if bootstrap:
        lo, hi = bootstrap_mean_intervals(np.column_stack([hit, score, residual]), block_length, repetitions, seed, interval_confidence)
        for i, key in enumerate(("breach_rate", "mean_quantile_loss", "mean_es_residual")):
            out[f"{key}_ci_low"] = float(lo[i])
            out[f"{key}_ci_high"] = float(hi[i])
    return out


def compare_quantile_scores(joined: pd.DataFrame, *, block_length: int = 20, repetitions: int = 2000, seed: int = 42, interval_confidence: float = 0.95) -> pd.DataFrame:
    """Paired historical-minus-Gaussian pinball score differences by day."""
    rows = []
    for (window, alpha), group in joined.groupby(["window", "confidence"], sort=True):
        models = {name: _ordered_group(g).set_index("date") for name, g in group.groupby("model")}
        if set(models) != {"gaussian", "historical"}:
            raise ValueError("Expected both Gaussian and historical forecasts")
        g, h = models["gaussian"], models["historical"]
        if not g.index.equals(h.index) or not np.array_equal(g.loss.to_numpy(), h.loss.to_numpy()):
            raise ValueError("Models must be compared on the same dates and losses")
        gs = quantile_loss(g.loss, g["var"], alpha)
        hs = quantile_loss(h.loss, h["var"], alpha)
        difference = hs - gs
        lo, hi = bootstrap_mean_intervals(difference, block_length, repetitions, seed, interval_confidence)
        rows.append({"window": int(window), "confidence": float(alpha), "observations": len(g),
                     "mean_gaussian_score": float(gs.mean()), "mean_historical_score": float(hs.mean()),
                     "mean_historical_minus_gaussian": float(difference.mean()), "ci_low": float(lo[0]), "ci_high": float(hi[0])})
    return pd.DataFrame(rows)


def stress_description(joined: pd.DataFrame, crisis_year: int) -> pd.DataFrame:
    """Describe a pre-specified calendar year and its complement.

    No transition tests or bootstrap on these subsets: the complement can
    contain discontinuous dates, and crisis-year tail counts can be small.
    """
    rows = []
    for (window, model, alpha), group in joined.groupby(["window", "model", "confidence"], sort=True):
        group = _ordered_group(group)
        masks = ((str(crisis_year), group.date.dt.year == crisis_year), (f"outside_{crisis_year}", group.date.dt.year != crisis_year))
        for label, mask in masks:
            subset = group.loc[mask]
            if subset.empty:
                continue
            y, q, e = _aligned(subset.loss, subset["var"], subset.es)
            hits = y > q
            rows.append({"window": int(window), "model": model, "confidence": float(alpha), "period": label,
                         "observations": len(subset), "breaches": int(hits.sum()), "expected_breaches": len(subset) * float(1 - _level(alpha)),
                         "breach_rate": float(hits.mean()), "mean_var": float(q.mean()), "mean_es": float(e.mean()),
                         "mean_quantile_loss": float(quantile_loss(y, q, alpha).mean()), "mean_es_residual": float(es_residual(y, q, e, alpha).mean()),
                         "mean_loss_on_breaches": float(y[hits].mean()) if hits.any() else np.nan})
    return pd.DataFrame(rows)
