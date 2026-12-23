"""Pre-specified experimental design and implementation freeze."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from market_risk.data import SOURCE_SHA256, SOURCE_URL


PROTOCOL = {
    "schema_version": 1,
    "source": {"url": SOURCE_URL, "archive_sha256": SOURCE_SHA256, "crsp_vintage": "202610", "acquired_on": "2026-12-22", "panel": "daily value-weighted industry returns", "units_in_source": "percent"},
    "returns": {"start": "2000-01-01", "end": "2025-12-31", "development_end": "2015-12-31", "test_start": "2016-01-01", "test_end": "2025-12-31", "development_rows": 4025, "test_rows": 2514},
    "portfolio": {"sector_weights": [0.1] * 10, "notional_usd": 100000, "rebalance": "daily", "loss_sign": "negative portfolio simple return", "notional_rule": "fixed for daily P&L"},
    "forecast": {"horizon_trading_days": 1, "primary_window": 500, "sensitivity_windows": [250, 1000], "confidence_levels": [0.95, 0.99], "models": ["gaussian", "historical"], "gaussian": "plug-in loss mean and sample standard deviation (ddof=1)", "historical_var": "inverse empirical CDF: order statistic ceil(n*alpha)", "historical_es": "exact quantile integral including fractional probability mass", "window_rule": "previous n observed trading sessions, excluding forecast date; update after each realized day", "no_zero_floor": True},
    "evaluation": {
        "breach_rule": "loss > VaR, strictly; equality is reported separately",
        "coverage": "two-sided exact binomial p-value under iid Bernoulli(1-alpha); full-sample Kupiec LR unconditional coverage",
        "independence": "Christoffersen first-order Markov LR with transition counts n00,n01,n10,n11; conditional on first indicator",
        "conditional_coverage": "joint LR with fixed nominal p vs unrestricted Markov on transitions; exactly LR_UC(transitions) + LR_IND",
        "pvalue_reference": 0.05,
        "inference_limit": "Coverage p-values assume iid hits under null; Markov/Kupiec chi-square p-values are asymptotic and can be unreliable with sparse transitions. No multiple-testing correction; statistical diagnostics are not formal model certification.",
        "var_score": "mean pinball loss; compare historical minus Gaussian on matching dates and losses; less is better",
        "es_diagnostic": "mean of q + max(loss-q,0)/(1-alpha) - ES; zero is the calibration reference for the joint VaR/ES pair; positive indicates insufficient ES relative to VaR; not a standalone conditional ES test",
        "es_severity_descriptive": "mean realized loss and mean forecast ES on VaR breaches; undefined if no breaches",
        "finite_sample_note": "Nominal targets remain 5% and 1%; historical order-statistic predictive exceedance can differ even under iid continuous losses, with probability (n+1-ceil(n*alpha))/(n+1).",
        "bootstrap": {"method": "circular block bootstrap; resample ordered fixed-prediction observations in synchronized blocks", "block_length": 20, "repetitions": 2000, "seed": 42, "interval_confidence": 0.95, "interval_method": "percentile", "statistics": ["breach rate", "mean quantile loss", "mean joint ES residual", "paired quantile-score difference"], "scope": "full contiguous development and test periods; estimates fixed, no refitting within bootstrap; approximate under suitable dependence/stationarity"},
        "crisis_windows": {"development_year": 2008, "test_year": 2020, "comparison": "calendar-year subset vs complement of that year in the corresponding evaluation period; descriptive statistics only; complement is not assumed to be tranquil"},
        "sensitivity": "compare 250,500,1000-session windows on the same evaluation dates (intersect forecast dates if necessary). Do not retune on test.",
        "selection_rule": "report all two models, both confidence levels, and all prescribed windows. Primary comparison uses 500-session window. Do not select or refit a method based on results in final test. Confidence intervals are diagnostic, not proof of correct calibration or model dominance.",
        "test_use": "held-out chronological final evaluation 2016-2025; rolling updates may include past test observations, but methodology and window settings are fixed before first evaluation",
    },
    "publication": "Do not redistribute the source dataset or detailed per-date outcomes or forecasts. Publish source-download code, aggregate statistics/figures, tests, and reports. Data may be historically revised; this is a retrospective snapshot, not an actual historical point-in-time feed.",
}


FROZEN_FILES = (
    "market_risk/data.py", "market_risk/portfolio.py", "market_risk/risk.py", "market_risk/backtest.py",
    "market_risk/protocol.py", "run_development_backtest.py",
    "tests/test_data.py", "tests/test_portfolio.py", "tests/test_risk.py", "tests/test_backtest.py", "tests/test_protocol.py",
)


def _code_fingerprint(path: Path) -> str:
    # Text hashing normalizes Git/OS line endings; data archives are still
    # fingerprinted byte-for-byte, as stipulated by the source protocol.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def freeze_protocol(root: Path, frozen_on: str) -> Path:
    """Record exact settings and code fingerprints; never overwrite a freeze."""
    root = Path(root)
    target = root / "results" / "frozen_protocol.json"
    if target.exists():
        raise FileExistsError("A protocol freeze already exists; do not overwrite it silently")
    payload = {"frozen_on": frozen_on, "protocol": PROTOCOL, "implementation_hash_convention": "SHA-256 of UTF-8 text with normalized LF line endings",
               "implementation_sha256": {name: _code_fingerprint(root / name) for name in FROZEN_FILES}}
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as file:
        file.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return target


def verify_frozen_protocol(root: Path) -> dict:
    """Fail if settings or implementation drifted after freezing."""
    root = Path(root)
    path = root / "results" / "frozen_protocol.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["protocol"] != PROTOCOL or set(payload["implementation_sha256"]) != set(FROZEN_FILES):
        raise ValueError("Frozen protocol differs from current methodology")
    for name, fingerprint in payload["implementation_sha256"].items():
        if _code_fingerprint(root / name) != fingerprint:
            raise ValueError(f"Frozen implementation changed: {name}")
    return payload["protocol"]
