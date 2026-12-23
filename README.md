# Market risk: VaR, Expected Shortfall and backtesting

**Roberto Niardi | Quantitative finance portfolio project 2**

How well do one-day portfolio risk forecasts describe the frequency and severity of realized losses, particularly during market stress? This project implements a reproducible market-risk engine for a theoretical ten-sector US equity portfolio and evaluates Gaussian and historical VaR/ES forecasts on an untouched chronological test period.

**Key finding:** correct average coverage is not sufficient. At 95% confidence both models have approximately correct breach frequencies on the 2016–2025 test, but both exhibit significant breach clustering. At 99%, both models underestimate breach frequency, with historical simulation closer to nominal coverage. Historical simulation has lower average 99% quantile loss for the primary window, but the paired bootstrap interval includes zero. Neither model is fully validated for use as a stand-alone risk engine.

[Executive Summary (PDF)](reports/Market_Risk_Executive_Summary.pdf) · [Validation Report (PDF)](reports/Market_Risk_Validation_Report.pdf) · [Data dictionary](data_dictionary.md)

## Held-out results

2,514 one-day forecasts per model and confidence level, 500 preceding trading sessions, 4 January 2016 to 31 December 2025.

| Model | Confidence | Expected breaches | Observed | Rate | Mean quantile loss | Binomial p | Independence p | Conditional coverage p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gaussian | 95% | 125.70 | 121 | 4.81% | 0.001414 | 0.714 | 1.35e-7 | 8.42e-7 |
| Historical | 95% | 125.70 | 120 | 4.77% | 0.001408 | 0.647 | 1.86e-8 | 1.18e-7 |
| Gaussian | 99% | 25.14 | 65 | 2.59% | 0.000566 | 2.87e-11 | 3.12e-5 | 3.83e-14 |
| Historical | 99% | 25.14 | 42 | 1.67% | 0.000524 | 0.00174 | 5.40e-4 | 2.16e-5 |

![Observed and nominal VaR breaches in final test](results/figures/coverage_test.png)

The 99% historical score is 7.43% below the Gaussian score; the paired 95% circular-block bootstrap interval for historical minus Gaussian is [-0.00010567, 0.00000734]. The Gaussian joint VaR/ES residual is positive and its approximate bootstrap interval excludes zero at both levels, while historical residual intervals include zero. These diagnostics are complementary, not proof of correct conditional calibration.

## Experimental design

- **Source:** Kenneth French Data Library, 10 Industry Portfolios [Daily], value-weighted sector series, CRSP vintage 202610. The selected data contain 6,539 trading dates during 2000–2025, 65,390 numeric returns and no missing cells or duplicate dates. Source returns are converted from percent to decimal units. See [data audit](results/data_audit.json).
- **Portfolio:** equal 10% exposure to each sector; rebalanced daily, fixed hypothetical USD 100,000 notional. Loss is minus simple portfolio return, not compounded portfolio P&L.
- **Development:** 4,025 observations during 2000–2015, with a 500-session warmup and 3,525 development forecasts per model and level. The final protocol was frozen before backtesting 2016–2025.
- **Forecasts:** one-day upper-tail loss VaR and ES at 95% and 99%. Gaussian plug-in sample mean and standard deviation (ddof=1); historical inverse empirical CDF order statistic and exact integrated empirical quantile, including ties and fractional tail mass. Each forecast uses exclusively preceding observations.
- **Backtests:** strict VaR breach count, exact binomial and Kupiec LR unconditional coverage; Christoffersen first-order independence and joint conditional coverage on transitions; quantile (pinball) loss and joint VaR/ES identification residual. The latter is not a standalone ES conditional calibration test.
- **Uncertainty:** 2,000 synchronous circular-block bootstrap replications of fixed-prediction outcomes, 20-session blocks, seed 42, 95% percentile intervals. Paired scores use identical dates. Inference is approximate under dependence and sparse extreme events.
- **Sensitivity:** 250, 500 and 1,000 sessions on identical test dates. Common-date development sensitivity uses 3,025 dates. The crisis comparisons use calendar 2008 (development) and 2020 (test) versus their respective complements. No tuning or selection based on final test results.

See the [frozen protocol](results/frozen_protocol.json) for exact settings and code fingerprints and [evaluation audit](results/test/final_evaluation_audit.json) for public-result fingerprints. All results are in decimal loss units unless explicitly expressed as percentages or dollars. Method references are in the validation report.

## Reproduce the analysis

Reference risk calculations used Python 3.14.7 and the pinned packages in `requirements.txt`; PDFs use ReportLab 4.4.10 and Matplotlib 3.11.2 (STIX MathText vector equations, no external LaTeX installation required). On Windows PowerShell, from the extracted project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-report.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe verify_release.py
```

### Obtain the source archive

The dataset is not included. The [official data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) prohibits redistribution of the data; only aggregate statistics and charts are shared here. The expected ZIP fingerprint is

```
2726b844b8097e5622b53c6701987509f729e4ce6d74230bb0c4f62e74c00231
```

If the exact previously downloaded archive is available, import it from the local file (replace the example path):

```powershell
.\.venv\Scripts\python.exe download_data.py --from-local "C:\path\to\10_Industry_Portfolios_daily_CSV.zip"
```

Alternatively run `download_data.py` without arguments to request the current official archive. The data library revises its historical series. If the retrieved file does not match the reference hash, the script retains it separately and stops rather than silently changing the dataset. Exact regeneration requires the original reference vintage; saved aggregate results remain viewable without raw data. This retrospective snapshot is not a point-in-time historical feed.

### Run the reference pipeline

```powershell
.\.venv\Scripts\python.exe audit_data.py
.\.venv\Scripts\python.exe describe_portfolio.py
.\.venv\Scripts\python.exe forecast_development.py
.\.venv\Scripts\python.exe run_development_backtest.py
.\.venv\Scripts\python.exe run_final_backtest.py --reproduce
.\.venv\Scripts\python.exe render_figures.py
.\.venv\Scripts\python.exe render_reports.py
.\.venv\Scripts\python.exe verify_release.py
```

Use `.venv/bin/python` in macOS/Linux. `--reproduce` regenerates the pre-existing final evaluation using the exact frozen settings and checks public result hashes before overwriting the corresponding outputs. Exact hash reproduction is checked in the reference runtime; floating-point or library differences may cause hash mismatch on another platform. The final runner checks the source, frozen methodology, evaluation dates and all window alignments. `forecast_development.py` and `describe_portfolio.py` expose an optional alternate-release mode for exploratory use only; do not overwrite reference aggregate outputs with a different data vintage or use it for the frozen final evaluation.

## Repository layout

```text
market_risk/              # data import, portfolio, risk models, backtests, protocol
tests/                    # deterministic synthetic and integrity tests
data/raw/                 # local only (Git-ignored)
results/development/      # aggregate development results and sensitivity
results/test/             # aggregate held-out results, sensitivity and audit
results/figures/          # reproducible charts
results/private/          # detailed per-date results (Git-ignored)
reports/                  # executive summary and validation report
```

## Scope and limitations

This is a fixed-notional, hypothetical equity-sector portfolio and retrospective model-validation exercise, not a trading strategy, regulatory capital calculation or operational bank implementation. Rolling windows capture changing regimes only indirectly. The historical 99% ES depends on approximately five tail observations in a 500-session window; even under IID continuous losses, a finite-sample empirical order statistic can have a predictive exceedance frequency different from its nominal level. The exact binomial reference assumes IID hits; likelihood-ratio p-values can be unreliable with sparse transitions; bootstrap intervals rely on appropriate dependence/stationarity conditions and hold predictions fixed. The tests are diagnostic, without multiple-testing adjustment. The historical exchange calendar has not been independently reconciled in full.

## Source and attribution

Kenneth R. French Data Library, [10 Industry Portfolios (Daily)](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), value-weighted returns, CRSP vintage 202610. The repository provides reproducible scripts and aggregate results, not the underlying licensed data.

Portfolio project for Roberto Niardi. Implementation and report were produced with AI assistance.
