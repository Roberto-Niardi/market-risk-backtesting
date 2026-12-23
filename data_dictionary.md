# Data dictionary and provenance

## Source

Kenneth R. French Data Library, **10 Industry Portfolios [Daily]**, downloaded on 22 December 2026; source file identifies CRSP vintage 202610. The reference ZIP is `10_Industry_Portfolios_daily_CSV.zip`, SHA-256 `2726b844b8097e5622b53c6701987509f729e4ce6d74230bb0c4f62e74c00231`. [Source data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | [Industry portfolio construction](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/det_10_ind_port.html).

Use the **Average Value Weighted Returns -- Daily** panel, not the equal-weighted panel. The constituent securities within each industry portfolio are value-weighted; the simulated portfolio weights the ten industry portfolios equally. The source returns are in percent, converted to decimal simple returns by division by 100. Missing codes `-99.99` and `-999` are rejected in the selected sample; no imputation or deletion is used. Individual stocks, executable prices, liquidity and transaction costs are unavailable. Dates are observed source trading sessions; coverage of the full historical exchange calendar has not been independently reconciled. The current snapshot is retrospective and can include historical revisions.

| Field | Meaning |
|---|---|
| date | Trading date, parsed from YYYYMMDD |
| NoDur | Consumer non-durables |
| Durbl | Consumer durables |
| Manuf | Manufacturing |
| Enrgy | Energy |
| HiTec | High technology |
| Telcm | Telecommunications |
| Shops | Wholesale, retail and some services |
| Hlth | Healthcare |
| Utils | Utilities |
| Other | Other industries |

## Portfolio and forecast fields

| Field | Meaning |
|---|---|
| portfolio_return | Sum of the ten decimal returns times equal weights of 0.1 |
| loss | Negative portfolio return; larger values represent worse outcomes |
| loss_usd | Loss multiplied by a fixed hypothetical USD 100,000 notional |
| date | Date of the one-day-ahead forecast and realization |
| model | `gaussian` or `historical` |
| confidence | Upper-loss-tail quantile level, 0.95 or 0.99 |
| window | Number of preceding observed trading sessions |
| window_start / window_end | Inclusive estimation-window boundaries; window_end precedes date |
| var / es | Forecast loss quantile / tail mean in decimal loss units; ES >= VaR |

Detailed outcome-aligned forecasts must remain in `results/private/`. Do not publish the source file, cleaned observations or per-date detailed forecasts/outcomes. The source permits academic-style analysis, summary statistics and charts, but prohibits data redistribution, including via software.

## Aggregate output fields

| Field | Meaning |
|---|---|
| observations / breaches / expected_breaches | Evaluated dates, strict exceedances and nominal expected count |
| breach_rate / target_rate | Observed fraction of breaches / 1 minus confidence |
| binomial_p / kupiec_p | Exact two-sided binomial p-value / asymptotic Kupiec coverage p-value |
| n00, n01, n10, n11 | Adjacent strict-breach transition counts, previous state first |
| p01 / p11 | Empirical next-breach probability conditional on previous no-breach / breach |
| lr_uc_transitions | Unconditional-coverage LR on transitions after conditioning on the first observation |
| ind_p / cc_p | Christoffersen first-order independence / conditional coverage asymptotic p-values |
| mean_var / mean_es | Average forecast loss measures |
| mean_quantile_loss | Mean pinball score, smaller is better, in decimal loss units |
| mean_es_residual | Mean of q + max(loss - q, 0)/(1 - confidence) - ES; zero is joint calibration reference |
| mean_loss_on_breaches / mean_es_on_breaches | Average realized loss / forecast ES on VaR exceedance dates |
| *_ci_low / *_ci_high | 95% circular-block bootstrap percentile interval around the stated statistic |
| mean_historical_minus_gaussian | Paired daily mean score difference; negative favors historical VaR |

Missing statistical outputs (for example if Markov transitions cannot be estimated) are not interpreted as successful tests.
