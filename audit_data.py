"""Record aggregate source and sample-quality checks without redistributing data."""

import json
from pathlib import Path

from market_risk.data import SOURCE_SHA256, SOURCE_URL, load_industry_returns, sha256
from market_risk.protocol import verify_frozen_protocol


def main():
    root = Path(__file__).resolve().parent
    p = verify_frozen_protocol(root)
    archive = root / "data/raw/10_Industry_Portfolios_daily_CSV.zip"
    data = load_industry_returns(archive, expected_sha256=SOURCE_SHA256)
    dev = data.loc[:p["returns"]["development_end"]]
    test = data.loc[p["returns"]["test_start"]:]
    if len(dev) != p["returns"]["development_rows"] or len(test) != p["returns"]["test_rows"]:
        raise ValueError("Data count differs from frozen protocol")
    audit = {"source_url": SOURCE_URL, "source_archive_sha256": sha256(archive),
             "crsp_vintage": p["source"]["crsp_vintage"], "acquired_on": p["source"]["acquired_on"],
             "panel": p["source"]["panel"], "units_after_import": "decimal simple returns",
             "first_date": str(data.index[0].date()), "last_date": str(data.index[-1].date()),
             "observations": len(data), "development_rows": len(dev), "test_rows": len(test),
             "sectors": list(data.columns), "return_cells": int(data.size), "missing_cells": int(data.isna().sum().sum()),
             "duplicate_dates": int(data.index.duplicated().sum()), "chronological": bool(data.index.is_monotonic_increasing),
             "weekend_observations": int((data.index.day_of_week >= 5).sum()),
             "calendar_check": "No independently reconciled full historical exchange calendar; observed trading dates are used.",
             "publication": "Raw data and per-date detailed forecasts/outcomes must remain local."}
    out = root / "results/data_audit.json"
    out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

