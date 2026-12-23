"""Import the official Kenneth French daily value-weighted industry returns."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

SECTORS = ("NoDur", "Durbl", "Manuf", "Enrgy", "HiTec", "Telcm", "Shops", "Hlth", "Utils", "Other")
SOURCE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_daily_CSV.zip"
SOURCE_SHA256 = "2726b844b8097e5622b53c6701987509f729e4ce6d74230bb0c4f62e74c00231"
PANEL = "Average Value Weighted Returns -- Daily"
MISSING_CODES = {-99.99, -999.0}


def sha256(path: str | Path) -> str:
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _read_text(path: Path) -> str:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            candidates = [name for name in archive.namelist() if Path(name).name.lower() == "10_industry_portfolios_daily.csv"]
            if len(candidates) != 1:
                raise ValueError("Expected exactly one daily industry CSV in the archive")
            return archive.read(candidates[0]).decode("utf-8-sig")
    return path.read_text(encoding="utf-8-sig")


def parse_value_weighted(text: str, start: str = "2000-01-01", end: str = "2025-12-31") -> pd.DataFrame:
    """Return decimal daily simple returns; fail on bad selected observations."""
    lines = text.splitlines()
    locations = [i for i, line in enumerate(lines) if line.strip() == PANEL]
    if len(locations) != 1:
        raise ValueError("Expected exactly one daily value-weighted panel")
    index = locations[0]
    if index + 1 >= len(lines):
        raise ValueError("Missing sector header")
    header = tuple(field.strip() for field in next(csv.reader([lines[index + 1]])))
    if header != ("", *SECTORS):
        raise ValueError(f"Unexpected sector header: {header}")
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    if first > last:
        raise ValueError("start must not follow end")
    dates, values = [], []
    previous = None
    for line in lines[index + 2:]:
        if not line.strip():
            break
        fields = next(csv.reader([line]))
        if len(fields) != len(SECTORS) + 1:
            raise ValueError("Malformed observation")
        raw_date = fields[0].strip()
        if len(raw_date) != 8 or not raw_date.isdigit():
            raise ValueError(f"Invalid daily date: {raw_date}")
        date = pd.Timestamp(datetime.strptime(raw_date, "%Y%m%d"))
        if previous is not None and date <= previous:
            raise ValueError("Dates must be strictly increasing and unique")
        previous = date
        if not first <= date <= last:
            continue
        row = []
        for field in fields[1:]:
            try:
                value = float(field.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid return on {date.date()}") from exc
            if not math.isfinite(value) or value in MISSING_CODES or value < -100:
                raise ValueError(f"Missing or invalid return on {date.date()}: {value}")
            row.append(value / 100.0)
        dates.append(date)
        values.append(row)
    if not dates:
        raise ValueError("No observations in the requested period")
    return pd.DataFrame(values, index=pd.DatetimeIndex(dates, name="date"), columns=SECTORS, dtype=float)


def load_industry_returns(path: str | Path, start: str = "2000-01-01", end: str = "2025-12-31", expected_sha256: str | None = None) -> pd.DataFrame:
    """Load a local official archive or extracted CSV, optionally checking provenance."""
    path = Path(path)
    if expected_sha256 is not None and sha256(path).lower() != expected_sha256.lower():
        raise ValueError("Source SHA-256 does not match the selected release")
    return parse_value_weighted(_read_text(path), start, end)
